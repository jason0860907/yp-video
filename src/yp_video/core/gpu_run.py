"""Run one GPU command that steps aside for others, without changing it::

    python -m yp_video.core.gpu_run -- <command>            a batch or a training
    python -m yp_video.core.gpu_run --urgent -- <command>   a short experiment

Online work goes first, then the urgent run, then the batch (``gpu_turn`` has
the locks). Whoever has to step aside is paused from outside: its GPU memory
moves to host memory, and back when it is its turn again (``cuda_pause``).

- Output, exit code and cancelling are the command's own.
- However this process ends, every process of its command ends with it, so
  nothing is left suspended with nobody to resume it. (Killed together with
  its ``--clean-up-after`` process, only the command itself is sure to end.)
- An urgent run that cannot be paused or parked ends instead of a user
  waiting for it. Use it only for what can be run again.
- A batch that cannot be runs on, with a warning, and the others wait for it.
  Only one that was paused already, and then starts a process that cannot be,
  ends.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from functools import partial
from pathlib import Path

from yp_video.core import cuda_pause, gpu_turn

POLL_SECONDS = 2.0
#: From a cancel to SIGKILL for a suspended command: it cannot react, and the
#: web app kills this process after 5 s. One that works takes the time it needs.
STOP_GRACE_SECONDS = 3.0
#: Host memory to leave for everyone else after parking a run's GPU memory.
HOST_MARGIN_GIB = 8.0
#: After the driver refused to put a run back.
RETRY_SECONDS = 10.0
#: This many unreadable looks at the GPU in a row (a minute), and a paused run
#: comes back without knowing; the driver refuses if there is no room.
MAX_BLIND_LOOKS = 30
#: After a pause failed and the run went on.
PAUSE_AGAIN_SECONDS = 5 * 60
#: Between two warnings that a batch keeps others waiting.
_WARN_SECONDS = 10 * 60
_REMIND_SECONDS = 30 * 60
_SLOW_SECONDS = 60

#: In the environment of every process of a run, whatever session or parent it
#: ends up with.
_RUN_ID = "YP_GPU_RUN_ID"

_LIBC = ctypes.CDLL(None)
_PR_SET_PDEATHSIG = 1


def _die_with_parent() -> None:
    _LIBC.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


def _smi(*query: str) -> str:
    return subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True, timeout=10).stdout


def gpu_apps() -> dict[int, float]:
    """GiB of GPU memory by process; 0 where the driver does not say."""
    rows = (line.split(", ") for line in _smi("--query-compute-apps=pid,used_memory").splitlines())
    return {int(pid): int(mib) / 1024 if mib.isdigit() else 0.0 for pid, mib in rows}


def free_gib() -> float:
    return int(_smi("--query-gpu=memory.free").split()[0]) / 1024


def host_free_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise OSError("no MemAvailable in /proc/meminfo")


def _belongs(pid: int, run_id: str) -> bool:
    try:
        return f"{_RUN_ID}={run_id}".encode() in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:  # gone, or another user's
        return False


def _kill_run(run_id: str) -> None:
    """SIGKILL every process of a run, until none is left to start another."""
    while pids := [int(p.name) for p in Path("/proc").iterdir() if p.name.isdigit() and _belongs(int(p.name), run_id)]:
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.05)


def _say(text: str) -> None:
    try:
        print(f"[gpu {time.strftime('%H:%M:%S')}] {text}", flush=True)
    except OSError:  # a full disk or a closed pipe is no reason to end a run
        pass


class _Ended(Exception):
    """The run is over, with this exit code (negative: the signal)."""

    def __init__(self, code: int) -> None:
        self.code = code


class Run:
    def __init__(self, command: list[str], *, urgent: bool) -> None:
        self.command, self.urgent = command, urgent
        self.id = uuid.uuid4().hex
        self.slot = gpu_turn.Lock(gpu_turn.URGENT_PATH if urgent else gpu_turn.BATCH_PATH)
        self.running = gpu_turn.Lock(gpu_turn.RUNNING_PATH)
        self.child: subprocess.Popen | None = None
        self.suspended: dict[int, float] = {}
        self.pausable = True
        self.pause_again_at = self.warn_at = 0.0
        self.noted = ""
        self.cancelled: int | None = None
        self.cancelled_at = 0.0

    # ── The run from start to end ─────────────────────────────────────

    def run(self) -> int:
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            if signal.getsignal(signum) != signal.SIG_IGN:  # nohup
                signal.signal(signum, self._cancel)
        # Ctrl-Z would stop this process alone: its command would keep the GPU
        # and never step aside. A handler, unlike SIG_IGN, is not inherited.
        signal.signal(signal.SIGTSTP, lambda *_: None)
        self._start_watch()
        try:
            self._take_slot()
            self._take_turn()
            # A group of its own: Ctrl-C reaches it once, through _cancel. A
            # terminal would stop such a group for reading it, still on the GPU.
            self.child = subprocess.Popen(self.command, env={**os.environ, _RUN_ID: self.id}, process_group=0,
                                          stdin=subprocess.DEVNULL if os.isatty(0) else None,
                                          preexec_fn=_die_with_parent)
            if self.cancelled is not None:  # before there was anyone to tell
                self._cancel(self.cancelled, None)
            while True:
                self._work()
                self._step_aside()
        except _Ended as end:
            return end.code
        finally:
            _kill_run(self.id)  # before the locks go: nothing of it may still use the GPU
            self.running.drop()
            self.slot.drop()
            self.watch.stdin.close()
            self.watch.wait()

    def _start_watch(self) -> None:
        # Outlives this process whatever kills it: its stdin closes then. It
        # shares the locks, so the next run starts only after it cleaned up.
        self.watch = subprocess.Popen([sys.executable, "-m", "yp_video.core.gpu_run", "--clean-up-after", self.id],
                                      stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, start_new_session=True,
                                      pass_fds=(self.slot.fileno(), self.running.fileno()))

    def _cancel(self, signum: int, _frame) -> None:
        if self.cancelled is None:
            self.cancelled, self.cancelled_at = signum, time.monotonic()
        if self.child is None:
            return
        if signum != signal.SIGINT:
            self.child.send_signal(signum)
        elif self.child.returncode is None:
            with suppress(ProcessLookupError):  # ended this moment
                os.killpg(self.child.pid, signum)  # like a terminal: everyone in the group

    def _tick(self) -> None:
        """Wait one poll; ends the run when its command did, or when it is
        cancelled and has no working command to react to that."""
        if self.watch.poll() is not None:
            self.watch.stdin.close()
            self._start_watch()
        if self.child is None:
            if self.cancelled is None:
                time.sleep(POLL_SECONDS)
            if self.cancelled is not None:
                raise _Ended(-self.cancelled)
            return
        end = time.monotonic() + POLL_SECONDS
        while True:
            try:
                code = self.child.wait(min(0.2, max(0.0, end - time.monotonic())))
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                if self.cancelled is not None and self.suspended and now >= self.cancelled_at + STOP_GRACE_SECONDS:
                    raise _Ended(-self.cancelled) from None
                if now >= end:
                    return
            else:
                raise _Ended(code)

    def _note(self, text: str) -> None:
        """Say it, unless it is what was noted last."""
        if text != self.noted:
            self.noted = text
            _say(text)

    def _warn(self, text: str) -> None:
        if time.monotonic() >= self.warn_at:
            self.warn_at = time.monotonic() + _WARN_SECONDS
            _say(f"WARNING: {text}")

    # ── Whose turn ────────────────────────────────────────────────────

    def _others_first(self) -> str | None:
        if gpu_turn.wanted():
            return "online work"
        if not self.urgent and gpu_turn.held(gpu_turn.URGENT_PATH):
            return "an urgent run"
        return None

    def _take_slot(self) -> None:
        while True:
            if self.urgent:
                self._check_holder(announce=False)
            if self.slot.try_take():
                break
            self._note(f"waiting for the other {'urgent run' if self.urgent else 'batch'} to end")
            self._tick()
        if self.urgent:
            self._check_holder(announce=True)

    def _take_turn(self) -> None:
        """Return holding the running lock, with nobody ahead and room to come back."""
        blind = 0
        while True:
            try:
                reason = self._others_first()
                if reason is None:
                    if self.running.try_take():
                        self.running.clear()  # who had it last says nothing about this run
                        # Looked again with the lock in hand: whoever came
                        # meanwhile goes first.
                        reason = self._others_first()
                        if reason is None:
                            reason, blind = self._no_room(blind)
                        if reason is None:
                            self._sign()
                            self.noted = ""
                            return
                        self.running.drop()
                    else:
                        reason = "the running one to pause or end"
            except OSError as exc:  # never start blind
                self.running.drop()
                reason = f"the locks to be readable: {exc}"
            self._note(f"waiting for {reason}")
            if self.urgent:
                self._check_holder(announce=False)
            self._pause_late_ones()
            self._tick()

    def _no_room(self, blind: int) -> tuple[str | None, int]:
        """What a suspended run still waits for, and how many looks in a row
        told nothing. It asks for exactly what it gave up: a run that filled
        the card never finds more."""
        need = sum(self.suspended.values())
        if not need:
            return None, 0
        try:
            return (None if free_gib() >= need else f"{need:.1f} GiB of GPU memory"), 0
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            return (None if blind + 1 >= MAX_BLIND_LOOKS else f"the GPU, which cannot be read: {exc}"), blind + 1

    def _sign(self) -> None:
        try:
            self.running.write(json.dumps({"run": self.id, "command": shlex.join(self.command), "pausable": self.pausable,
                                           "urgent": self.urgent}))
        except OSError as exc:
            _say(f"cannot say who is running: {exc}")

    def _check_holder(self, *, announce: bool) -> None:
        """Ends an urgent run that the running one cannot make room for."""
        try:
            if not gpu_turn.held(gpu_turn.RUNNING_PATH):
                return
            holder = json.loads(gpu_turn.RUNNING_PATH.read_text())
        except (OSError, ValueError):  # ValueError: taken this moment, not signed yet
            return
        if holder["urgent"]:  # waited for, not paused
            return
        name = holder["command"][:120]
        if not holder["pausable"]:
            _say(f"not starting: the running one cannot be paused: {name}")
            raise _Ended(1)
        try:
            used = sum(gib for pid, gib in gpu_apps().items() if _belongs(pid, holder["run"]))
            fits = host_free_gib() >= used + HOST_MARGIN_GIB
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        if not fits:
            _say(f"not starting: no host memory for the {used:.1f} GiB of: {name}")
            raise _Ended(1)
        if announce:
            _say(f"will pause ({used:.1f} GiB): {name}")

    # ── Working, paused and back ──────────────────────────────────────

    def _work(self) -> None:
        """Until the run has to step aside and can."""
        remind_at = time.monotonic() + _REMIND_SECONDS
        while True:
            self._tick()
            try:
                if self.urgent and time.monotonic() >= remind_at:
                    remind_at += _REMIND_SECONDS
                    if gpu_turn.held(gpu_turn.BATCH_PATH):
                        _say("still running; a batch is waiting for this urgent run")
                if time.monotonic() >= self.pause_again_at and (who := self._others_first()) and self._can_park(who):
                    return
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                # Losing hours of training over one bad look is worse than a late pause.
                self._note(f"cannot look around, running on: {exc}")

    def _own_apps(self) -> dict[int, float]:
        return {pid: gib for pid, gib in gpu_apps().items() if pid not in self.suspended and _belongs(pid, self.id)}

    def _can_park(self, who: str) -> bool:
        used, free = sum(self._own_apps().values()), host_free_gib()
        if free >= used + HOST_MARGIN_GIB:
            return True
        if self.urgent:
            _say(f"ending: others come first and there is no host memory for its {used:.1f} GiB")
            raise _Ended(1)
        self._warn(f"{who} is waiting, but this run cannot step aside: that takes {used + HOST_MARGIN_GIB:.1f} GiB "
                   f"of host memory and {free:.1f} GiB is free. Free some, or end this run.")
        return False

    def _step_aside(self) -> None:
        """Pause, wait for the next turn and go on, as often as it takes."""
        find, retry_after = self._own_apps, 0.0
        while self._pause(find):  # always with the running lock in hand
            self._wait(retry_after)
            self._take_turn()
            back = self._go_on()
            if back is None:
                return
            # Off the GPU again first: half of it there would keep a user's job
            # out. No need to ask the GPU who that is; it may not be readable.
            find = partial(self._still_on, back)
            retry_after = RETRY_SECONDS

    def _still_on(self, back: dict[int, float]) -> dict[int, float]:
        return {pid: gib for pid, gib in back.items() if pid not in self.suspended and cuda_pause.alive(pid)}

    def _wait(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self._pause_late_ones()
            self._tick()

    def _pause(self, find: Callable[[], dict[int, float]]) -> bool:
        """Suspend the processes that ``find`` returns until there is none
        left, then let the next one work.
        False if one cannot be: the run goes on, and tries again later."""
        started = time.monotonic()
        slow_at = started + _SLOW_SECONDS
        _say("pausing for others")
        while True:
            try:
                apps = find()
                if not apps:
                    break
                self._suspend(apps)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self._note(f"cannot read the GPU, trying again: {exc}")
            except cuda_pause.PauseFailed as exc:
                if not exc.usable or self.urgent:
                    _say(f"ending: pausing failed: {exc}")
                    raise _Ended(1) from None
                _say(f"WARNING: cannot be paused, running on while others wait: {exc}")
                self.pausable, self.pause_again_at = False, time.monotonic() + PAUSE_AGAIN_SECONDS
                self._sign()
                while self._go_on() is not None:
                    self._tick()
                return False
            if time.monotonic() >= slow_at:
                slow_at += _SLOW_SECONDS
                _say(f"still pausing after {time.monotonic() - started:.0f} s")
            self._tick()
        self.pausable = True
        self.running.drop()
        _say(f"paused, {sum(self.suspended.values()):.1f} GiB freed in {time.monotonic() - started:.1f} s")
        return True

    def _suspend(self, apps: dict[int, float]) -> None:
        for pid, gib in apps.items():
            try:
                cuda_pause.suspend(pid)
            except cuda_pause.NotNow:
                continue  # looked at again next time
            self.suspended[pid] = gib

    def _pause_late_ones(self) -> None:
        """A process may reach the GPU only after its run was paused."""
        if self.child is None:
            return
        try:
            self._suspend(self._own_apps())
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        except cuda_pause.PauseFailed as exc:
            _say(f"ending: pausing failed: {exc}")
            raise _Ended(1) from None

    def _go_on(self) -> dict[int, float] | None:
        """Bring every suspended process back. When one does not fit after
        all, returns those that are back: the caller must not wait with them
        on the GPU."""
        back = {}
        for pid in list(self.suspended):
            try:
                cuda_pause.resume(pid)
            except cuda_pause.NotNow as exc:
                if cuda_pause.alive(pid):
                    _say(f"no room yet: {exc}")
                    return back
            except cuda_pause.PauseFailed as exc:
                _say(f"ending: it could not go on: {exc}")
                raise _Ended(1) from None
            back[pid] = self.suspended.pop(pid)
        _say("going on")
        return None


def wrapped(command: list[str]) -> list[str]:
    """``command``, run as a batch or training that steps aside."""
    return [sys.executable, "-m", "yp_video.core.gpu_run", "--", *command]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m yp_video.core.gpu_run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--urgent", action="store_true", help="go before batches and trainings, pausing the running one")
    parser.add_argument("--clean-up-after", metavar="RUN", help=argparse.SUPPRESS)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- and the command")
    args = parser.parse_args(argv)
    if args.clean_up_after:
        sys.stdin.read()
        _kill_run(args.clean_up_after)
        return 0
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command")
    if _RUN_ID in os.environ:  # inside a run already: its locks and pauses cover this one
        os.execvp(command[0], command)
    code = Run(command, urgent=args.urgent).run()
    if code < 0:  # ended by a signal: so does this process, for whoever reads its status
        if -code != signal.SIGKILL:
            signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    return code


if __name__ == "__main__":
    sys.exit(main())
