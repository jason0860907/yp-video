"""The wrapper that makes a batch or a training step aside. Real processes and
locks; only the GPU is pretend (gpu_run_driver)."""

import fcntl
import os
import pty
import signal
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest

from yp_video.core import gpu_run, gpu_turn

DRIVER = Path(__file__).with_name("gpu_run_driver.py")
#: Registers as a GPU process, then stamps the time for argv[2] seconds of
#: work (time it was stopped does not count) and exits with argv[3].
JOB = """
import os, sys, time
root, name = os.environ["FAKE_GPU"], sys.argv[1]
me = os.path.join(root, "apps", str(os.getpid()))
open(me, "w").close()
with open(os.path.join(root, name), "a", buffering=1) as f:
    for _ in range(int(float(sys.argv[2]) / 0.02)):
        f.write(f"{time.time()}\\n")
        time.sleep(0.02)
os.unlink(me)
sys.exit(int(sys.argv[3]))
"""


@pytest.fixture
def gpu(tmp_path, monkeypatch):
    (tmp_path / "apps").mkdir()
    (tmp_path / "suspended").mkdir()
    for name, file in (("LOCK_PATH", "gpu-turn.lock"), ("URGENT_PATH", "gpu-urgent.lock"),
                       ("BATCH_PATH", "gpu-batch.lock"), ("RUNNING_PATH", "gpu-running.lock")):
        monkeypatch.setattr(gpu_turn, name, tmp_path / file)
    g = Gpu(tmp_path)
    yield g
    g.close()


class Gpu:
    def __init__(self, root: Path) -> None:
        self.root, self.started = root, []
        self.env = {**os.environ, "FAKE_GPU": str(root)}
        self.env.pop("YP_GPU_RUN_ID", None)

    def run(self, name: str, seconds: float = 0.5, code: int = 0, *, urgent: bool = False,
            command: list[str] | None = None) -> subprocess.Popen:
        command = command or [sys.executable, "-c", JOB, name, str(seconds), str(code)]
        p = subprocess.Popen([sys.executable, str(DRIVER), *(["--urgent"] if urgent else []), "--", *command],
                             env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.started.append(p)
        return p

    def ticks(self, name: str) -> list[float]:
        path = self.root / name
        return [float(x) for x in path.read_text().split()] if path.exists() else []

    def working(self, name: str) -> bool:
        n = len(self.ticks(name))
        time.sleep(0.2)
        return len(self.ticks(name)) > n

    def until(self, what, timeout: float = 15.0) -> None:
        end = time.monotonic() + timeout
        while not what():
            assert time.monotonic() < end, "timed out"
            time.sleep(0.02)

    def until_working(self, name: str) -> None:
        self.until(lambda: self.ticks(name))

    def until_paused(self, name: str) -> None:
        self.until(lambda: any((self.root / "suspended").iterdir()))
        assert not self.working(name)

    def set(self, name: str, value) -> None:
        (self.root / name).write_text(str(value))

    def job_pids(self) -> list[int]:
        return [int(p.name) for p in (self.root / "apps").iterdir()]

    def close(self) -> None:
        for pid in self.job_pids():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in self.started:
            p.kill()
            p.wait()
            p.stdout.close()


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_the_command_runs_as_if_it_were_not_wrapped(gpu):
    p = gpu.run("-", command=[sys.executable, "-c", "print('hello'); raise SystemExit(7)"])
    out, _ = p.communicate(timeout=15)
    assert (p.returncode, out) == (7, "hello\n")


def test_a_command_killed_by_a_signal_reads_as_killed(gpu):
    p = gpu.run("-", command=[sys.executable, "-c", "import os; os.kill(os.getpid(), 9)"])
    assert p.wait(15) == -signal.SIGKILL


def test_it_pauses_for_online_work_and_goes_on_afterwards(gpu):
    p = gpu.run("batch", 1.0)
    gpu.until_working("batch")
    online = gpu_turn.OnlineTurn()
    assert online.claim()
    gpu.until_paused("batch")
    online.release()
    assert p.wait(15) == 0
    assert len(gpu.ticks("batch")) == 50


def test_it_does_not_start_while_there_is_online_work(gpu):
    online = gpu_turn.OnlineTurn()
    assert online.claim()
    p = gpu.run("batch", 0.2)
    time.sleep(0.8)
    assert not gpu.ticks("batch")
    online.release()
    assert p.wait(15) == 0


def test_it_waits_for_room_before_it_goes_on(gpu):
    p = gpu.run("batch", 1.0)
    gpu.until_working("batch")
    online = gpu_turn.OnlineTurn()
    online.claim()
    gpu.until_paused("batch")
    gpu.set("free", 1.0)
    online.release()
    time.sleep(0.5)
    assert not gpu.working("batch")
    gpu.set("free", 20.0)
    assert p.wait(15) == 0


def test_two_batches_run_one_after_the_other(gpu):
    a = gpu.run("a", 0.6)
    gpu.until_working("a")
    b = gpu.run("b", 0.2)
    assert (a.wait(15), b.wait(15)) == (0, 0)
    assert gpu.ticks("a")[-1] < gpu.ticks("b")[0]


def test_an_urgent_run_pauses_the_batch_and_gives_it_back(gpu):
    batch = gpu.run("batch", 1.5)
    gpu.until_working("batch")
    urgent = gpu.run("urgent", 0.5, urgent=True)
    out, _ = urgent.communicate(timeout=15)
    assert urgent.returncode == 0 and "will pause" in out
    assert batch.wait(15) == 0
    first, last = gpu.ticks("urgent")[0], gpu.ticks("urgent")[-1]
    assert not [t for t in gpu.ticks("batch") if first <= t <= last]
    assert gpu.ticks("batch")[-1] > last and len(gpu.ticks("batch")) == 75


def test_online_work_pauses_both_and_the_urgent_run_goes_on_first(gpu):
    batch = gpu.run("batch", 1.5)
    gpu.until_working("batch")
    urgent = gpu.run("urgent", 0.8, urgent=True)
    gpu.until_working("urgent")
    online = gpu_turn.OnlineTurn()
    online.claim()
    gpu.until(lambda: len(list((gpu.root / "suspended").iterdir())) == 2)
    assert not gpu.working("urgent") and not gpu.working("batch")
    released = time.time()
    online.release()
    assert (urgent.wait(15), batch.wait(15)) == (0, 0)
    assert min(t for t in gpu.ticks("batch") if t > released) > gpu.ticks("urgent")[-1]


def test_a_second_urgent_run_waits_for_the_first(gpu):
    a = gpu.run("a", 0.6, urgent=True)
    gpu.until_working("a")
    b = gpu.run("b", 0.2, urgent=True)
    assert (a.wait(15), b.wait(15)) == (0, 0)
    assert gpu.ticks("a")[-1] < gpu.ticks("b")[0]


def test_an_urgent_run_that_does_not_fit_in_host_memory_leaves_the_batch_alone(gpu):
    batch = gpu.run("batch", 1.0)
    gpu.until_working("batch")
    gpu.set("host", 5.0)
    urgent = gpu.run("urgent", urgent=True)
    out, _ = urgent.communicate(timeout=15)
    assert urgent.returncode == 1 and "host memory" in out
    assert batch.wait(15) == 0
    stamps = gpu.ticks("batch")
    assert max(b - a for a, b in zip(stamps, stamps[1:])) < 0.3 and not gpu.ticks("urgent")


def test_without_host_memory_an_urgent_run_ends_and_a_batch_runs_on(gpu):
    online = gpu_turn.OnlineTurn()
    urgent = gpu.run("urgent", 5.0, urgent=True)
    gpu.until_working("urgent")
    gpu.set("host", 5.0)
    online.claim()
    out, _ = urgent.communicate(timeout=15)
    assert urgent.returncode == 1 and "host memory" in out
    online.release()
    batch = gpu.run("batch", 1.0)
    gpu.until_working("batch")
    online.claim()
    out, _ = batch.communicate(timeout=15)
    assert batch.returncode == 0 and out.count("cannot step aside") == 1
    online.release()


def test_a_batch_that_cannot_be_paused_runs_on_and_an_urgent_run_says_so(gpu):
    batch = gpu.run("batch", 2.0)
    gpu.until_working("batch")
    gpu.set("broken", "usable")
    urgent = gpu.run("urgent", urgent=True)
    out, _ = urgent.communicate(timeout=15)
    assert urgent.returncode == 1 and "cannot be paused" in out and not gpu.ticks("urgent")
    assert batch.wait(15) == 0 and len(gpu.ticks("batch")) == 100


def test_a_process_the_pause_broke_ends_the_run(gpu):
    batch = gpu.run("batch", 30.0)
    gpu.until_working("batch")
    gpu.set("broken", "dead")
    online = gpu_turn.OnlineTurn()
    online.claim()
    out, _ = batch.communicate(timeout=15)
    online.release()
    assert batch.returncode == 1 and "no can do" in out


def test_a_process_that_reaches_the_gpu_while_paused_is_paused_too(gpu):
    late = f"import subprocess, sys, time; time.sleep(1); subprocess.run([sys.executable, '-c', {JOB!r}, 'late', '0.5', '0'])"
    batch = gpu.run("-", command=[sys.executable, "-c", late])
    gpu.until(lambda: gpu_turn.held(gpu_turn.RUNNING_PATH))
    online = gpu_turn.OnlineTurn()
    online.claim()
    gpu.until(lambda: not gpu_turn.held(gpu_turn.RUNNING_PATH))
    gpu.until_paused("late")
    online.release()
    assert batch.wait(15) == 0 and len(gpu.ticks("late")) == 25


PAIR = f"""
import subprocess, sys
jobs = [subprocess.Popen([sys.executable, '-c', {JOB!r}, n, '1.0', '0']) for n in ('p1', 'p2')]
sys.exit(sum(p.wait() for p in jobs))
"""


def test_a_run_that_only_partly_fits_back_steps_aside_again(gpu):
    """Waiting with half of it on the GPU would keep a user's job out for good."""
    p = gpu.run("-", command=[sys.executable, "-c", PAIR])
    gpu.until(lambda: gpu.ticks("p1") and gpu.ticks("p2"))
    online = gpu_turn.OnlineTurn()
    online.claim()
    gpu.until(lambda: len(list((gpu.root / "suspended").iterdir())) == 2)
    gpu.set("no-room", 2)
    online.release()
    gpu.until((gpu.root / "refused").exists)
    # Off the GPU again by itself, before anyone asks.
    gpu.until(lambda: len(list((gpu.root / "suspended").iterdir())) == 2)
    online.claim()
    gpu.until(lambda: len(list((gpu.root / "suspended").iterdir())) == 2 and not gpu_turn.held(gpu_turn.RUNNING_PATH))
    assert not gpu.working("p1") and not gpu.working("p2")
    (gpu.root / "no-room").unlink()
    online.release()
    assert p.wait(15) == 0 and len(gpu.ticks("p1")) == len(gpu.ticks("p2")) == 50


def test_half_a_pause_is_taken_back(gpu):
    p = gpu.run("-", command=[sys.executable, "-c", PAIR])
    gpu.until(lambda: gpu.ticks("p1") and gpu.ticks("p2"))
    gpu.set("broken", "second")
    online = gpu_turn.OnlineTurn()
    online.claim()
    out, _ = p.communicate(timeout=15)
    online.release()
    assert p.returncode == 0 and out.count("cannot be paused") == 1
    assert len(gpu.ticks("p1")) == len(gpu.ticks("p2")) == 50


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGKILL])
def test_however_the_wrapper_ends_nothing_of_its_run_stays(gpu, paused, how):
    # The GPU process sits in a session of its own, as yp-spot's inference does.
    nested = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {JOB!r}, 'deep', '60', '0'], start_new_session=True)"
    p = gpu.run("-", command=[sys.executable, "-c", nested])
    gpu.until_working("deep")
    online = gpu_turn.OnlineTurn()
    if paused:
        online.claim()
        gpu.until_paused("deep")
    pid, = gpu.job_pids()
    p.send_signal(how)
    assert p.wait(4.5) == -how
    gpu.until(lambda: not _alive(pid), 5)
    online.release()
    assert gpu.run("next", 0.1).wait(15) == 0


def test_the_next_run_never_meets_what_a_cancelled_one_left(gpu):
    nested = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {JOB!r}, 'deep', '60', '0'], start_new_session=True)"
    p = gpu.run("-", command=[sys.executable, "-c", nested])
    gpu.until_working("deep")
    pid, = gpu.job_pids()
    p.terminate()
    while gpu_turn.held(gpu_turn.RUNNING_PATH):
        time.sleep(0.001)
    assert not _alive(pid)


def test_nor_what_a_killed_one_left(gpu):
    p = gpu.run("deep", 60)
    gpu.until_working("deep")
    pid, = gpu.job_pids()
    p.kill()
    while gpu_turn.held(gpu_turn.RUNNING_PATH):
        time.sleep(0.001)
    assert not _alive(pid)


def _paused(gpu, name="batch", seconds=1.0):
    p = gpu.run(name, seconds)
    gpu.until_working(name)
    online = gpu_turn.OnlineTurn()
    assert online.claim()
    gpu.until_paused(name)
    return p, online


def test_it_comes_back_into_exactly_the_room_it_left(gpu):
    """A training that fills the card never finds more."""
    p, online = _paused(gpu)
    gpu.set("free", 2.0)
    online.release()
    assert p.wait(15) == 0


def test_a_refused_return_is_tried_again_quietly(gpu):
    p, online = _paused(gpu)
    gpu.set("no-room", 9)
    online.release()
    time.sleep(1.5)
    (gpu.root / "no-room").unlink()
    out, _ = p.communicate(timeout=15)
    assert p.returncode == 0 and len(gpu.ticks("batch")) == 50
    assert len(out.splitlines()) < 50


def test_a_run_that_is_refused_can_be_cancelled(gpu):
    p, online = _paused(gpu)
    gpu.set("no-room", 9)
    online.release()
    gpu.until((gpu.root / "refused").exists)
    p.terminate()
    assert p.wait(3) == -signal.SIGTERM


def test_a_suspended_process_that_died_does_not_hold_up_the_rest(gpu):
    """Its parent has not collected it, so its pid is still there."""
    late = f"import subprocess, sys, time; a = subprocess.Popen([sys.executable, '-c', {JOB!r}, 'dies', '60', '0']); time.sleep(6)"
    p = gpu.run("-", command=[sys.executable, "-c", late])
    gpu.until_working("dies")
    online = gpu_turn.OnlineTurn()
    online.claim()
    gpu.until_paused("dies")
    os.kill(gpu.job_pids()[0], signal.SIGKILL)
    gpu.set("no-room", 9)
    online.release()
    released = time.monotonic()
    while "going on" not in p.stdout.readline():
        assert p.poll() is None
    assert time.monotonic() - released < 1.5


def test_unreadable_locks_never_end_a_run(gpu):
    p = gpu.run("batch", 1.0)
    gpu.until_working("batch")
    gpu.set("locks-broken", "")
    time.sleep(0.3)
    (gpu.root / "locks-broken").unlink()
    online = gpu_turn.OnlineTurn()
    online.claim()
    gpu.until_paused("batch")
    gpu.set("locks-broken", "")
    online.release()
    time.sleep(0.3)
    assert not gpu.working("batch")
    (gpu.root / "locks-broken").unlink()
    assert p.wait(15) == 0 and len(gpu.ticks("batch")) == 50


def test_a_full_disk_does_not_end_a_run(gpu):
    p, online = _paused(gpu)
    gpu.set("disk-full", "")
    online.release()
    assert p.wait(15) == 0


def test_a_run_comes_back_although_the_gpu_cannot_be_read(gpu):
    p, online = _paused(gpu)
    gpu.set("smi-broken", "")
    online.release()
    out, _ = p.communicate(timeout=15)
    assert p.returncode == 0 and "cannot be read" in out


def test_nohup_still_works(gpu):
    code = "import signal, os, sys; signal.signal(signal.SIGHUP, signal.SIG_IGN); os.execv(sys.executable, [sys.executable, *sys.argv[1:]])"
    p = subprocess.Popen([sys.executable, "-c", code, str(DRIVER), "--", sys.executable, "-c", JOB, "batch", "0.5", "0"], env=gpu.env,
                         stdout=subprocess.PIPE, text=True)
    gpu.started.append(p)
    gpu.until_working("batch")
    p.send_signal(signal.SIGHUP)
    assert p.wait(15) == 0


def test_ctrl_c_reaches_the_command_once_and_it_may_take_its_time(gpu):
    """A terminal signals the whole foreground group."""
    saves = """
import os, time
n = 0
open(os.path.join(os.environ["FAKE_GPU"], "up"), "w").close()
end = time.time() + 30
while time.time() < end:
    try:
        time.sleep(0.01)
        if n: time.sleep(1.5); break
    except KeyboardInterrupt:
        n += 1
raise SystemExit(40 + n)
"""
    p = subprocess.Popen([sys.executable, str(DRIVER), "--", sys.executable, "-c", saves], env=gpu.env,
                         stdout=subprocess.PIPE, text=True, start_new_session=True)
    gpu.started.append(p)
    gpu.until((gpu.root / "up").exists)
    time.sleep(0.2)
    os.killpg(p.pid, signal.SIGINT)
    assert p.wait(15) == 41


def test_a_blind_return_without_room_lets_go_and_tries_again(gpu):
    p, online = _paused(gpu)
    gpu.set("smi-broken", "")
    gpu.set("no-room", 9)
    online.release()
    gpu.until((gpu.root / "refused").exists)
    gpu.until(lambda: not gpu_turn.held(gpu_turn.RUNNING_PATH))
    (gpu.root / "no-room").unlink()
    assert p.wait(15) == 0


def test_ctrl_c_reaches_what_a_script_runs(gpu):
    script = f"{sys.executable} -c \"$0\" deep 60 0; true"
    p = gpu.run("-", command=["bash", "-c", script, JOB])
    gpu.until_working("deep")
    p.send_signal(signal.SIGINT)
    p.wait(5)


def test_a_command_that_asks_the_terminal_fails_instead_of_hanging(gpu):
    terminal, side = pty.openpty()
    p = subprocess.Popen([sys.executable, str(DRIVER), "--", sys.executable, "-c", "input()"], env=gpu.env, stdin=side,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         preexec_fn=lambda: (os.setsid(), fcntl.ioctl(0, termios.TIOCSCTTY, 0)))
    gpu.started.append(p)
    try:
        assert p.wait(10) == 1 and "EOFError" in p.stderr.read()
    finally:
        os.close(side), os.close(terminal)


def test_a_cancel_just_before_the_start_is_not_lost(gpu, monkeypatch):
    run = gpu_run.Run(["sleep", "30"], urgent=False)
    monkeypatch.setattr(run, "_take_turn", lambda: run._cancel(signal.SIGTERM, None))
    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    started = time.monotonic()
    try:
        assert run.run() == -signal.SIGTERM
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    assert time.monotonic() - started < 5


def test_online_work_that_comes_while_the_turn_is_taken_still_goes_first(gpu, monkeypatch):
    online, looks = gpu_turn.OnlineTurn(), []
    take = gpu_turn.Lock.try_take

    def try_take(lock):
        if not looks:
            online.claim()
        return take(lock)

    def tick(_run):
        looks.append(gpu_turn.held(gpu_turn.RUNNING_PATH))
        online.release()

    monkeypatch.setattr(gpu_turn.Lock, "try_take", try_take)
    monkeypatch.setattr(gpu_run.Run, "_tick", tick)
    run = gpu_run.Run(["true"], urgent=False)
    run._take_turn()
    assert looks == [False] and gpu_turn.held(gpu_turn.RUNNING_PATH)
    run.running.drop()


def test_a_cancelled_wait_ends_at_once(gpu):
    online = gpu_turn.OnlineTurn()
    online.claim()
    p = gpu.run("batch")
    gpu.until(lambda: gpu_turn.held(gpu_turn.BATCH_PATH))
    p.terminate()
    assert p.wait(3) == -signal.SIGTERM
    online.release()


def test_a_killed_urgent_run_gives_the_gpu_back(gpu):
    batch = gpu.run("batch", 1.0)
    gpu.until_working("batch")
    urgent = gpu.run("urgent", 60, urgent=True)
    gpu.until_working("urgent")
    urgent.kill()
    assert batch.wait(15) == 0


def test_a_wrapped_command_inside_a_wrapped_command_just_runs(gpu):
    p = gpu.run("-", command=[sys.executable, str(DRIVER), "--", sys.executable, "-c", JOB, "inner", "0.1", "3"])
    assert p.wait(15) == 3 and gpu.ticks("inner")


def test_unpaused_time_only_ever_belongs_to_one_run(gpu):
    """Batches, urgent runs and online work all at once: whoever works, works alone."""
    runs = {n: gpu.run(n, 0.6, urgent=n.startswith("u")) for n in ("b1", "b2", "u1", "u2")}
    online, spans = gpu_turn.OnlineTurn(), []
    for _ in range(3):
        time.sleep(0.5)
        online.claim()
        gpu.until(lambda: not gpu_turn.held(gpu_turn.RUNNING_PATH))
        start = time.time()
        time.sleep(0.3)
        spans.append((start, time.time()))
        online.release()
    assert {n: p.wait(30) for n, p in runs.items()} == dict.fromkeys(runs, 0)
    stamps = sorted((t, n) for n in runs for t in gpu.ticks(n))
    assert len(stamps) == 4 * 30
    assert not [t for t, _ in stamps for a, b in spans if a < t < b]
    # A run's turns never interleave with another's tick by tick.
    switches = sum(x[1] != y[1] for x, y in zip(stamps, stamps[1:]))
    assert switches <= 12


def test_locks_unreadable_right_after_the_turn_was_taken_give_it_back(gpu, monkeypatch):
    """Else the run waits for the urgent one, and that one for the lock."""
    run, looks, free = gpu_run.Run(["true"], urgent=False), [], []

    def others_first():
        looks.append(1)
        if len(looks) == 2:
            raise OSError(23, "Too many open files in system")
        return None

    monkeypatch.setattr(run, "_others_first", others_first)
    monkeypatch.setattr(run, "_tick", lambda: free.append(not gpu_turn.held(gpu_turn.RUNNING_PATH)))
    run._take_turn()
    assert free == [True]
    run.running.drop()


def test_a_pause_that_failed_is_tried_again(gpu):
    gpu.env["PAUSE_AGAIN"] = "0.5"
    p = gpu.run("batch", 3.0)
    gpu.until_working("batch")
    gpu.set("broken", "usable")
    online = gpu_turn.OnlineTurn()
    online.claim()
    time.sleep(0.3)
    assert gpu.working("batch")
    (gpu.root / "broken").unlink()
    gpu.until_paused("batch")
    online.release()
    assert p.wait(15) == 0 and len(gpu.ticks("batch")) == 150


def test_an_urgent_run_can_pause_a_batch_again_after_a_pause_that_failed_once(gpu):
    gpu.env["PAUSE_AGAIN"] = "0.3"
    batch = gpu.run("batch", 4.0)
    gpu.until_working("batch")
    gpu.set("broken", "usable")
    online = gpu_turn.OnlineTurn()
    online.claim()
    time.sleep(0.3)
    (gpu.root / "broken").unlink()
    gpu.until_paused("batch")
    online.release()
    gpu.until(lambda: gpu.working("batch"))
    assert gpu.run("urgent", 0.2, urgent=True).wait(15) == 0
    assert batch.wait(15) == 0


def test_a_batch_that_keeps_others_waiting_warns(gpu):
    p = gpu.run("batch", 1.0)
    gpu.until_working("batch")
    gpu.set("host", 5.0)
    online = gpu_turn.OnlineTurn()
    online.claim()
    out, _ = p.communicate(timeout=15)
    online.release()
    warning, = [line for line in out.splitlines() if "WARNING" in line]
    assert "online work is waiting" in warning and "10.0 GiB" in warning and "5.0 GiB" in warning


def test_what_the_last_holder_signed_says_nothing_about_the_next(gpu, monkeypatch):
    gpu_turn.RUNNING_PATH.write_text('{"run": "old", "command": "old", "pausable": false, "urgent": false}')
    batch = gpu_run.Run(["true"], urgent=False)
    monkeypatch.setattr(batch, "_sign", lambda: None)  # not that far yet
    batch._take_turn()
    gpu_run.Run(["true"], urgent=True)._check_holder(announce=False)
    batch.running.drop()


def test_a_second_urgent_run_waits_even_without_host_memory(gpu):
    """The first is not paused for it, so nothing has to be parked."""
    a = gpu.run("a", 1.5, urgent=True)
    gpu.until_working("a")
    gpu.set("host", 5.0)
    b = gpu.run("b", 0.2, urgent=True)
    assert (a.wait(15), b.wait(15)) == (0, 0)
    assert gpu.ticks("a")[-1] < gpu.ticks("b")[0]


def _watcher(p) -> int:
    children = Path(f"/proc/{p.pid}/task/{p.pid}/children").read_text().split()
    return next((int(c) for c in children if b"--clean-up-after" in Path(f"/proc/{c}/cmdline").read_bytes()), 0)


@pytest.mark.parametrize("paused", [False, True])
def test_killing_the_wrapper_and_its_watcher_at_once_ends_the_command(gpu, paused):
    p = gpu.run("batch", 30.0)
    gpu.until_working("batch")
    pid, = gpu.job_pids()
    online = gpu_turn.OnlineTurn()
    if paused:
        online.claim()
        gpu.until_paused("batch")
    for victim in (_watcher(p), p.pid):
        os.kill(victim, signal.SIGKILL)
    gpu.until(lambda: not _alive(pid), 5)
    online.release()


def test_a_watcher_that_died_is_replaced(gpu):
    p = gpu.run("-", command=[sys.executable, "-c",
                              f"import subprocess, sys; subprocess.run([sys.executable, '-c', {JOB!r}, 'deep', '60', '0'])"])
    gpu.until_working("deep")
    pid, = gpu.job_pids()
    first = _watcher(p)
    os.kill(first, signal.SIGKILL)
    gpu.until(lambda: _watcher(p) not in (0, first), 5)
    p.kill()
    gpu.until(lambda: not _alive(pid), 5)


def test_ctrl_z_does_not_stop_it_from_stepping_aside(gpu):
    p = gpu.run("batch", 1.5)
    gpu.until_working("batch")
    p.send_signal(signal.SIGTSTP)
    online = gpu_turn.OnlineTurn()
    online.claim()
    gpu.until_paused("batch")
    p.send_signal(signal.SIGTSTP)
    online.release()
    assert p.wait(15) == 0 and len(gpu.ticks("batch")) == 75
