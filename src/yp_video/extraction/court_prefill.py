"""The court of one tracked video, every camera position of it (court/autocal.py), for identify —
which ships it in its result so the app pre-draws it — and for the labeling page.

Tracking keeps the frames the court is fitted on (tracklets/store.save_court_frames) and knows
where the players stand; a view seen too briefly in them is looked at again in the video itself
(frames_at). A video tracked before those frames were kept has no court until it is tracked again.

Identify runs the fit in a process of its own beside its GPU stages (CourtRun): a court that fails
or hangs costs the court, never the identification; a court whose identify was killed ends itself.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from multiprocessing import get_context

from yp_video.core.frames import read_frames
from yp_video.court import autocal, evidence
from yp_video.tracklets.store import load_court_frames, open_track_masks, tracklet_data

log = logging.getLogger(__name__)

#: Identify waits this long for the court, counted from its start (the slowest experiment video:
#: ~4 positions x 15 s; more than five times that).
COURT_TIMEOUT_S = 300


def frames_at(video: str, fps: float):
    """times -> [(frame number, time s, image BGR)] of ``video`` (a path or URL), those that decode."""
    def at(times: list[float]) -> list:
        return [(f, f / fps, im) for f, im in read_frames(video, {round(t * fps) for t in times}) if im is not None]
    return at


def court_prefill(stem: str, video: str, calibrations: list[dict]) -> autocal.AutoCourt | None:
    """Every camera position of this tracked video (``video``: its path or URL); None when tracking
    kept no frames. ``calibrations``: courts settled in the same folder (autocal.seeds_from_calibrations)."""
    frames = load_court_frames(stem)
    if not frames:
        return None
    data = tracklet_data(stem)
    frame_size = tuple(data.meta["frame_size"])
    seeds = autocal.seeds_from_calibrations(calibrations, autocal.working_size(frame_size))
    masks = open_track_masks(stem)
    try:
        return autocal.calibrate(frames, data.records, masks, frame_size, seeds, frames_at(video, data.meta["fps"]))
    finally:
        if masks is not None:
            masks.close()


def court_json(court: autocal.AutoCourt | None) -> dict | None:
    return None if court is None else autocal.to_json(court)


def court_job(stem: str, video: str, calibrations: list[dict], evidence_dir: str | None) -> dict | None:
    """court_prefill as identify ships it, each position's evidence written to ``evidence_dir``."""
    court = court_prefill(stem, video, calibrations)
    if court is not None and evidence_dir:
        evidence.save(evidence_dir, court.evidence)
    return court_json(court)


def main_fields(auto: dict | None) -> tuple[list, dict]:
    """(guides, points) of the main position — what an app that knows one court draws: the marks
    only when that position was accepted."""
    if not auto or not auto["positions"]:
        return [], {}
    main = auto["positions"][auto["main"]]
    return main["guides"], main["points"] if main["decision"] == "accept" else {}


#: The court ends itself this long after identify's deadline, should identify not have ended it.
_GRACE_S = 5.0


def _watch(parent: int, deadline: float) -> None:
    """End the court's group once identify is gone (killed, so it never ended the court) or the
    deadline has passed (CLOCK_MONOTONIC is system-wide on Linux)."""
    while os.getppid() == parent and time.monotonic() < deadline:
        time.sleep(0.5)
    os.killpg(0, signal.SIGKILL)


def _child(conn, target, args, deadline) -> None:
    os.setpgrp()   # its own group: ending it ends the workers it spawns (autocal's pool) too
    threading.Thread(target=_watch, args=(os.getppid(), deadline + _GRACE_S), daemon=True).start()
    try:
        conn.send(("ok", target(*args)))
    except BaseException as exc:  # noqa: BLE001 — handed to the parent, which logs it
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


class CourtRun:
    """``target(*args)`` (importable, its result picklable) in a spawned process, started now.
    result() waits until ``timeout`` s after the start and gives None — logged — when the target
    raised or ran out of time; the process and any it started are ended either way."""

    def __init__(self, target, *args, timeout: float = COURT_TIMEOUT_S):
        ctx = get_context("spawn")
        self._conn, child = ctx.Pipe(duplex=False)
        self._deadline = time.monotonic() + timeout
        self._timeout = timeout
        self.process = ctx.Process(target=_child, args=(child, target, args, self._deadline), name="court")
        try:
            self.process.start()
        except Exception as exc:  # noqa: BLE001 — no court, identify goes on
            log.error("court fit could not start: %s", exc)
            self.process = None
        child.close()

    def result(self):
        if self.process is None:
            self._conn.close()
            return None
        try:
            if not self._conn.poll(max(0.0, self._deadline - time.monotonic())):
                log.error("court fit timed out after %.0f s", self._timeout)
                return None
            status, value = self._conn.recv()
        except EOFError:
            log.error("court fit process died (exit code %s)", self.process.exitcode)
            return None
        finally:
            self.cancel()
        if status == "error":
            log.error("court fit failed: %s", value)
            return None
        return value

    def cancel(self) -> None:
        """End the process and any it started (nothing when it is already gone or never started)."""
        self._conn.close()
        if self.process is None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if self.process.is_alive():   # ended before it made its group
            self.process.kill()
        self.process.join()
