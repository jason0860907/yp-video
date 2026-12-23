"""The court identify ships and the labeling page pre-draws: every camera position from the frames
tracking kept, the main position's lines (and marks when accepted), and identify carrying on
without a court when the court fit fails or hangs."""

import logging
import time

from fixtures.court_scene import look_at, video
from yp_video.core.jsonl import write_jsonl
from yp_video.court import evidence
from yp_video.extraction import court_prefill as cp
from yp_video.tracklets import store

SIZE = (1920, 1080)
THETA = look_at((-4.0, -5.0, 2.4))


def _tracked(tmp_path, monkeypatch, thetas, stem="v"):
    monkeypatch.setattr(store, "TRACKS_DIR", tmp_path)
    frames, records = video(thetas)
    write_jsonl(store.tracks_path(stem), {"video": stem, "frame_size": list(SIZE), "fps": 30.0}, records)
    store.save_court_frames(stem, frames)
    return stem


def test_prefill_main_segment_guides_and_points(tmp_path, monkeypatch):
    stem = _tracked(tmp_path, monkeypatch, [THETA] * 8)
    court = cp.court_prefill(stem, "no-video.mp4", [])
    auto = cp.court_json(court)
    assert auto["frame_size"] == [1920, 1080] and auto["main"] == 0 and auto["spans"] == [{"start": 0.0, "position": 0}]
    pos = auto["positions"][0]
    assert pos["decision"] == "accept" and len(pos["net_image"]) == 4 and len(pos["theta"]) >= 7
    guides, points = cp.main_fields(auto)
    assert guides == pos["guides"] and points == pos["points"] and len(points) >= 8
    evidence.save(tmp_path / "ev", court.evidence)
    ev = evidence.load(tmp_path / "ev", 0)
    assert ev.bg.shape == (1080, 1920, 3) and ev.feet.shape[1] == 2 and len(ev.boxes) == len(ev.scores) > 0


def test_main_position_asked_gives_lines_only():
    auto = {"main": 1, "positions": [
        {"decision": "accept", "guides": [[[0, 0], [1, 1]]], "points": {"left_near": [0.1, 0.9]}},
        {"decision": "ask", "guides": [[[0.2, 0.5], [0.8, 0.5]]], "points": {"left_near": [0.2, 0.8]}}]}
    assert cp.main_fields(auto) == ([[[0.2, 0.5], [0.8, 0.5]]], {})
    assert cp.main_fields(None) == ([], {})


def test_prefill_without_kept_frames_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "TRACKS_DIR", tmp_path)
    write_jsonl(store.tracks_path("old"), {"video": "old", "frame_size": list(SIZE)}, [])
    assert cp.court_prefill("old", "no-video.mp4", []) is None


def test_frames_at_reads_the_video_at_the_times_asked(tmp_path):
    import cv2
    import numpy as np
    path = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(90):
        writer.write(np.full((48, 64, 3), i, np.uint8))
    writer.release()
    got = cp.frames_at(str(path), 30.0)([1.0, 2.5, 10.0])     # 10 s lies past the end
    assert [(f, t) for f, t, _ in got] == [(30, 1.0), (75, 2.5)] and got[0][2].shape == (48, 64, 3)


def _gives(value):
    return value


def _raises():
    raise RuntimeError("court broke")


def _hangs():
    time.sleep(60)


def test_court_run_hands_back_the_result():
    assert cp.CourtRun(_gives, {"main": 0}).result() == {"main": 0}


def test_identify_survives_court_failure(caplog):
    with caplog.at_level(logging.ERROR):
        assert cp.CourtRun(_raises).result() is None
    assert "court broke" in caplog.text


def test_identify_survives_court_hang(caplog):
    run = cp.CourtRun(_hangs, timeout=2)
    t0 = time.time()
    with caplog.at_level(logging.ERROR):
        assert run.result() is None
    assert time.time() - t0 < 10 and not run.process.is_alive()
    assert "timed out" in caplog.text


def test_court_job_writes_evidence(tmp_path, monkeypatch):
    stem = _tracked(tmp_path, monkeypatch, [THETA] * 8)
    auto = cp.court_job(stem, "no-video.mp4", [], str(tmp_path / "ev"))
    assert auto["positions"][0]["decision"] == "accept"
    assert sorted(p.name for p in (tmp_path / "ev").iterdir()) == ["0.jpg", "0.json"]
    assert 0 < evidence.load(tmp_path / "ev", 0).top < 1080


def _hangs_with_child(pidfile):
    """A court that started a worker of its own (autocal's pool) and hangs."""
    import subprocess
    import sys
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    open(pidfile, "w").write(str(child.pid))
    time.sleep(60)


def _gone(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def test_court_ends_with_identify_killed(tmp_path):
    """identify killed outright (job cancelled, worker restarted): its court and the court's
    workers end too, long before the court's own deadline."""
    import os
    import signal
    import subprocess
    import sys
    from pathlib import Path
    pidfile = tmp_path / "grandchild"
    parent = subprocess.Popen([sys.executable, "-c", (
        "import sys, time; sys.path.insert(0, sys.argv[1]);"
        "from test_court_prefill import _hangs_with_child; from yp_video.extraction import court_prefill as cp;"
        "run = cp.CourtRun(_hangs_with_child, sys.argv[2], timeout=60); print(run.process.pid, flush=True); time.sleep(60)"),
        str(Path(__file__).parent), str(pidfile)], stdout=subprocess.PIPE, text=True)
    court = int(parent.stdout.readline())
    t0 = time.time()
    while not pidfile.exists() or not pidfile.read_text():
        assert time.time() - t0 < 20
        time.sleep(0.1)
    worker = int(pidfile.read_text())
    os.kill(parent.pid, signal.SIGKILL)
    parent.wait()
    t0 = time.time()
    while not (_gone(court) and _gone(worker)):
        assert time.time() - t0 < 10, "court outlived identify"
        time.sleep(0.2)


def test_court_that_cannot_start_is_no_court(monkeypatch, caplog):
    from multiprocessing.context import SpawnProcess

    def refuse(self):
        raise OSError(11, "Resource temporarily unavailable")
    monkeypatch.setattr(SpawnProcess, "start", refuse)
    with caplog.at_level(logging.ERROR):
        run = cp.CourtRun(_gives, {"main": 0})
        assert run.result() is None
        run.cancel()
    assert "could not start" in caplog.text
