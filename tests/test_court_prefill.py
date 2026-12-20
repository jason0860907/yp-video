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
    write_jsonl(store.tracks_path(stem), {"video": stem, "frame_size": list(SIZE)}, records)
    store.save_court_frames(stem, frames)
    return stem


def test_prefill_main_segment_guides_and_points(tmp_path, monkeypatch):
    stem = _tracked(tmp_path, monkeypatch, [THETA] * 8)
    court = cp.court_prefill(stem, [])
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
    assert cp.court_prefill("old", []) is None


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
    auto = cp.court_job(stem, [], str(tmp_path / "ev"))
    assert auto["positions"][0]["decision"] == "accept"
    assert sorted(p.name for p in (tmp_path / "ev").iterdir()) == ["0.jpg", "0.json"]
    assert 0 < evidence.load(tmp_path / "ev", 0).top < 1080
