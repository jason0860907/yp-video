"""Contracts for complete frames and the client-cuttable suggestion tree."""

import numpy as np

from yp_video.extraction.identify import _full_frame


def test_landscape_export_keeps_the_complete_frame_and_ratio():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    image, box = _full_frame(frame, [900, 400, 1000, 700])

    assert image.shape == (252, 448, 3)
    assert image.shape[1] / image.shape[0] == 448 / 252
    assert box == (900 / 1920, 400 / 1080, 1000 / 1920, 700 / 1080)


def test_portrait_export_keeps_the_complete_frame_and_ratio():
    frame = np.zeros((1920, 1080, 3), dtype=np.uint8)

    image, box = _full_frame(frame, [100, 300, 500, 1500])

    assert image.shape == (448, 252, 3)
    assert box == (100 / 1080, 300 / 1920, 500 / 1080, 1500 / 1920)


def test_box_is_clamped_to_the_complete_frame_edges():
    frame = np.zeros((400, 800, 3), dtype=np.uint8)

    image, box = _full_frame(frame, [-20, 100, 900, 450])

    assert image.shape == (224, 448, 3)
    assert box == (0.0, 0.25, 1.0, 1.0)


def test_small_source_returns_the_exact_complete_frame():
    frame = np.arange(300 * 400 * 3, dtype=np.uint8).reshape((300, 400, 3))

    image, _box = _full_frame(frame, [100, 80, 200, 240])

    assert image is frame
    assert np.array_equal(image, frame)


def test_invalid_boxes_are_rejected():
    frame = np.zeros((400, 800, 3), dtype=np.uint8)

    assert _full_frame(frame, [100, 100, 100, 300]) is None
    assert _full_frame(frame, [-100, 100, -10, 300]) is None
    assert _full_frame(frame, [100, 100, float("nan"), 300]) is None
    assert _full_frame(frame, [100, 100, 300]) is None


def test_no_action_events_returns_completed_empty_identification():
    from pathlib import Path
    from unittest.mock import patch

    from yp_video.extraction.identify import identify_players
    with patch('yp_video.extraction.pipeline.load_events',return_value=[]), \
         patch('yp_video.action.spot_pass.run_spot_pass') as inference:
        result=identify_players(Path('/tmp/empty.mp4'),fusion_checkpoint=Path('/tmp/model.pt'))
    assert not result.units and result.vectors.shape == (0, 0)
    inference.assert_not_called()


def _run_cli(tmp_path, result, extra=()):
    import json
    import sys
    from unittest.mock import patch

    from yp_video.extraction import identify

    out, vectors = tmp_path / "identify.json", tmp_path / "identify.vectors"
    argv = ["identify", "--video", str(tmp_path / "v.mp4"), "--out", str(out),
            "--vectors-out", str(vectors), "--fusion-checkpoint", str(tmp_path / "m.pt"), *extra]
    with patch.object(sys, "argv", argv), patch.object(identify, "identify_players", return_value=result) as run:
        identify._main()
    _run_cli.call = run.call_args
    return json.loads(out.read_text(encoding="utf-8")), vectors.read_bytes()


def _result(vectors):
    from yp_video.extraction.identify import IdentifyResult, IdentifyUnit

    units = tuple(IdentifyUnit(key=f"e:{i}", event_ids=(str(i),), images=()) for i in range(len(vectors)))
    return IdentifyResult(embedder="clip-reident-masked-win30", units=units,
                          vectors=vectors, feet={}, actors={}, ball=None, court_guides=[], court_points={},
                          court_auto=None)


def test_cli_writes_unit_vectors_as_float16_rows(tmp_path):
    vectors = np.array([[0.6, 0.8, 0.0], [0.0, 0.6, 0.8]], dtype=np.float32)
    payload, raw = _run_cli(tmp_path, _result(vectors))
    assert payload["version"] == 8
    assert "linkage" not in payload and "threshold" not in payload
    assert payload["vector_dim"] == 3
    assert np.array_equal(np.frombuffer(raw, dtype="<f2").reshape(2, 3), vectors.astype("<f2"))


def test_no_action_events_writes_empty_vectors(tmp_path):
    payload, raw = _run_cli(tmp_path, _result(np.empty((0, 0), np.float32)))
    assert raw == b""
    assert payload["vector_dim"] == 0


def test_cli_passes_folder_courts_and_evidence_dir(tmp_path):
    import json

    cals = [{"match_id": "m0", "frame_size": [1920, 1080], "segments": [{"start": 0.0, "points": {}}]}]
    (tmp_path / "seeds.json").write_text(json.dumps(cals))
    auto = {"frame_size": [1920, 1080], "positions": [], "spans": [], "main": 0}
    from dataclasses import replace
    result = replace(_result(np.empty((0, 0), np.float32)), court_auto=auto)
    payload, _ = _run_cli(tmp_path, result, ["--court-seeds", str(tmp_path / "seeds.json"),
                                             "--court-evidence", str(tmp_path / "ev")])
    assert payload["version"] == 8 and payload["court_auto"] == auto
    assert _run_cli.call.kwargs["court_calibrations"] == cals
    assert _run_cli.call.kwargs["court_evidence"] == tmp_path / "ev"
    payload, _ = _run_cli(tmp_path, _result(np.empty((0, 0), np.float32)))
    assert payload["court_auto"] is None and _run_cli.call.kwargs["court_calibrations"] == []
