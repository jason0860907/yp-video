import json
from pathlib import Path

import numpy as np
import pytest

from yp_video.action.grammar import FrameScores, apply

LABELS = ["antenna", "block", "ground", "net", "receive", "score", "serve", "set", "spike"]
FPS = 30.0
PAD_S = 2.0
FIXTURE = Path(__file__).parent / "fixtures" / "grammar"


def _frames(peaks: dict[tuple[int, str], float], *, seconds: float = 20.0, fps: float = FPS, stride: int = 1) -> FrameScores:
    """Score rows for native frames 0, stride, 2*stride, ...; ``peaks`` keyed by native frame."""
    rows = int(seconds * fps) // stride
    scores = np.zeros((rows, 1 + len(LABELS)), np.float32)
    for (frame, label), value in peaks.items():
        scores[frame // stride, 1 + LABELS.index(label)] = value
    xy = np.tile(np.array([[0.25, 0.75]], np.float32), (rows, 1))
    visible = np.ones(rows, bool)
    return FrameScores(LABELS, scores, xy, visible, fps, stride)


def _ev(frame: int, label: str, score: float = 0.9) -> dict:
    return {"frame": frame, "label": label, "xy": [0.5, 0.5], "visible": True, "score": score}


RALLY = [(3.0, 12.0)]   # padded: 1 s .. 14 s = frames 30 .. 420


def _run(events, peaks, thresholds, rallies=RALLY, **kw):
    return apply(events, rallies, _frames(peaks, **kw), thresholds, pad_s=PAD_S)


def _summary(events):
    return [(e["frame"], e["label"], e.get("rule")) for e in events]


# ---- one test per rule ----

def test_serve_fill_adds_the_best_serve_before_the_first_touch() -> None:
    events = [_ev(150, "receive"), _ev(200, "set"), _ev(250, "spike")]
    out = _run(events, {(100, "serve"): 0.3, (90, "serve"): 0.2}, {"serve_fill": 0.08})

    assert _summary(out.events)[0] == (100, "serve", "serve_fill")
    added = out.events[0]
    assert "score" not in added
    assert added["rule_score"] == pytest.approx(0.3)
    assert added["xy"] == [0.25, 0.75] and added["visible"] is True


def test_serve_fill_below_threshold_adds_nothing() -> None:
    events = [_ev(150, "receive"), _ev(200, "set")]
    out = _run(events, {(100, "serve"): 0.05}, {"serve_fill": 0.08})
    assert _summary(out.events) == _summary(events)


def test_serve_fill_reads_the_first_touch_by_frame() -> None:
    """The pass lists events grouped by label: the first listed touch (a
    receive) is not the rally's first (a jump serve spotted as a spike)."""
    events = [_ev(200, "receive"), _ev(150, "spike")]
    out = _run(events, {(149, "serve"): 0.5, (100, "serve"): 0.2}, {"serve_fill": 0.08})
    assert _summary(out.events) == [(100, "serve", "serve_fill"), (150, "spike", None), (200, "receive", None)]


def test_serve_relabel_turns_a_first_touch_into_the_serve() -> None:
    events = [_ev(150, "spike"), _ev(200, "receive")]
    out = _run(events, {(150, "serve"): 0.3}, {"serve_fill": 0.08, "serve_relabel": 0.08})
    assert _summary(out.events) == [(150, "serve", "serve_relabel"), (200, "receive", None)]
    assert out.events[0]["score"] == 0.9


def test_serve_relabel_only_when_nothing_was_filled() -> None:
    events = [_ev(150, "spike"), _ev(200, "receive")]
    out = _run(events, {(100, "serve"): 0.3, (150, "serve"): 0.3}, {"serve_fill": 0.08, "serve_relabel": 0.08})
    assert _summary(out.events) == [(100, "serve", "serve_fill"), (150, "spike", None), (200, "receive", None)]


def test_serve_relabel_below_threshold_keeps_the_touch() -> None:
    events = [_ev(150, "spike"), _ev(200, "receive")]
    out = _run(events, {(150, "serve"): 0.05}, {"serve_relabel": 0.08})
    assert _summary(out.events) == _summary(events)


def test_receive_fill_adds_a_receive_between_serve_and_set() -> None:
    events = [_ev(100, "serve"), _ev(200, "set"), _ev(250, "spike")]
    out = _run(events, {(150, "receive"): 0.2}, {"receive_fill": 0.05, "receive_relabel": 0.08})
    assert _summary(out.events) == [
        (100, "serve", None), (150, "receive", "receive_fill"), (200, "set", None), (250, "spike", None)]


def test_receive_relabel_turns_the_set_after_a_serve_into_a_receive() -> None:
    events = [_ev(100, "serve"), _ev(200, "set"), _ev(250, "spike")]
    out = _run(events, {(200, "receive"): 0.1}, {"receive_fill": 0.05, "receive_relabel": 0.08})
    relabelled = out.events[1]
    assert (relabelled["frame"], relabelled["label"], relabelled["rule"]) == (200, "receive", "receive_relabel")
    assert relabelled["score"] == 0.9


def test_set_relabel_makes_the_middle_of_receive_receive_spike_a_set() -> None:
    events = [_ev(100, "serve"), _ev(150, "receive"), _ev(200, "receive"), _ev(250, "spike")]
    out = _run(events, {(200, "set"): 0.02}, {"set_relabel": 0.01})
    assert _summary(out.events)[2] == (200, "set", "set_relabel")


def test_mid_end_drop_removes_an_end_event_followed_by_a_touch() -> None:
    events = [_ev(100, "serve"), _ev(150, "ground", 0.3), _ev(200, "receive"), _ev(300, "ground", 0.9)]
    out = _run(events, {}, {"mid_end_drop": 0.5})
    assert _summary(out.events) == [(100, "serve", None), (200, "receive", None), (300, "ground", None)]
    assert _summary(out.dropped) == [(150, "ground", "mid_end_drop")]


def test_end_dedupe_keeps_only_the_highest_end_event() -> None:
    events = [_ev(100, "serve"), _ev(300, "ground", 0.4), _ev(330, "score", 0.7)]
    out = _run(events, {}, {"end_dedupe": 1.01})
    assert _summary(out.events) == [(100, "serve", None), (330, "score", None)]
    assert _summary(out.dropped) == [(300, "ground", "end_dedupe")]


def test_ground_fill_adds_a_ground_after_the_last_touch() -> None:
    events = [_ev(100, "serve"), _ev(150, "receive")]
    # Window ends 1 s after the rally end (frame 390): a later peak is out of reach.
    out = _run(events, {(300, "ground"): 0.3, (395, "ground"): 0.9}, {"ground_fill": 0.2})
    assert _summary(out.events)[-1] == (300, "ground", "ground_fill")


def test_net_fill_end_adds_a_net_between_the_last_touch_and_the_end() -> None:
    events = [_ev(100, "serve"), _ev(300, "ground")]
    out = _run(events, {(200, "net"): 0.3}, {"net_fill_end": 0.2})
    assert _summary(out.events) == [(100, "serve", None), (200, "net", "net_fill_end"), (300, "ground", None)]


def test_no_net_is_filled_mid_rally() -> None:
    events = [_ev(100, "serve"), _ev(200, "receive")]
    out = _run(events, {(150, "net"): 0.9}, {"net_fill_end": 0.2})
    assert _summary(out.events) == _summary(events)


def test_net_fill_needs_the_pair_adjacent() -> None:
    """A net already between the last touch and the end: neither neighbouring pair is a fill pair."""
    events = [_ev(100, "spike"), _ev(140, "net"), _ev(300, "ground")]
    out = _run(events, {(200, "net"): 0.3}, {"net_fill_end": 0.2})
    assert _summary(out.events) == _summary(events)


# ---- thresholds ----

def test_empty_thresholds_is_identity() -> None:
    events = [_ev(150, "set"), _ev(200, "set"), _ev(250, "spike")]
    out = _run(events, {(100, "serve"): 0.9, (175, "receive"): 0.9, (300, "ground"): 0.9}, {})
    assert out.events == events
    assert out.dropped == []


def test_missing_rule_key_skips_that_rule() -> None:
    events = [_ev(150, "receive"), _ev(200, "set")]
    peaks = {(100, "serve"): 0.9, (300, "ground"): 0.9}
    out = _run(events, peaks, {"ground_fill": 0.2})
    assert [e.get("rule") for e in out.events] == [None, None, "ground_fill"]


def test_unknown_rule_key_raises() -> None:
    with pytest.raises(ValueError, match="serve_fil"):
        _run([_ev(100, "serve")], {}, {"serve_fil": 0.08})


# ---- edge cases ----

def test_rule_class_missing_from_scores_raises_up_front() -> None:
    frames = _frames({})
    frames = frames._replace(labels=[label for label in LABELS if label != "net"])
    with pytest.raises(ValueError, match="'net'"):
        apply([], [], frames, {"serve_fill": 0.08, "net_fill_end": 0.1}, pad_s=PAD_S)
    assert apply([], [], frames, {"serve_fill": 0.08}, pad_s=PAD_S).events == []


def test_fill_skips_occupied_frame() -> None:
    """The best ground frame already holds a (low-score) net: nothing is added there."""
    events = [_ev(100, "serve"), _ev(200, "receive"), _ev(300, "net", 0.2)]
    out = _run(events, {(300, "ground"): 0.9}, {"ground_fill": 0.2})
    assert _summary(out.events) == _summary(events)


def test_rally_without_touches() -> None:
    out = _run([], {}, {"serve_fill": 0.08, "receive_fill": 0.05, "receive_relabel": 0.08, "set_relabel": 0.01,
                        "end_dedupe": 1.01, "mid_end_drop": 0.5, "net_fill_end": 0.2})
    assert out == ([], [])
    # With no touch the ground window starts at the rally start.
    out = _run([], {(150, "ground"): 0.3}, {"ground_fill": 0.2})
    assert _summary(out.events) == [(150, "ground", "ground_fill")]


def test_block_untouched() -> None:
    """A block is never added, and a block after a serve is not relabelled to a receive."""
    events = [_ev(100, "serve"), _ev(200, "block"), _ev(250, "set")]
    out = _run(events, {(200, "receive"): 0.9, (220, "block"): 0.9},
               {"receive_fill": 0.05, "receive_relabel": 0.08, "set_relabel": 0.01})
    assert _summary(out.events) == _summary(events)


def test_stride_two() -> None:
    """The same 60 fps video sampled every frame or every other frame: same output times."""
    events = [_ev(300, "set"), _ev(400, "spike"), _ev(800, "ground")]
    peaks = {(200, "serve"): 0.3, (300, "receive"): 0.1, (650, "net"): 0.3}
    thresholds = json.loads((FIXTURE / "thresholds.json").read_text())
    outs = [_run(events, peaks, thresholds, rallies=[(4.0, 12.0)], fps=60.0, stride=s) for s in (1, 2)]
    assert _summary(outs[0].events) == _summary(outs[1].events)
    assert _summary(outs[0].events) == [
        (200, "serve", "serve_fill"), (300, "receive", "receive_relabel"), (400, "spike", None),
        (650, "net", "net_fill_end"), (800, "ground", None)]


def test_matches_offline_experiment() -> None:
    online = json.loads((FIXTURE / "online_events.json").read_text())
    rallies = [(r["start"], r["end"]) for r in json.loads((FIXTURE / "rallies.json").read_text())]
    thresholds = json.loads((FIXTURE / "thresholds.json").read_text())
    expected = json.loads((FIXTURE / "expected_events.json").read_text())
    npz = np.load(FIXTURE / "scores.npz")
    frames = FrameScores([str(x) for x in npz["labels"]], npz["scores"], npz["xy"], npz["visible"],
                         float(npz["fps"]), int(npz["stride"]))

    out = apply(online, rallies, frames, thresholds, pad_s=2.0)

    assert [(e["frame"], e["label"], e.get("rule")) for e in out.events] == \
        [(e["frame"], e["label"], e["rule"]) for e in expected]
    assert len(out.dropped) == 2
