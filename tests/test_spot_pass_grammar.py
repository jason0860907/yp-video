"""The volleyball grammar inside one SPOT pass: applied to the actions only,
from the package's ``action_fix_rules``, over the pass's rallies — with the
yp-spot subprocess replaced by a fake."""

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from yp_video.action import grammar, spot_pass
from yp_video.action.predict import SpotInference
from yp_video.action.segments import event_timeline
from yp_video.action.spot_pass import (
    RallyOptions,
    SpotOptions,
    action_timeline,
    dropped_timeline,
    run_spot_pass,
    write_actions_jsonl,
)
from yp_video.core.jsonl import read_jsonl

FPS = 30.0
META = {"fps": FPS, "num_frames": 3000, "duration": 100.0}
RALLY = RallyOptions(min_score=0.5, max_gap_s=2.0, min_duration_s=4.0)
SPOT = SpotOptions(batch_size=4, num_workers=0)
LABELS = ["antenna", "block", "ground", "net", "receive", "score", "serve", "set", "spike"]
PAD_S = 2.0


def _ev(frame: int, label: str, score: float = 0.9) -> dict:
    return {"frame": frame, "label": label, "score": score, "xy": [0.5, 0.5], "visible": True}


# One rally 10–20 s: frames 300–600, padded 240–660.
RALLY_RECORDS = [{"video": "v", "events": [
    {"frame": f, "score": 0.9} for f in range(300, 601, 6)
]}]
# No serve among the actions; the model's serve at 320 sits below the cut.
ACTION_RECORDS = [{"video": "v", "events": [
    _ev(360, "receive"), _ev(400, "set"), _ev(450, "spike"), _ev(500, "score"),
    _ev(320, "serve", 0.1),
]}]


def _frame_scores(peaks: dict[tuple[int, str], float]) -> dict:
    scores = np.zeros((3000, 1 + len(LABELS)), np.float16)
    for (frame, label), value in peaks.items():
        scores[frame, 1 + LABELS.index(label)] = value
    return {
        "labels": np.array(LABELS),
        "scores": scores,
        "xy": np.full((3000, 2), 0.25, np.float32),
        "visible": np.ones(3000, bool),
        "stride": np.array(1),
    }


SERVE_AT_320 = _frame_scores({(320, "serve"): 0.1})


@pytest.fixture
def checkpoint(tmp_path) -> Path:
    path = tmp_path / "checkpoint_best.pt"
    (tmp_path / "config.json").write_text(json.dumps({"action_fix_rules": {"serve_fill": 0.08}}))
    return path


def _run(checkpoint, *, tasks=("rally", "action"), grammar_on=True, actions=ACTION_RECORDS,
         frame_scores=SERVE_AT_320, script=None, **kwargs):
    predictions = {"rally": RALLY_RECORDS, "action": actions}

    def fake(source, **call):
        for task, events in script or []:
            call["on_events"](task, events)
        return SpotInference(
            {task: predictions[task] for task in call["tasks"]},
            {"action": frame_scores} if frame_scores is not None and "action" in call["tasks"] else {},
        )

    with (
        mock.patch.object(spot_pass, "run_spot_inference", side_effect=fake),
        mock.patch.object(spot_pass, "probe_video_metadata", return_value=META),
    ):
        return run_spot_pass(
            "v.mp4", checkpoint=checkpoint, tasks=tasks, rally=RALLY, spot=SPOT,
            rally_pad_s=PAD_S, grammar=grammar_on, **kwargs,
        )


def _summary(records):
    return [(e["frame"], e["label"], e.get("rule")) for e in records[0]["events"]]


def test_grammar_off_keeps_events(tmp_path):
    # No package config at all: grammar off never reads it.
    result = _run(tmp_path / "checkpoint_best.pt", grammar_on=False)
    assert _summary(result.actions) == [(360, "receive", None), (400, "set", None),
                                        (450, "spike", None), (500, "score", None)]
    assert [e["frame"] for e in result.action_candidates[0]["events"]] == [320]
    assert result.action_dropped is None


def test_grammar_on_applies(checkpoint, tmp_path):
    result = _run(checkpoint)
    assert _summary(result.actions) == [(320, "serve", "serve_fill"), (360, "receive", None),
                                        (400, "set", None), (450, "spike", None), (500, "score", None)]
    serve = result.actions[0]["events"][0]
    assert "score" not in serve and serve["rule_score"] == pytest.approx(0.1, abs=1e-3)
    assert result.action_dropped == [{"video": "v", "events": []}]

    # The actions file — what identify picks actors for — holds the filled serve.
    write_actions_jsonl(result, tmp_path / "v_actions.jsonl", video_path=Path("v.mp4"))
    meta, events = read_jsonl(tmp_path / "v_actions.jsonl")
    assert [e["frame"] for e in events] == [320, 360, 400, 450, 500]
    assert events[0] == {"frame": 320, "label": "serve", "xy": [0.25, 0.25], "visible": True}
    assert meta["num_events"] == 5


def test_missing_thresholds_raises(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"tasks": ["rally", "action"]}))
    with pytest.raises(ValueError, match="action_fix_rules"):
        _run(tmp_path / "checkpoint_best.pt")


def test_missing_frame_scores_raises(checkpoint):
    with pytest.raises(ValueError, match="per-frame action scores"):
        _run(checkpoint, frame_scores=None)


def test_fill_removes_same_frame_candidate(checkpoint):
    result = _run(checkpoint)
    # The serve filled at 320 was the below-cut candidate at 320: one id, one list.
    assert result.action_candidates == [{"video": "v", "events": []}]


def test_dropped_end_at_a_filled_frame_is_not_reported(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(
        {"action_fix_rules": {"mid_end_drop": 1.01, "net_fill_mid": 0.1}}))
    actions = [{"video": "v", "events": [_ev(330, "serve"), _ev(400, "score", 0.3), _ev(450, "receive")]}]
    result = _run(tmp_path / "checkpoint_best.pt", actions=actions,
                  frame_scores=_frame_scores({(400, "net"): 0.5}))
    # mid_end_drop takes the score at 400 out, then net_fill_mid puts a net there.
    assert _summary(result.actions) == [(330, "serve", None), (400, "net", "net_fill_mid"), (450, "receive", None)]
    assert result.action_dropped == [{"video": "v", "events": []}]


def test_dropped_end_is_reported_and_takes_its_frame_from_the_candidates(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"action_fix_rules": {"mid_end_drop": 1.01}}))
    actions = [{"video": "v", "events": [
        _ev(330, "serve"), _ev(400, "score", 0.3), _ev(450, "receive"),
        _ev(400, "ground", 0.1), _ev(420, "set", 0.1),
    ]}]
    result = _run(tmp_path / "checkpoint_best.pt", actions=actions, frame_scores=_frame_scores({}))
    assert _summary(result.actions) == [(330, "serve", None), (450, "receive", None)]
    assert _summary(result.action_dropped) == [(400, "score", "mid_end_drop")]
    # The below-cut ground at the dropped frame goes: f400 is the dropped score's id.
    assert [e["frame"] for e in result.action_candidates[0]["events"]] == [420]


def test_action_only_uses_given_rallies(checkpoint):
    given = [{"start": 10.0, "end": 20.0}]
    with mock.patch.object(spot_pass.grammar, "apply", wraps=grammar.apply) as apply:
        result = _run(checkpoint, tasks=("action",), rallies=given)
    args, kwargs = apply.call_args
    assert args[1] == [(10.0, 20.0)]
    assert kwargs["pad_s"] == PAD_S
    assert args[2].fps == FPS and args[2].stride == 1
    assert _summary(result.actions)[0] == (320, "serve", "serve_fill")


def test_action_only_without_rallies_raises(checkpoint):
    with pytest.raises(ValueError, match="rallies"):
        _run(checkpoint, tasks=("action",))


def test_partials_are_pre_grammar(checkpoint):
    seen = []
    script = [("rally", RALLY_RECORDS[0]["events"]), ("action", ACTION_RECORDS[0]["events"])]
    result = _run(checkpoint, script=script, on_action_events=seen.append)
    assert [e["frame"] for e in seen[-1]] == [360, 400, 450, 500]
    assert [e["frame"] for e in result.actions[0]["events"]] == [320, 360, 400, 450, 500]


def test_timelines_carry_the_rules(checkpoint, tmp_path):
    result = _run(checkpoint)
    timeline = action_timeline(result)
    assert timeline[0] == {"id": "f320", "label": "serve", "time": pytest.approx(10.67), "frame": 320,
                           "xy": [0.25, 0.25], "visible": True, "rule": "serve_fill",
                           "rule_score": pytest.approx(0.1, abs=1e-3)}
    assert all("rule" not in e for e in timeline[1:])
    assert dropped_timeline(result) == []
    # The annotation path never sees the rule.
    write_actions_jsonl(result, tmp_path / "v_actions.jsonl", video_path=Path("v.mp4"))
    _, events = read_jsonl(tmp_path / "v_actions.jsonl")
    assert "rule" not in events[0]


def test_dropped_timeline_carries_the_rule(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"action_fix_rules": {"mid_end_drop": 1.01}}))
    actions = [{"video": "v", "events": [_ev(330, "serve"), _ev(400, "score", 0.3), _ev(450, "receive")]}]
    result = _run(tmp_path / "checkpoint_best.pt", actions=actions, frame_scores=_frame_scores({}))
    assert [(e["id"], e["rule"], e["score"]) for e in dropped_timeline(result)] == [("f400", "mid_end_drop", 0.3)]
    assert [e["id"] for e in action_timeline(result)] == ["f330", "f450"]


def test_grammar_off_timelines_match_the_annotation(tmp_path):
    result = _run(tmp_path / "checkpoint_best.pt", grammar_on=False)
    write_actions_jsonl(result, tmp_path / "v_actions.jsonl", video_path=Path("v.mp4"))
    _, events = read_jsonl(tmp_path / "v_actions.jsonl")
    assert action_timeline(result) == event_timeline(events, fps=FPS)
    assert dropped_timeline(result) is None
