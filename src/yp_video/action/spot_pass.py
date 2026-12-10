"""One SPOT pass over a video: rally spans and/or action events from one
decode, with progressive delivery of both.

Router-free; shared by the web Inference page (``web.fusion_inference``) and
the selfhost GPU worker, so the merge → pad → cut chain that turns yp-spot's
per-frame output into rallies and in-rally actions exists exactly once.

The rally head needs every frame, so a pass that includes it decodes the
whole video and the action events are cut to the padded rally spans
afterwards. A pass that runs the action head alone (re-scoring actions
against rallies already known) hands those spans to yp-spot up front, so
dead time is never decoded.

With ``grammar`` on, the volleyball rules (``yp_video.action.grammar``) then
correct the actions over the pass's rallies, using the action head's
per-frame scores and the checkpoint package's ``action_fix_rules``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from yp_video.action import grammar, prelabel
from yp_video.action.predict import SpotInferenceError, run_spot_inference
from yp_video.action.rally import events_to_rally_segments
from yp_video.action.segments import (
    event_timeline,
    filter_events_to_spans,
    pad_and_merge_spans,
)
from yp_video.core.ffmpeg import FFmpegError, probe_video_metadata
from yp_video.core.jsonl import write_jsonl

SPOT_TASKS = ("rally", "action")

#: The action operating threshold. yp-spot emits every event down to its
#: lower candidate floor; events at or above this are the pass's actions —
#: what rules, player identification and pre-annotation run on — and the rest
#: are ``action_candidates``, kept only so a developer can lower the cut per
#: video when reviewing a result.
ACTION_MIN_SCORE = 0.15


@dataclass(frozen=True)
class RallyOptions:
    """How per-frame rally scores merge into spans (``events_to_rally_segments``).

    The defaults are the production model's: the worker runs them as-is and
    the Inference page starts from them.
    """

    #: Per-frame score floor before merging; argmax already implies ~0.5 for
    #: the binary rally/background model, so this mainly trims low-confidence
    #: edges.
    min_score: float = 0.5
    #: Frames closer than this join one rally; also bridges the sampling stride.
    max_gap_s: float = 2.0
    min_duration_s: float = 4.0


@dataclass(frozen=True)
class SpotOptions:
    #: ffmpeg decode threads; 0 lets ffmpeg pick. The host's call, so no default.
    num_workers: int
    #: The production model's inference batch.
    batch_size: int = 1
    use_amp: bool = True


@dataclass(frozen=True)
class SpotPassResult:
    fps: float
    num_frames: int
    duration_s: float
    checkpoint: Path
    #: Merged ``{start, end, label, score[, winner, winner_score]}`` in
    #: seconds, timeline order; None when the pass had no rally head.
    rallies: list[dict] | None
    #: yp-spot action records (native frame numbers), events already cut to
    #: the padded rally spans and scoring at least ``ACTION_MIN_SCORE``; None
    #: when the pass had no action head. With grammar on, these are the
    #: grammar's output: filled events carry ``rule`` and ``rule_score`` and
    #: no ``score``, relabelled ones keep ``score`` and gain ``rule``.
    actions: list[dict] | None
    #: The same records' events below ``ACTION_MIN_SCORE`` (down to yp-spot's
    #: candidate floor), less any at a frame the grammar filled; None exactly
    #: when ``actions`` is.
    action_candidates: list[dict] | None
    #: The actions the grammar dropped, each with its ``rule``, less any at
    #: a frame that still holds an action; None when the grammar did not run.
    action_dropped: list[dict] | None


def run_spot_pass(
    source: str | Path,
    *,
    checkpoint: Path,
    tasks: Sequence[str],
    rally: RallyOptions,
    spot: SpotOptions,
    rally_pad_s: float,
    grammar: bool,
    rallies: Sequence[dict] | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_rallies: Callable[[list[dict]], None] | None = None,
    on_action_events: Callable[[list[dict]], None] | None = None,
) -> SpotPassResult:
    """Run the heads in ``tasks`` (a non-empty subset of ``rally``/``action``)
    over ``source`` in one yp-spot subprocess.

    ``rallies`` (``{start, end}`` dicts in seconds) is the span source for an
    action-only pass; it cannot be combined with the rally head, which
    produces its own. Without it an action-only pass scans the whole video.

    ``grammar`` applies the volleyball rules to the final actions (not to the
    progressive events) over the pass's rallies — the rally head's, or
    ``rallies`` for an action-only pass, which then must be given — padded
    by ``rally_pad_s``. Its thresholds are the package ``config.json``'s
    required ``action_fix_rules``.

    Progressive delivery, both driven by yp-spot's per-head partial stream:
      * ``on_rallies(segments)`` — the settled merged rallies so far, the
        last one held back (inference has not passed its end, so its bounds
        would still move and it could merge with the next); their
        chronological indexing therefore never renumbers.
      * ``on_action_events(events)`` — the cumulative action events so far
        at or above ``ACTION_MIN_SCORE``, cut to the rally spans known at
        that moment and normalized exactly
        like the final annotation (label whitelist, ``score``, frame
        clamp) plus ``time`` in seconds.

    Raises ``SpotInferenceError`` when the video cannot be probed or yp-spot
    fails, ``ValueError`` on an invalid task set, and with ``grammar`` on a
    package without ``action_fix_rules`` or per-frame action scores.
    """
    tasks = tuple(tasks)
    if not tasks or any(task not in SPOT_TASKS for task in tasks):
        raise ValueError(f"tasks must be a non-empty subset of {SPOT_TASKS}, got {tasks}")
    if rallies is not None and "rally" in tasks:
        raise ValueError("rallies can only seed an action-only pass; the rally head produces its own")
    apply_grammar = grammar and "action" in tasks
    if apply_grammar and rallies is None and "rally" not in tasks:
        raise ValueError("the grammar needs rallies: an action-only pass must be given them")
    thresholds = _action_fix_rules(checkpoint) if apply_grammar else None

    try:
        meta = probe_video_metadata(source)
    except FFmpegError as exc:
        raise SpotInferenceError(str(exc)) from exc
    fps = float(meta["fps"])
    num_frames = int(meta["num_frames"])
    duration_s = float(meta["duration"])

    def merge(events: list[dict]) -> list[dict]:
        return events_to_rally_segments(
            events,
            native_fps=fps,
            min_score=rally.min_score,
            max_gap_s=rally.max_gap_s,
            min_duration_s=rally.min_duration_s,
        )

    def spans_of(segments: Sequence[dict] | None) -> list[tuple[float, float]] | None:
        if segments is None:
            return None
        return pad_and_merge_spans(segments, pad_s=rally_pad_s, duration_s=duration_s)

    fixed_spans = spans_of(rallies) if "rally" not in tasks else None
    rally_events: list[dict] = []

    def _on_events(task: str, events: list[dict]) -> None:
        if task == "rally":
            rally_events[:] = events
            if on_action_events is None and on_rallies is None:
                return
            segments = merge(events)
            if on_rallies is not None and len(segments) > 1:
                on_rallies(segments[:-1])
        elif task == "action" and on_action_events is not None:
            # In a joint pass the spans include the still-open rally, so its
            # touches are shown rather than cut until it closes.
            spans = fixed_spans if "rally" not in tasks else spans_of(merge(rally_events))
            if spans is not None:
                events = filter_events_to_spans([{"events": events}], spans, fps=fps)[0]["events"]
            normalized = []
            for event in events:
                if float(event["score"]) < ACTION_MIN_SCORE:
                    continue
                item = prelabel.normalize_event(event, num_frames=num_frames)
                if item is not None:
                    item["time"] = item["frame"] / fps if fps > 0 else 0.0
                    normalized.append(item)
            on_action_events(normalized)

    predictions, frame_scores = run_spot_inference(
        source,
        checkpoint=checkpoint,
        tasks=tasks,
        batch_size=spot.batch_size,
        num_workers=spot.num_workers,
        use_amp=spot.use_amp,
        segments=fixed_spans,
        on_progress=on_progress,
        on_events=_on_events if (on_rallies or on_action_events) else None,
    )

    merged = None
    if "rally" in tasks:
        records = predictions["rally"]
        merged = merge((records[0].get("events") or []) if records else [])
    actions = candidates = dropped = None
    if "action" in tasks:
        records = predictions["action"]
        # An action-only pass was already decoded inside its spans; a joint
        # pass scanned everything and is cut here.
        if "rally" in tasks:
            records = filter_events_to_spans(records, spans_of(merged), fps=fps)
        actions = _events_where(records, lambda score: score >= ACTION_MIN_SCORE)
        candidates = _events_where(records, lambda score: score < ACTION_MIN_SCORE)
        if apply_grammar:
            if "action" not in frame_scores:
                raise ValueError(
                    f"{checkpoint} wrote no per-frame action scores; the grammar "
                    "needs a package with location and visibility heads"
                )
            actions, candidates, dropped = _apply_grammar(
                actions, candidates,
                rallies=merged if rallies is None else rallies,
                frames=_frames(frame_scores["action"], fps=fps),
                thresholds=thresholds,
                pad_s=rally_pad_s,
            )
    return SpotPassResult(
        fps=fps,
        num_frames=num_frames,
        duration_s=duration_s,
        checkpoint=checkpoint,
        rallies=merged,
        actions=actions,
        action_candidates=candidates,
        action_dropped=dropped,
    )


def _action_fix_rules(checkpoint: Path) -> dict:
    """The package ``config.json``'s ``action_fix_rules`` (rule -> threshold;
    ``{}`` applies none). Required whenever the grammar runs."""
    config_path = checkpoint.parent / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config.get("action_fix_rules"), dict):
        raise ValueError(f"{config_path} has no action_fix_rules (use {{}} to apply none)")
    return config["action_fix_rules"]


def _frames(arrays: Mapping, *, fps: float) -> grammar.FrameScores:
    return grammar.FrameScores(
        labels=[str(label) for label in arrays["labels"]],
        scores=arrays["scores"],
        xy=arrays["xy"],
        visible=arrays["visible"],
        fps=fps,
        stride=int(arrays["stride"]),
    )


def _apply_grammar(
    actions: list[dict],
    candidates: list[dict],
    *,
    rallies: Sequence[dict],
    frames: grammar.FrameScores,
    thresholds: Mapping[str, float],
    pad_s: float,
) -> tuple[list[dict], list[dict], list[dict]]:
    """``(actions, candidates, dropped)`` records after the grammar. One frame
    — one ``f<frame>`` event id — lands in one list only: a fill takes the
    place of a candidate at its frame, and an action dropped where a fill
    then landed is not reported."""
    spans = sorted((float(r["start"]), float(r["end"])) for r in rallies)
    out_actions, out_candidates, out_dropped = [], [], []
    for action, candidate in zip(actions, candidates, strict=True):
        outcome = grammar.apply(action.get("events", []), spans, frames, thresholds, pad_s=pad_s)
        kept = {e["frame"] for e in outcome.events}
        dropped = [e for e in outcome.dropped if e["frame"] not in kept]
        taken = kept | {e["frame"] for e in dropped}
        out_actions.append({**action, "events": outcome.events})
        out_candidates.append({**candidate, "events": [e for e in candidate.get("events", []) if e["frame"] not in taken]})
        out_dropped.append({**action, "events": dropped})
    return out_actions, out_candidates, out_dropped


def _events_where(records: list[dict], keep: Callable[[float], bool]) -> list[dict]:
    """``records`` with only the events whose score passes ``keep``."""
    return [
        {**record, "events": [ev for ev in record.get("events", []) if keep(float(ev["score"]))]}
        for record in records
    ]


def write_actions_jsonl(result: SpotPassResult, output_path: Path, *, video_path: Path) -> None:
    """Write the pass's actions as a ``*_actions.jsonl`` (``_meta`` line with
    ``fps``/``num_frames`` + one event per line)."""
    if result.actions is None:
        raise ValueError("this pass ran no action head")
    data = prelabel.predictions_to_annotation(
        result.actions,
        video_path=video_path,
        metadata={"fps": result.fps, "num_frames": result.num_frames},
        checkpoint_path=result.checkpoint,
    )
    meta = {k: v for k, v in data.items() if k != "events"}
    write_jsonl(output_path, meta, data.get("events", []))


def action_timeline(result: SpotPassResult) -> list[dict]:
    """The pass's actions as the public ``event_timeline``, normalized exactly
    like the actions file, plus the grammar's ``rule`` / ``rule_score`` —
    which the actions file (an annotation) must never hold."""
    if result.actions is None:
        raise ValueError("this pass ran no action head")
    return _timeline(result.actions, result)


def candidate_timeline(result: SpotPassResult) -> list[dict]:
    """The pass's ``action_candidates`` as a public ``event_timeline``."""
    if result.action_candidates is None:
        raise ValueError("this pass ran no action head")
    return _timeline(result.action_candidates, result)


def dropped_timeline(result: SpotPassResult) -> list[dict] | None:
    """The actions the grammar dropped as a public ``event_timeline``, each
    with its ``rule``; None when the grammar did not run."""
    if result.action_dropped is None:
        return None
    return _timeline(result.action_dropped, result)


def _timeline(records: list[dict], result: SpotPassResult) -> list[dict]:
    """``records``' events (yp-spot shape, first record) normalized like
    ``prelabel.predictions_to_annotation`` and projected by ``event_timeline``,
    keeping ``rule`` / ``rule_score``."""
    raw = (records[0].get("events") or []) if records else []
    events = []
    for event in raw:
        item = prelabel.normalize_event(event, num_frames=result.num_frames)
        if item is not None:
            events.append(item | {k: event[k] for k in ("rule", "rule_score") if k in event})
    events.sort(key=lambda e: (e["frame"], e["label"]))
    return event_timeline(events, fps=result.fps)
