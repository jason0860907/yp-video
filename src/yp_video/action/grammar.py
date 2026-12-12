"""Volleyball grammar over the action head's per-frame scores — fills missed
events and fixes touch kinds in the action pass's output.

Rules, applied in this order, each only when its key is in ``thresholds``:

- ``serve_fill`` / ``serve_relabel``: a rally's first touch (by frame) must
  be a serve. When it is not, add the best serve frame between the padded
  rally start and that touch; failing that, relabel that touch a serve (a
  jump serve spotted as a spike).
- ``receive_fill`` / ``receive_relabel``: after a serve or a spike the next
  touch is a receive (or a block). When it is a set or a spike, add the best
  receive frame in the gap; failing that, relabel that set/spike a receive.
- ``set_relabel`` (empirical): receive, receive, spike — the middle is a set.
- ``mid_end_drop``: an end event (ground/score/antenna) followed by a touch of
  the same rally is dropped.
- ``end_dedupe``: one end event per rally; the others are dropped.
- ``ground_fill``: a rally with no end event after its last touch gets the
  best ground frame up to 1 s after the rally end.
- ``net_fill_end`` (empirical): the best net frame between the last touch
  and the end event. A net mid-rally (between a serve/spike and the receive)
  is not filled: its threshold was unstable across folds and it saved 2
  errors, while its wrong fills show as a net nobody saw.

``set_relabel`` and ``net_fill_end`` were chosen on measured gains, not on the
rules of the game. A threshold is the class score a fill or relabel needs; for
the drops it is the score below which an end event goes (1.01: always).

Blocks are never added or relabelled. A fill never lands on a frame that
already holds an event. A filled event carries no ``score`` (it did not pass
the head's cut); its class score is ``rule_score``. Every filled or relabelled
event carries ``rule``; dropped events come back in ``Outcome.dropped``.
All time tolerances are in seconds, so a strided score array (60 fps sampled
every other frame) gives the same times as an unstrided one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

from yp_video.contracts.action import ACTOR_LABELS, END_LABELS

#: Each rule, with the classes whose score columns it reads.
RULE_LABELS: dict[str, tuple[str, ...]] = {
    "serve_fill": ("serve",),
    "serve_relabel": ("serve",),
    "receive_fill": ("receive",),
    "receive_relabel": ("receive",),
    "set_relabel": ("set",),
    "mid_end_drop": (),
    "end_dedupe": (),
    "ground_fill": ("ground",),
    "net_fill_end": ("net",),
}
RULES = tuple(RULE_LABELS)
#: How far apart two events must be for a fill between them, in seconds.
TOL_S = 0.2
#: How long after the rally end a missed ground may still lie, in seconds.
GROUND_AFTER_END_S = 1.0
TOUCHES = ACTOR_LABELS


class FrameScores(NamedTuple):
    """The action head's per-frame output; row ``i`` is native frame ``i * stride``."""

    labels: list[str]          # class of scores column 1 + k (column 0: background)
    scores: np.ndarray         # [T, 1 + C]
    xy: np.ndarray             # [T, 2]
    visible: np.ndarray        # [T]
    fps: float                 # native video fps
    stride: int


class Outcome(NamedTuple):
    events: list[dict]         # by frame; filled or relabelled events carry "rule"
    dropped: list[dict]        # end events the drop rules took out, with "rule"


def _score(event: Mapping) -> float:
    return float(event["score"]) if "score" in event else float(event["rule_score"])


def apply(
    events: Sequence[Mapping],
    rallies: Sequence[tuple[float, float]],
    frames: FrameScores,
    thresholds: Mapping[str, float],
    *,
    pad_s: float,
) -> Outcome:
    """``events`` (native frames) with the rules in ``thresholds`` applied over
    ``rallies`` (unpadded ``(start, end)`` seconds; events count within
    ``pad_s`` of them)."""
    unknown = set(thresholds) - set(RULES)
    if unknown:
        raise ValueError(f"unknown action fix rules: {sorted(unknown)}")
    missing = {label for rule in thresholds for label in RULE_LABELS[rule]} - set(frames.labels)
    if missing:
        raise ValueError(f"action scores lack the classes the action fix rules use: {sorted(missing)}")
    tau = dict(thresholds)
    fps, stride = frames.fps, frames.stride
    rows = len(frames.scores)
    tol = round(TOL_S * fps)
    spans = [(start - pad_s, end + pad_s) for start, end in rallies]

    def row(frame: int) -> int:
        return min(max(frame // stride, 0), rows - 1)

    def column(label: str) -> int:
        return 1 + frames.labels.index(label)

    def class_score(frame: int, label: str) -> float:
        return float(frames.scores[row(frame), column(label)])

    def best(label: str, lo: int, hi: int) -> tuple[int, float] | None:
        """The native frame in ``[lo, hi)`` where ``label`` scores highest."""
        lo_row, hi_row = max(-(-lo // stride), 0), min(-(-hi // stride), rows)
        if hi_row <= lo_row:
            return None
        k = column(label)
        i = lo_row + int(np.argmax(frames.scores[lo_row:hi_row, k]))
        return i * stride, float(frames.scores[i, k])

    out = [dict(e) for e in events]
    added: list[dict] = []
    dropped: list[dict] = []

    def fill(label: str, rule: str, lo: int, hi: int) -> bool:
        """Add the best ``label`` frame in ``[lo, hi)``; whether it passed the
        threshold (also when its frame was taken and nothing was added)."""
        found = best(label, lo, hi)
        if found is None or found[1] < tau[rule]:
            return False
        frame, value = found
        if any(e["frame"] == frame for e in out + added):
            return True
        i = row(frame)
        added.append({
            "frame": frame,
            "label": label,
            "xy": [round(float(v), 4) for v in frames.xy[i]],
            "visible": bool(frames.visible[i]),
            "rule": rule,
            "rule_score": round(value, 4),
        })
        return True

    def rally_of(event: Mapping) -> int | None:
        return next((k for k, (a, b) in enumerate(spans) if a * fps <= event["frame"] <= b * fps), None)

    def touch_sequence() -> list[dict]:
        return sorted((e for e in out + added if e["label"] in TOUCHES), key=lambda e: e["frame"])

    # ---- touches ----
    if "serve_fill" in tau or "serve_relabel" in tau:
        # By frame: the pass lists events grouped by label.
        originals = sorted((e for e in out if e["label"] in TOUCHES), key=lambda e: e["frame"])
        for a, b in spans:
            first = next((e for e in originals if a * fps <= e["frame"] <= b * fps), None)
            if first is None or first["label"] == "serve":
                continue
            if "serve_fill" in tau and fill("serve", "serve_fill", int(a * fps), first["frame"] - tol):
                continue
            if "serve_relabel" in tau and class_score(first["frame"], "serve") >= tau["serve_relabel"]:
                first.update(label="serve", rule="serve_relabel")
    if "receive_fill" in tau or "receive_relabel" in tau:
        seq = touch_sequence()
        for a, b in zip(seq, seq[1:]):
            if a["label"] in ("serve", "spike") and b["label"] in ("set", "spike") and rally_of(a) == rally_of(b):
                if "receive_fill" in tau and fill("receive", "receive_fill", a["frame"] + tol, b["frame"] - tol):
                    continue
                if "receive_relabel" in tau and class_score(b["frame"], "receive") >= tau["receive_relabel"]:
                    b.update(label="receive", rule="receive_relabel")
    if "set_relabel" in tau:
        seq = touch_sequence()
        for a, b, c in zip(seq, seq[1:], seq[2:]):
            if (a["label"], b["label"], c["label"]) == ("receive", "receive", "spike") \
                    and rally_of(a) == rally_of(b) == rally_of(c) \
                    and class_score(b["frame"], "set") >= tau["set_relabel"]:
                b.update(label="set", rule="set_relabel")
    out = sorted(out + added, key=lambda e: e["frame"])
    added = []

    # ---- ends, rally by rally ----
    for (start, end), (lo, hi) in zip(rallies, spans):
        def window() -> list[dict]:
            return sorted((e for e in out if lo * fps <= e["frame"] <= hi * fps), key=lambda e: e["frame"])

        ev = window()
        drop: dict[int, str] = {}
        if "mid_end_drop" in tau:
            for i, e in enumerate(ev):
                if e["label"] in END_LABELS and any(x["label"] in TOUCHES for x in ev[i + 1:]) \
                        and _score(e) < tau["mid_end_drop"]:
                    drop[id(e)] = "mid_end_drop"
        if "end_dedupe" in tau:
            ends = [e for e in ev if e["label"] in END_LABELS and id(e) not in drop]
            for e in sorted(ends, key=lambda e: -_score(e))[1:]:
                if _score(e) < tau["end_dedupe"]:
                    drop[id(e)] = "end_dedupe"
        dropped += [{**e, "rule": drop[id(e)]} for e in out if id(e) in drop]
        out = [e for e in out if id(e) not in drop]

        if "ground_fill" in tau:
            ev = window()
            touches = [e for e in ev if e["label"] in TOUCHES]
            last = touches[-1]["frame"] if touches else int(start * fps)
            if not any(e["label"] in END_LABELS and e["frame"] > last for e in ev):
                fill("ground", "ground_fill", last + tol, int((end + GROUND_AFTER_END_S) * fps))
            out += added
            added = []

        ev = window()
        if "net_fill_end" in tau:
            for a, b in zip(ev, ev[1:]):
                if a["label"] in TOUCHES and b["label"] in END_LABELS:
                    fill("net", "net_fill_end", a["frame"] + tol, b["frame"] - tol)
        out += added
        added = []

    return Outcome(sorted(out, key=lambda e: e["frame"]), dropped)
