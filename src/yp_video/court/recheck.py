"""The trajectory's second check on the actions: once one camera segment's
events are placed on the court (court/positions.py), the ball's 3D path can
tell an action that cannot be right — and the actions are revised.

- C1, end events: of a rally's end events — the one kept and those the
  volleyball rules dropped (action/grammar.py) — keep the one nearest where
  the ball's own flight from the last touch came down; drop a ground the
  rules filled in more than GROUND_OFF_LANDING_S off that landing, and a net
  contact they filled in while the ball flew over the net's top.
- C2, sides: a set whose previous touch was on the other side of the net
  is a receive. Each touch's side is told by two independent signals, its
  ball's 3D point and its player's feet: a signal within SIDE_MARGIN_M of
  the net tells no side, the ball must tell one, and the feet, where they
  tell one, must agree — a ball point alone can sit across the net when the
  arc into it was fitted wrong, and feet at the net are as often the
  player reaching across it (item 8: feet near the net as a veto undid
  right relabels; with them abstaining, errors 955 → 947 on 12 matches).
- C3, speed: two consecutive events the ball cannot have flown between
  (UNREACHABLE_SPEED_MPS, after PLACEMENT_ERROR_M off at each end) lose one
  — the non-spike of a spike pair, else the lower score; neither when an
  event has no score (an analysis from before results carried scores).
  Any class, blocks too: this is physics, not a rule of the game.

Measured on 12 calibrated matches (rule-extensions 2026-12-10, item 7):
19% fewer action errors than the online head together with the rules. Events
the user touched (`protected`) are never revised. Pure — no file is read.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

import numpy as np

from yp_video.contracts.action import ACTOR_LABELS, END_LABELS
from yp_video.court import camera, geometry, positions
from yp_video.court.annotations import Calibration

#: A ground the rules filled in further than this from the ball's own landing
#: is not where the ball came down.
GROUND_OFF_LANDING_S = 1.0
#: How far off the net both touches must be for their sides to count, metres.
SIDE_MARGIN_M = 0.75
#: How far a placed ball point may sit from the real one, metres.
PLACEMENT_ERROR_M = 0.5
#: The mean speed between two placed touches no ball reaches, m/s — not
#: trajectory.MAX_SPEED_MS (35), the bound on one fitted flight.
UNREACHABLE_SPEED_MPS = 30.0
#: Events this close in time are one moment, seconds (the rules' tolerance).
SAME_MOMENT_S = 0.2
#: Choosing the end event nearest the landing: metres off it weigh as much as
#: a second off it ...
LANDING_M_PER_S = 5.0
#: ... and an end event whose ball was not seen counts this many seconds.
UNSEEN_COST_S = 0.5
#: A filled net contact is judged on the flight from the touch before it, fitted
#: this far past the contact.
NET_FLIGHT_PAST_S = 0.3

#: The rules' fills each check may take back.
_GROUND_FILL = "ground_fill"
_NET_FILLS = ("net_fill_end", "net_fill_mid")


def _score(event: Mapping) -> float | None:
    """The head's score, a filled event's rule score; None on an analysis
    from before results carried scores."""
    value = event.get("score", event.get("rule_score"))
    return None if value is None else float(value)


def recheck(
    placed_events: Sequence[Mapping], track: Mapping | None, calibration: Calibration, *,
    dropped: Sequence[Mapping], protected: Collection[str],
) -> list[dict]:
    """The events of one camera segment, revised.

    `placed_events`: that segment's PositionedEvents in time order, each with
    the analysis' ``score`` or ``rule_score`` (neither on an analysis from
    before results carried scores) and its ``rule`` when a rule made it.
    `track`: the video's ball track, None when the ball was not detected —
    then nothing is checked. `dropped`: the analysis' ``action_dropped`` (empty
    for an analysis before the rules: C1 then has nothing to swap to).
    `protected`: ids of events the user touched.

    Returns copies, time order: an event dropped is gone, one relabelled (C2)
    or brought back from `dropped` (C1, with the placed fields it has: no 3D
    point) carries ``revised_by``, the check's name.
    """
    events = [dict(e) for e in placed_events]
    if track is None:
        return events
    try:
        cam = camera.solve(calibration)
    except camera.CameraError:
        return events
    aspect = calibration.frame_size[0] / calibration.frame_size[1]
    net_x, net_top = geometry.COURT_LENGTH / 2, calibration.net_height_m
    to_court = np.array(geometry.fit(calibration.points).image_to_court)
    rng = np.random.default_rng(0)
    gone: set[int] = set()
    added: list[dict] = []

    # C1: end events against where the ball's own flight came down.
    for rally in dict.fromkeys(e["rally_id"] for e in events if e["rally_id"] is not None):
        idx = [i for i, e in enumerate(events) if e["rally_id"] == rally]
        touches = [i for i in idx if events[i]["label"] in ACTOR_LABELS]
        if not touches:
            continue
        last = events[touches[-1]]
        flight = positions.own_flight(cam, aspect, track, last, positions.MAX_FLIGHT_S, rng)
        if flight is None:
            continue
        down = flight.landing()
        land_t, land_xy = last["time"] + down, flight.at(np.array([down]))[0][:2]

        def cost(time: float, ball: Sequence[float] | None) -> float:
            off = abs(time - land_t)
            if ball is None:
                return off + UNSEEN_COST_S
            xy = geometry.project(to_court, np.array([ball]))[0]
            return off + float(np.hypot(*(xy - land_xy))) / LANDING_M_PER_S

        ends = [i for i in idx if events[i]["label"] in END_LABELS]
        kept = [i for i in ends if "rule" not in events[i] and events[i]["time"] > last["time"] - SAME_MOMENT_S]
        revivable = [
            d for d in dropped
            if d["label"] in END_LABELS and d["id"] not in protected
            and _rally_at(events, d["time"]) == rally
            and d["time"] > last["time"] - SAME_MOMENT_S
        ]
        if kept and revivable and not any(events[i]["id"] in protected for i in kept):
            choices = [(cost(events[i]["time"], events[i]["ball_image"]), i, None) for i in kept]
            choices += [
                (cost(d["time"], d["xy"] if d["visible"] else None), -1, d)
                for d in revivable
            ]
            _, pick, revived = min(choices, key=lambda c: c[0])
            gone.update(i for i in kept if i != pick)
            if revived is not None:
                added.append(_revive(revived, rally))
        for i in ends:
            e = events[i]
            if e.get("rule") == _GROUND_FILL and e["id"] not in protected and abs(e["time"] - land_t) > GROUND_OFF_LANDING_S:
                gone.add(i)

    for i, e in enumerate(events):
        if e.get("rule") not in _NET_FILLS or e["id"] in protected:
            continue
        before = [
            j for j in range(i)
            if events[j]["label"] in ACTOR_LABELS and events[j]["rally_id"] == e["rally_id"]
        ]
        if not before:
            continue
        touch = events[before[-1]]
        dt = e["time"] - touch["time"]
        flight = positions.own_flight(
            cam, aspect, track, touch, max(dt + NET_FLIGHT_PAST_S, positions.OWN_FLIGHT_WINDOWS_S[0]), rng,
        )
        if flight is not None and flight.at(np.array([dt]))[0][2] > net_top + positions.NET_TOP_SLACK_M:
            gone.add(i)

    # C2: a set the ball reached from across the net.
    touches = [i for i, e in enumerate(events) if e["label"] in ACTOR_LABELS]
    relabel = []
    for ia, ib in zip(touches, touches[1:]):
        a, b = events[ia], events[ib]
        if b["label"] != "set" or b["id"] in protected or a["rally_id"] is None or a["rally_id"] != b["rally_id"]:
            continue
        side_a, side_b = _side(a, net_x), _side(b, net_x)
        if side_a is not None and side_b is not None and side_a != side_b:
            relabel.append(ib)

    # C3: two events no ball flies between.
    for ia, ib in zip(range(len(events)), range(1, len(events))):
        a, b = events[ia], events[ib]
        if a["rally_id"] is None or a["rally_id"] != b["rally_id"] or END_LABELS & {a["label"], b["label"]}:
            continue
        dt = b["time"] - a["time"]
        if not 0 < dt <= positions.MAX_FLIGHT_S or a["ball_3d"] is None or b["ball_3d"] is None:
            continue
        gap = float(np.linalg.norm(np.subtract(b["ball_3d"], a["ball_3d"])))
        if (gap - 2 * PLACEMENT_ERROR_M) / dt <= UNREACHABLE_SPEED_MPS or ia in gone or ib in gone:
            continue
        if (a["label"] == "spike") != (b["label"] == "spike"):
            drop = ib if a["label"] == "spike" else ia
        elif _score(a) is None or _score(b) is None:
            continue  # nothing tells which of the pair is the false one
        else:
            drop = ia if _score(a) < _score(b) else ib
        if events[drop]["id"] not in protected:
            gone.add(drop)

    for i in relabel:
        events[i] |= {"label": "receive", "revised_by": "C2"}
    out = [e for i, e in enumerate(events) if i not in gone] + added
    return sorted(out, key=lambda e: e["time"])


def _side(event: Mapping, net_x: float) -> bool | None:
    """Whether the event was past the net (court x over `net_x`): the side
    its ball's 3D point tells, unless its player's feet (`court_xy`) tell the
    other. A point within SIDE_MARGIN_M of the net tells no side; None when
    the ball tells none or the two disagree."""
    ball = _told(event["ball_3d"], net_x)
    feet = _told(event["court_xy"], net_x)
    return None if ball is None or (feet is not None and feet != ball) else ball


def _told(point: Sequence[float] | None, net_x: float) -> bool | None:
    """The side of the net a court point is on; None without a point or
    within SIDE_MARGIN_M of the net."""
    if point is None or abs(point[0] - net_x) < SIDE_MARGIN_M:
        return None
    return point[0] > net_x


def _rally_at(events: Sequence[Mapping], time: float) -> int | None:
    """The rally of the last placed event at or before `time`."""
    before = [e for e in events if e["time"] <= time]
    return before[-1]["rally_id"] if before else None


def _revive(event: Mapping, rally: int) -> dict:
    """A dropped end event brought back, in the placed events' shape."""
    out = {
        "id": event["id"], "frame": event["frame"], "time": event["time"], "rally_id": rally,
        "label": event["label"], "ball_image": list(event["xy"]) if event["visible"] else None, "ball_3d": None,
        "revised_by": "C1",
    }
    for key in ("score", "rule_score"):
        if key in event:
            out[key] = event[key]
    return out
