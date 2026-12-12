"""Who won each point and why the loser lost it, from a calibrated match.

The App's 失分原因 (LossReason.swift) for every rally of a match whose court
was placed: the analysis result's touches, the court blob's 3D flights, and
the user's corrections in, one ``{rally_index, winner, loss_reason}`` per
rally out. Run on the server whenever any of them changes, so the App and the
share page show the same call.

Every input can be wrong: the winner is the detector's prediction (unless
the user corrected it), the serving side and every touch are detected, paths
are tracked or estimated. So nothing is taken as given; each fact is weighed
against the others. What is never wrong is the rules of volleyball:

  - a rally opens with a serve, and the side that won the previous rally
    serves it (within a set);
  - a ball that crosses the net is next played by the other side;
  - a side has at most three touches (a block is none), and the point ends
    with the ball dead on the loser's side.

The evidence, from most to least trusted:

  1. Who won the rally: a user's correction; else the next rally's tracked
     serve (the winner serves next); else the detector's prediction.
  2. Tracked ball paths (seen): crossed, landed in, went out.
  3. Estimated paths; the ball's height at the net; a detected ball-net
     contact; the attack's result inferred from the touches after it.
  4. Labels: which side touched, which kind of touch.

A single piece of lower evidence never overrides a higher one.

Three steps. ``settle`` fixes each rally's winner and server across the
match. ``reconstruct`` makes one rally physically possible. ``decide`` reads
the cause off how it ended, and the touch that decided it: the loser's touch
that failed (the point lost by it), else the winner's ball the loser never
played (the point won by it). ``touch_stats`` then files every touch on the
stat sheet. ``_rallies`` first turns the three blobs into the
rallies these read, porting the App's own flight rules (CourtResult.swift,
TouchRecord.swift) and its side and set rules (TeamSides.swift,
MatchSets.swift).

Measured on 27 user matches and 3 held-out ones (2026-12): the winner right
on 431 of 442 points (the detector alone 402), the loser and cause both right
on 81 of 90 user-marked points.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from yp_video.action.sets import assign
from yp_video.contracts import InvalidInputError
from yp_video.contracts.action import END_LABELS

# ---- the court (metres; x along the court, the net at 9) ----

NET_X = 9.0
COURT = 9.0  # a half court is 9 m by 9 m
ROW = 3.0
G = 9.81
ZONES = [[4, 3, 2], [7, 8, 9], [5, 6, 1]]
#: Floor landmarks' court x: which end of the court each one marks.
FLOOR_X = {"left_near": 0, "left_far": 0, "left_attack_near": 6, "left_attack_far": 6,
           "right_attack_near": 12, "right_attack_far": 12, "right_near": 18, "right_far": 18}

OTHER = {"near": "far", "far": "near", "left": "right", "right": "left"}

# Where sets that were hit ended: 99% of 909 tracked sets followed by their
# side's attack, over 15 matches, ended within these (metres).
SET_REACH_SIDE = 0.6   # beyond a sideline
SET_REACH_DEPTH = 5.3  # from the net
# A serve, attack or block is struck to end the point on the other side: as
# the winner's last touch it ended the point unless it is seen failing.
STRIKES = ("serve", "spike", "block")
TRACKED, ESTIMATED = 2, 3
# A tracked path ends where the next touch was, and a contact at the net is
# placed no better than this: an end within it of the net line says nothing
# of which side played the ball next. Sets and dumps are made right there.
NET_BAND = 0.5
# Lower than 99% of detected attacks' contact heights (1,855 across 26
# matches; their median is 2.5 m). Off its own set a side's touch is taken as
# a free ball lifted over (送嗆) only from below this; a pass or set label
# alone is not enough: attacks are often labeled so.
ATTACK_FLOOR = 1.66


def judge(
    analysis: Mapping,
    court: Mapping,
    corrections: Mapping | None,
    rallies: Sequence[Mapping],
    *,
    action_fix: Mapping | None = None,
) -> list[dict]:
    """Every rally's final winner and the loser's reason, in ``rallies``'
    play order: ``{rally_index, winner, loss_reason}``.

    ``rallies`` are the match's live rallies (``{index, start, end,
    winner}``), the user's edits applied; ``corrections`` the App's blob, or
    None. A winner the user set is kept. ``loss_reason`` is a LossReason raw
    value, None when nothing can be told; ``deciding`` the touch that
    decided the point (``{event_id, effect}``, effect "won" or "lost"), None
    when the rule cannot tell or the touch was inferred, not detected (an
    attack that went undetected off its tracked set, or a blocked attack
    that went undetected when the cover off the block failed, is no touch to
    name);
    ``stats`` each detected touch's line on the stat sheet
    (``[{event_id, stat}]``, see ``touch_stats``). Where the user marked a
    loss reason other than the rule's, the user's reason stands and the
    touch and sheet read off the rule's are not the point's: ``deciding`` is
    None and ``stats`` empty (``loss_reason`` stays the rule's own call).

    ``action_fix`` is the court job's ActionFix (positions.py), or None:
    given, the touches, their flights and the rallies' servers all come
    from it, never mixed with the analysis result and the court blob's."""
    try:
        placed = action_fix if action_fix is not None else {
            "rally_outcomes": analysis.get("rally_outcomes") or [],
            "events": court["events"],
            "arcs": court["arcs"],
        }
        settled = settle(_rallies(placed, court["segments"], corrections or {}, rallies))
    except (KeyError, TypeError, IndexError) as exc:
        raise InvalidInputError(f"Unreadable loss rule input: {exc!r}") from exc
    return [
        {"rally_index": r["index"], "winner": r["winner"], **_point(r)}
        for r in settled
    ]


def _point(r) -> dict:
    if not r["sided"]:
        return {"loss_reason": None, "deciding": None, "stats": []}
    verdict = decide(r)
    if r["marked"] and r["marked"] != verdict.reason:
        return {"loss_reason": verdict.reason, "deciding": None, "stats": []}
    return {"loss_reason": verdict.reason, "deciding": verdict.deciding, "stats": touch_stats(r, verdict)}


# ---- inputs: the blobs as the rule reads them ----

def _rallies(placed: Mapping, segments: Sequence[Mapping], corrections: Mapping, live: Sequence[Mapping]) -> list[dict]:
    """The rallies the rule reads, each with its touches and their flights.

    ``placed`` holds the placed touches (``events``), their ``arcs`` and the
    ``rally_outcomes``; ``segments`` the court blob's camera positions.
    Touches come from the placed events, minus the ones the user
    removed, inside the rally's own (possibly edited) bounds; a touch's side
    is the court half its flight started in, else where it was placed. A
    rally whose Score clip the user hid is read like any other: hiding the
    clip does not take the point away (the App still counts it). ``marked``
    is the loss reason the user put on the rally's Score clip, or None.
    ``sided`` is False for a rally the camera stood where the court's near
    end cannot be told (its lines placed on one end only): no touch of it
    has a side, so it is not judged and its winner not changed."""
    segments = sorted(segments, key=lambda s: float(s["start"]))
    removed_keys = {a["key"] for a in corrections.get("actions", []) if a["removed"]}
    reasons = {s["key"]: s["loss_reason"] for s in corrections.get("scores", []) if s.get("loss_reason")}
    events = sorted(
        (e for e in placed["events"] if f"{e['time']:.3f}" not in removed_keys),
        key=lambda e: e["time"],
    )
    fl = _flights(placed["arcs"], events, segments)
    overrides = corrections.get("rally_winner_overrides", {})
    outcomes = {o["rally_index"]: o for o in placed["rally_outcomes"]}
    lib = sorted(live, key=lambda r: (float(r["start"]), int(r["index"])))
    marks = corrections.get("sets") or {}
    set_of = assign([(r["index"], float(r["start"])) for r in lib], marks.get("starts", []), marks.get("ends", []))
    axis = _axis(lib)

    def side_at(x: float | None, time: float) -> str | None:
        if x is None:
            return None
        left = x < NET_X
        if axis == "left":
            return "left" if left else "right"
        left_is_near = _left_half_is_near(_segment(segments, time)["calibration"]["points"])
        return None if left_is_near is None else "near" if left == left_is_near else "far"

    out = []
    for r in lib:
        start, end = float(r["start"]), float(r["end"])
        evs = [e for e in events if start <= e["time"] <= end]
        whistle = next((e for e in reversed(evs) if e["label"] in END_LABELS), None)
        # A Score clip is keyed by its whistle's time, else by the rally's id.
        key = f"{whistle['time']:.3f}" if whistle else f"rally-{str(r.get('id', '')).upper()}"
        touches = [_touch(e, fl.get(e["id"]), side_at) for e in evs if e["label"] not in END_LABELS]
        server = outcomes.get(r["index"], {}).get("serving_side")
        if server is None:
            server = next((t["team"] for t in touches if t["kind"] == "serve"), None)
        winner = overrides.get(str(r["index"]), r.get("winner"))
        out.append(dict(
            index=r["index"], start=start, end=end, set=set_of.get(r["index"]),
            server=server, winner=winner, loser=OTHER.get(winner) if winner else None,
            by_user=str(r["index"]) in overrides, marked=reasons.get(key),
            sided=axis == "left" or _left_half_is_near(_segment(segments, start)["calibration"]["points"]) is not None,
            net_height=_segment(segments, start)["calibration"]["net_height_m"],
            touches=touches,
        ))
    return out


def _axis(rallies: Sequence[Mapping]) -> str:
    """The camera-frame sides the match's winners are named on: left/right
    for a broadcast camera, else near/far (Match.sideAxis)."""
    named = next((r["winner"] for r in rallies if r.get("winner")), "near")
    return "left" if named in ("left", "right") else "near"


def _segment(segments: Sequence[Mapping], time: float) -> Mapping:
    """The camera position the court stood under at ``time``."""
    held = [s for s in segments if float(s["start"]) <= time]
    return held[-1] if held else segments[0]


def _left_half_is_near(points: Mapping) -> bool | None:
    """Whether the court's left end (x < 9) is the half nearer the camera:
    its painted lines sit lower in the frame. None without both ends."""
    left = [points[k][1] for k, x in FLOOR_X.items() if k in points and x < NET_X]
    right = [points[k][1] for k, x in FLOOR_X.items() if k in points and x > NET_X]
    if not left or not right:
        return None
    return sum(left) / len(left) > sum(right) / len(right)


def _touch(e: Mapping, f: Mapping | None, side_at) -> dict:
    x = f["start_x"] if f else (e["court_xy"][0] if e.get("court_xy") else None)
    t = dict(id=e["id"], t=round(e["time"], 2), kind=e["label"], team=side_at(x, e["time"]))
    if e["id"].startswith("f") and e["id"][1:].isdigit():
        t["frame"] = int(e["id"][1:])
    if f:
        t["speed"] = round(f["speed"])
        t["contact_h"] = round(f["contact"], 2)
        if f["net_clearance"] is not None:
            t["net_clear"] = round(f["net_clearance"], 2)
        t["at"] = [round(v, 1) for v in f["frm"]]
        t["to"] = [round(v, 1) for v in f["to"]]
        t["seen"] = f["seen"]
        if f["landing_zone"]:
            t["landing_zone"] = f["landing_zone"]
        if f["off_court"]:
            t["off_court"] = True
        if f["blocked"]:
            t["blocked"] = True
        if f.get("attack"):
            t["attack"] = f["attack"]
    return t


# ---- flights: the court blob's arcs, from the toucher's side ----

def _zone(lateral: float, depth: float) -> int | None:
    if not (0 <= lateral <= COURT and 0 <= depth <= NET_X):
        return None
    return ZONES[min(int(depth / ROW), 2)][min(int(lateral / ROW), 2)]


class _Arc:
    """One fitted flight: where it started and ended seen from the side it
    was struck from (x along the net, y from the net: negative on the
    toucher's own side), and its launch velocity."""

    def __init__(self, a: Mapping):
        self.kind, self.frm, self.to = a["label"], a["from"], a.get("to")
        self.start, self.end, self.points = a["start"], a["end"], a["points"]
        self.seen = a["source"] == "ball"
        p0, p1 = self.points[0], self.points[-1]
        d = self.end - self.start
        self.ok = d > 0
        if self.ok:
            self.v = [(p1[i] - p0[i]) / d for i in range(3)]
            self.v[2] += G * d / 2
        self.left = p0[0] < NET_X
        self.frm_pt, self.to_pt, self.start_x = self._seen_from(p0), self._seen_from(p1), p0[0]
        self.turned: _Arc | None = None

    def _seen_from(self, p):
        return ((COURT - p[1]) if self.left else p[1], (p[0] - NET_X) if self.left else (NET_X - p[0]))

    def continue_with(self, turn: Mapping) -> None:
        """The flight after it turned (a `turn` arc, positions.py C4): the
        same flight, ending where the turn's arc does."""
        after = _Arc(turn)
        self.to, self.to_pt = after.to, self._seen_from(after.points[-1])
        self.turned = after if after.ok else None

    def speed(self) -> float:
        return math.sqrt(sum(c * c for c in self.v)) * 3.6

    def net_clearance(self, net_h: float) -> float | None:
        p0, last = self.points[0], self.points[-1]
        if (p0[0] - NET_X) * (last[0] - NET_X) >= 0 or self.v[0] == 0:
            return self.turned.net_clearance(net_h) if self.turned is not None else None
        t = (NET_X - p0[0]) / self.v[0]
        return p0[2] + self.v[2] * t - G * t * t / 2 - net_h


def _flights(arcs: Sequence[Mapping], events: Sequence[Mapping], segments: Sequence[Mapping]) -> dict[str, dict]:
    """Each event's flight by event id: the first arc struck from it, and
    the `turn` arcs after it."""
    kinds = {e["id"]: e["label"] for e in events}
    read: list[_Arc] = []
    for raw in sorted(arcs, key=lambda a: a["start"]):
        if not raw.get("turn"):
            read.append(_Arc(raw))
        elif read and read[-1].frm == raw["from"]:
            read[-1].continue_with(raw)
    arcs = [a for a in read if a.ok]
    fl: dict[str, dict] = {}
    for a in arcs:
        if a.frm in fl or a.frm not in kinds:
            continue
        net_h = _segment(segments, a.start)["calibration"]["net_height_m"]
        crossed = a.to_pt[1] > 0
        fl[a.frm] = dict(
            kind=a.kind, speed=a.speed(), contact=a.points[0][2],
            net_clearance=a.net_clearance(net_h), seen=a.seen, frm=a.frm_pt, to=a.to_pt, start_x=a.start_x,
            crossed=crossed, blocked=a.kind == "spike" and kinds.get(a.to) == "block",
        )
    for f in fl.values():
        lz = _zone(COURT - f["to"][0], f["to"][1]) if not f["blocked"] and f["crossed"] else None
        f["landing_zone"] = lz
        f["off_court"] = not f["blocked"] and f["crossed"] and lz is None
    by_rally: dict[int, list[Mapping]] = {}
    for e in events:
        if e.get("rally_id") is not None:
            by_rally.setdefault(e["rally_id"], []).append(e)
    for e in events:
        if e["label"] != "spike" or e["id"] not in fl:
            continue
        rally = by_rally.get(e.get("rally_id"), [])
        idx = next((i for i, x in enumerate(rally) if x["id"] == e["id"]), None)
        after = rally[idx + 1:] if idx is not None else []
        result = _attack_result(fl[e["id"]], fl[e["id"]]["start_x"] < NET_X, after)
        if result:
            fl[e["id"]]["attack"] = {"result": result}
    return fl


def _attack_result(f: Mapping, from_left: bool, after: Sequence[Mapping]) -> str | None:
    """What an attack led to, from the touches after it (TouchRecord.swift):
    「直接得分」 (a kill), 「失誤」 (out or into the net), or None — the rule
    reads no other result."""
    if not after:
        return None
    nxt = after[0]
    then = after[1] if len(after) > 1 else None

    def ours(e):
        xy, b3 = e.get("court_xy"), e.get("ball_3d")
        x = xy[0] if xy else (b3[0] if b3 else None)
        return None if x is None else (x < NET_X) == from_left

    def in_court(e):
        xy = e.get("court_xy")
        return None if not xy else (0 <= xy[0] <= 2 * NET_X and 0 <= xy[1] <= COURT)

    if nxt["label"] == "score":
        if not f["crossed"]:
            return "失誤"
        landed = in_court(nxt)
        if landed is None:
            return None
        if not landed:
            return "失誤"
        return "直接得分" if ours(nxt) is False else None
    if nxt["label"] == "block":
        if not then:
            return None
        if then["label"] == "score":
            # Down on the attackers' own side off the block: blocked, no kill.
            return None if in_court(then) is True and ours(then) is True else "直接得分"
        return None
    if ours(nxt) is True:
        return None
    if then and then["label"] == "score":
        return "直接得分"
    return None


# ---- what a touch's path shows, and how well ----

def seen(t):
    return bool(t.get("seen"))


def has_path(t):
    return len(t.get("to") or ()) == 2


def crossed(t):
    """The path goes over the net (tracked or estimated): it ends beyond the
    net, or it came down in the other court (an end rounded onto the net
    line still did)."""
    return has_path(t) and (t["to"][1] > 0 or bool(t.get("landing_zone")))


def clearly_over(t):
    """A tracked path that ends beyond the net by more than NET_BAND: the
    next touch is the other side's."""
    return seen(t) and has_path(t) and t["to"][1] > NET_BAND


def inside(t):
    """A path that stays on the toucher's side ends inside that court."""
    x, y = t["to"]
    return 0 <= x <= COURT and -COURT <= y <= 0


def out_of_court(t):
    """A path that ends outside both courts."""
    x, y = t["to"]
    return not (0 <= x <= COURT and -COURT <= y <= COURT)


def level(t):
    return TRACKED if seen(t) else ESTIMATED


def landed(t):
    """The level of the evidence that the ball came down in the other court,
    or None."""
    if t.get("landing_zone"):
        return level(t)
    if (t.get("attack") or {}).get("result") == "直接得分":
        return ESTIMATED  # inferred from the touches, not a measurement
    return None


def failed(t):
    """The level of the evidence that the ball went out or into the net, or
    None. The height at the net is read off a fitted path, and a ball-net
    contact is a detection: both are estimates. A block is made at the net,
    so neither says anything about it."""
    lv = []
    if t.get("off_court"):
        lv.append(level(t))
    if t["kind"] != "block":
        if t.get("net_clear", 0) < 0:
            lv.append(ESTIMATED)
        if t.get("net_touch") and not crossed(t):
            lv.append(ESTIMATED)  # hit the net and did not go over
    if (t.get("attack") or {}).get("result") == "失誤":
        lv.append(ESTIMATED)
    return min(lv) if lv else None


def faulted(t, winner):
    """Whether the ball failed. Contrary evidence is settled by level; at the
    same level the path cannot tell a ball that clipped the tape and went
    over from one that did not, and the score decides: it failed if its side
    lost."""
    f, g = failed(t), landed(t)
    if f is None:
        return False
    if g is None or f != g:
        return g is None or f < g
    return t["team"] != winner


def tracked_fault(t, winner):
    return faulted(t, winner) and failed(t) == TRACKED


# ---- step 0: one entry per contact ----

def clean(touches):
    """The detected events as contacts.

    - A ball-net contact (kind "net") is no touch: it marks the touch before
      it, whose ball hit the net.
    - Two events of one side on adjacent frames are one contact: a frame is
      the video's time resolution, and by the rules teammates touching the
      ball together make one touch. The later event carries the flight.
    """
    out = []
    for t in touches:
        if t.get("kind") == "net":
            if out:
                out[-1] = dict(out[-1], net_touch=True)
            continue
        p = out[-1] if out else None
        if (p and t.get("team") and p.get("team") == t["team"] and t.get("frame") is not None
                and p.get("frame") is not None and t["frame"] - p["frame"] <= 1):
            out[-1] = dict(t, net_touch=t.get("net_touch") or p.get("net_touch"))
            continue
        out.append(t)
    return out


# ---- step 1: the match's winners and servers ----

def opening_serve(r):
    """The side a tracked serve was struck from (the flight's tracked start
    places it), or None."""
    ts = [t for t in clean(r.get("touches", [])) if t.get("team")]
    t = ts[0] if ts else None
    return t["team"] if t and t["kind"] == "serve" and seen(t) and has_path(t) else None


def estimated_serve(r):
    """The side an untracked serve's estimated flight began on, or None."""
    ts = [t for t in clean(r.get("touches", [])) if t.get("team")]
    t = ts[0] if ts else None
    return t["team"] if t and t["kind"] == "serve" and not seen(t) and has_path(t) else None


def serving(r, before=None):
    """Who served the rally, by the rally's own evidence: a tracked serve;
    else the detector's serving side and an estimated serve's flight, which
    are evidence of one level: where they disagree, the rules decide (the
    previous rally's winner, before, when given), else neither does. None
    when nothing names one."""
    if opening_serve(r):
        return opening_serve(r)
    field, est = r.get("server"), estimated_serve(r)
    if field and est and field != est:
        return before if before in (field, est) else None
    return field or est


def settle(rallies):
    """Each rally with its winner and server checked against the rules.

    The server is named by the rally's own evidence (a tracked serve, else
    the detector's serving side); only without it, by the rules, the
    previous rally's winner in the same set.

    The winner is the detector's prediction, unless the next rally of the
    same set has a tracked serve from the other side: the side that won
    serves next, and where a serve's flight is tracked starting is the most
    reliable fact there is about a rally's winner (it changed 36 winners
    across 12 user matches, 33 rightly). A set's first serve says nothing of
    the rally before. A user's correction is never changed, nor a rally
    whose sides cannot be told (``sided`` False).
    """
    out, prev = [], None
    for i, r in enumerate(rallies):
        if prev is not None and (prev["set"] is None or prev["set"] != r["set"]):
            prev = None
        own = serving(r, prev["winner"] if prev else None)
        r = dict(r, server=own or (prev["winner"] if prev else None))
        w = r["winner"]
        later = rallies[i + 1] if i + 1 < len(rallies) else None
        if (w and not r["by_user"] and r["sided"] and later and r["set"] is not None and later["set"] == r["set"]
                and opening_serve(later) == OTHER[w]):
            r = dict(r, winner=OTHER[w], loser=w)
        out.append(r)
        prev = r
    return out


# ---- step 2: a physically possible rally ----

def mirror(p):
    """A point seen from the other side of the net: left and right, near and
    far swap."""
    return [round(COURT - p[0], 1), round(-p[1], 1)]


def relabel(t, team):
    """The touch given to the other side. Its path is a measurement and
    stays; it was written from the side of the net the flight began on, so
    it is turned to the new side's view. What was read off the old view goes
    (the zone it came down in, the attack's inferred result): the turned
    path shows where it went. That it came down out stays: that is where the
    ball landed, from either side."""
    t = {k: v for k, v in t.items() if k != "landing_zone"}
    for k in ("at", "to"):
        if t.get(k):
            t[k] = mirror(t[k])
    if t.get("attack"):
        t["attack"] = dict(t["attack"], result=None)
    return dict(t, team=team, fixed=True)


def above_net(t, net):
    """Whether the contact was above the top of the net, None when unknown.
    Only from above the net can a ball be struck down into the other court:
    below it, a ball sent over has to be lifted."""
    h = t.get("contact_h")
    return None if h is None or net is None else h > net


def run_length(out):
    """How many touches the side of the last one has made in a row (a block
    is none)."""
    n = 0
    for t in reversed(out):
        if t["team"] != out[-1]["team"]:
            break
        n += t["kind"] != "block"
    return n


def hittable(t):
    """Whether a set's tracked path ends where sets that were hit end."""
    x, y = t["to"]
    return -SET_REACH_SIDE <= x <= COURT + SET_REACH_SIDE and -SET_REACH_DEPTH <= y <= 0


def team_touches(ts):
    return [t for t in ts if t["kind"] != "block"]  # a block is no team touch


def round_trip(a, b):
    """Whether a ball struck at a could have reached the net and come back to
    b in the time between them (no faster than it was struck). Where b was
    played is its contact point, else where a's flight ended. Unknown
    distances or speed allow it."""
    there = b.get("at") or a.get("to")
    if not (a.get("at") and there and a.get("speed") and "t" in a and "t" in b):
        return True
    return a["speed"] / 3.6 * (b["t"] - a["t"]) >= -a["at"][1] - there[1]


def reconstruct(r):
    """The rally's contacts with labels corrected from higher evidence.

    Sides:
    - Only the rally's first touch can be a serve, and it is the server's.
      A first touch tracked going over from the serving side is the serve,
      whatever its label. With the serve undetected, the first touch is the
      receiving side's.
    - A ball tracked going over the net is next played by the other side.
      A ball short of the net places nothing: the other side can play it at
      the net. Nor does one tracked ending within NET_BAND of the net: the
      side's own setter can play it there.
    - A block is made against the other side's ball: by the side opposite
      the touch before it. A "block" after its own side's pass that stayed
      on that side answers nothing: it is the side's next touch.
    - No side blocks its own attack: a touch with no place of its own,
      between a pass tracked staying on its side and a block labeled with
      the touch's side, was the passing side's.
    - A touch no evidence places, and that has no side, is dropped.
    Kinds, by what the touch did:
    - An attack is sent at the other court. A side's first touch on a ball
      that came over, whose path does not reach the net (and that no block
      or net contact followed), is a dig or a reception.
    - The other side's touch on an attack tracked not crossing is made at
      the net: a block.
    - A side's first touch on the other side's ball is a reception or a
      dig, whatever the motion: no side sets a ball it has not touched yet.
    - A set known to go over the net is an attack (a dump, or a hit taken
      for a set). Known: tracked, or estimated and then played by the other
      side, or estimated as the winner's last touch. A pass known to go over
      that was played above the top of the net is an attack too (only from
      there can a ball be struck down); below it, it was lifted over: a free
      ball.
    - An attack short of the net that its own side plays again came back
      off a block, which is put in when it went undetected: only if the
      ball could have got to the net and back in the time, and it did not
      go out or into the net.
    The end:
    - The point ends on the loser's side. A winner's touch after a ball
      tracked dead (out, or into the net) is a dead ball handled, and is
      dropped. So is a winner's last touch that is not a strike and is not
      shown going over (or is shown failing), after a loser's ball with any
      sign of failing: the score and that sign explain the end, where
      keeping the touch would need touches nobody saw. A winner's last touch
      that is not a strike and is tracked ending outside its own court was
      not play either (its own ball dying would have lost it the point); it
      is dropped.
    - A winner's last touch that is not a strike and not shown going over
      cannot have ended the point. As the rally's only touch (when the
      winner served), or after the winner's own ball whose path was only
      estimated, it was the loser's.
    Order: what the score settles about the end comes before an undetected
    block is put in, because the score is the higher evidence; a block
    rests on an estimated path and an assumption.
    """
    w, l = r["winner"], r["loser"]
    server, net = r.get("server"), r.get("net_height")
    out, side = [], None
    cleaned = clean(r.get("touches", []))
    for j, t in enumerate(cleaned):
        then = cleaned[j + 1] if j + 1 < len(cleaned) else None
        first = not out
        want = None
        prev = out[-1] if out else None
        if out and t["kind"] == "serve":
            # Only the rally's first touch serves; the label still tells of
            # an overhand strike.
            t = dict(t, kind="receive", was="serve")
        if first and server and t["kind"] != "serve" and t.get("team") == server and seen(t) and crossed(t):
            # Tracked going over from the serving side before the receivers
            # touched it: by the rules only the serve can be.
            t = dict(t, kind="serve")
        if (prev and t["kind"] == "block" and t.get("team") == prev["team"] and prev["kind"] not in STRIKES
                and not crossed(prev)):
            # A block answers the other side's ball; after the side's own pass
            # that stayed on its side it is the side's next touch.
            t = dict(t, kind="spike" if above_net(t, net) else "receive")
        if first and server:
            want = server if t["kind"] == "serve" else OTHER[server]
        elif t["kind"] == "block" and out:
            want = OTHER[prev["team"]]
        elif side:
            want = side
        elif (prev and t["kind"] != "block" and not has_path(t) and t.get("at") is None and prev["kind"] not in STRIKES
              and seen(prev) and has_path(prev) and not crossed(prev) and run_length(out) < 3
              and then and then["kind"] == "block" and then.get("team") == t.get("team")):
            # The side's pass was tracked staying on its side; this touch has
            # no place of its own, and a block labeled with its side follows.
            # No side blocks its own attack: the attack was the passing side's.
            want = prev["team"]
        if want and t.get("team") != want:
            t = relabel(t, want)
        if not t.get("team"):
            continue
        out.append(t)
        side = OTHER[t["team"]] if clearly_over(t) else None
    for i, t in enumerate(out):
        before = out[i - 1] if i else None
        nxt = out[i + 1] if i + 1 < len(out) else None
        if before and before["team"] != t["team"]:
            if t["kind"] == "set":
                # A side's first touch answers the other side's ball: a
                # reception or a dig, whatever the motion looked like.
                out[i] = t = dict(t, kind="receive")
            if (t["kind"] == "spike" and crossed(before) and has_path(t) and not crossed(t)
                    and not t.get("blocked") and not t.get("net_touch")):
                out[i] = t = dict(t, kind="receive")
            elif t["kind"] != "block" and before["kind"] == "spike" and seen(before) and has_path(before) and not crossed(before):
                out[i] = t = dict(t, kind="block")
        known_over = crossed(t) and (seen(t) or nxt is not None and nxt["team"] != t["team"]
                                     or nxt is None and t["team"] == w)
        high = above_net(t, net)
        if known_over and (t["kind"] == "set" or t["kind"] == "receive" and high):
            out[i] = dict(t, kind="spike", was=t["kind"])
    while len(out) > 1 and out[-1]["team"] == w and out[-1]["kind"] != "serve":
        t, prev = out[-1], out[-2]
        if tracked_fault(prev, w) or (prev["team"] == l and failed(prev) and t["kind"] not in STRIKES
                                       and (not crossed(t) or faulted(t, w))):
            out.pop()
            continue
        if t["kind"] not in STRIKES and seen(t) and has_path(t) and not crossed(t) and not inside(t):
            out.pop()  # the winner's own ball out of its own court: a dead ball handled
            continue
        if t["kind"] not in STRIKES and not crossed(t) and prev["team"] == w and not seen(prev):
            out[-1] = relabel(t, l)
        break
    if (len(out) == 1 and out[0]["team"] == w and out[0]["kind"] not in STRIKES and not crossed(out[0])
            and server != l):
        out[0] = relabel(out[0], l)
    i = 0
    while i + 1 < len(out):
        a, b = out[i], out[i + 1]
        if (a["kind"] == "spike" and b["team"] == a["team"] and b["kind"] != "block" and has_path(a)
                and not crossed(a) and not faulted(a, w) and not a.get("net_touch") and round_trip(a, b)):
            out.insert(i + 1, dict(kind="block", team=OTHER[a["team"]], inferred=True))
        i += 1
    return out


# ---- step 3: how it ended ----

def answering(ts, l, server):
    """(cause, came, evidenced): what the loser's last run of touches was
    answering — the cause if the loser failed it, whether that ball was the
    other side's attack set up out of sight, and whether it is known to have
    come over."""
    i = len(ts) - 1
    while i >= 0 and ts[i]["team"] == l:
        i -= 1
    if i < 0:
        if server == l:
            return "serve_error", False, False
        return "receive_error", False, True
    t = ts[i]
    k = t["kind"]
    came = crossed(t) or k in STRIKES
    if k == "set" and seen(t) and has_path(t) and not crossed(t) and not failed(t) and hittable(t):
        # The other side's set was tracked to where sets are hit: what came
        # over was its attack, undetected.
        return "defense_error", True, False
    if k == "serve":
        return "receive_error", False, came
    if k == "block":
        return "blocked", False, came
    if free_ball(ts, i):
        return "chance_ball_error", False, came
    if k == "spike":
        return "defense_error", False, came
    return "chance_ball_error", False, came


def sends_over(team):
    """True when the side's last touch is its third-or-later off its own
    organised set: the touch that plays the ball over."""
    return len(team) >= 3 and team[-2]["kind"] == "set" and team[-1]["kind"] != "block"


def free_ball(ts, i):
    """Whether ts[i] was a free ball sent over (送嗆): its side's touch off its
    own organised set, not labeled an attack (nor a serve, an overhand
    strike), played from below where attacks are struck."""
    t = ts[i]
    j = i
    while j > 0 and ts[j - 1]["team"] == t["team"]:
        j -= 1
    label = t.get("was") or t["kind"]
    h = t.get("contact_h")
    return (sends_over(team_touches(ts[j:i + 1])) and label not in ("spike", "serve")
            and h is not None and h < ATTACK_FLOOR)


def loser_failed(ts, w, l, server, last_touch=True):
    """The cause when the loser's touch failed, and that touch (the point
    lost by it): the last touch in ts is the loser's."""
    i = len(ts) - 1
    while i >= 0 and ts[i]["team"] == l:
        i -= 1
    run = ts[i + 1:]
    team = team_touches(run)
    last = run[-1]
    k = last["kind"]
    proof = seen(last) and not last.get("fixed")

    def lost(reason, t=last):
        if reason == "blocked" and t["kind"] != "spike":
            # The cover failed off the block that put the loser's attack
            # down: as it is scored, the point was lost by that attack (the
            # touch before the block), not by the cover. An attack that went
            # undetected (the touch before the block not filed as one) is no
            # touch to name.
            put_down = (i > 0 and ts[i - 1]["team"] == l
                        and _stat(ts, i - 1, {}).startswith("attack."))
            return Verdict(reason, _deciding(ts[i - 1], "lost") if put_down else None)
        return Verdict(reason, _deciding(t, "lost"))

    serve = next((t for t in run if t["kind"] == "serve"), None)
    if serve:
        return lost("serve_error", serve)
    # A side's attack ends its run: touches of its own after it handled a ball
    # already dead (or are the same contact detected twice).
    earlier = [t for t in run[:-1] if t["kind"] == "spike"]
    if earlier:
        return lost("blocked" if earlier[-1].get("blocked") else "spike_error", earlier[-1])
    # Its place in the side's touches: the first answers the other side, the
    # second sets, the one off an organised set attacks.
    setter = len(team) == 2 and last["kind"] != "block"
    if k != "block" and landed(last) == TRACKED and not faulted(last, w) and proof:
        # Tracked landing in the other court, against the score.
        return lost(("set_error" if setter and (k == "set" or last.get("was") == "set") else "spike_error" if k == "spike"
                else "chance_ball_send_error" if free_ball(ts, len(ts) - 1) else "set_error" if k == "set" and len(team) >= 2
                else answering(ts, l, server)[0]))
    if k == "spike":
        if last.get("blocked"):
            return lost("blocked")
        if last.get("was") == "set" and setter and faulted(last, w):
            return lost("set_error")
        if free_ball(ts, len(ts) - 1):
            # Its set off its own organised set went over: a free ball sent.
            return lost("chance_ball_send_error")
        if faulted(last, w):
            return lost("spike_error")
        cause, attack_unseen, _ = answering(ts, l, server)
        if len(run) == 1 and last.get("at") is None and not has_path(last) and attack_unseen:
            # A lone "attack" with no place of its own, answering the other
            # side's set that stayed on its side: no attack could be made off
            # that ball, so the touch was a defence of its undetected attack.
            return lost(cause)
        return lost("spike_error")
    if k == "block":
        # Blocking the winner's attack is the first line of the defence: an
        # attack that went off the block out (打手出界) or through it beat the
        # defence. Only the blocker touching the net is a fault of its own.
        return lost("other" if last.get("net_touch") else "defense_error")
    if sends_over(team):
        # Off its organised set a side plays the ball over: a spike is an
        # attack; a pass or set lifted over is a free ball sent (送嗆).
        return lost("chance_ball_send_error" if free_ball(ts, len(ts) - 1) else "spike_error")
    if k == "set" and len(team) >= 2:
        if last_touch and seen(last) and has_path(last) and not failed(last) and hittable(last):
            # The set was tracked to where sets are hit, nothing shows it
            # failing, and nobody touched the ball after it: the hit went
            # undetected. The failed attack is not among the touches, so no
            # touch is named.
            return Verdict("spike_error", None)
        return lost("set_error")
    return lost(answering(ts, l, server)[0])


class Verdict(NamedTuple):
    """A rally's loss reason and the touch that decided it
    (``{event_id, effect}``); either None when the rule cannot tell."""
    reason: str | None
    deciding: dict | None


def _deciding(t, effect):
    """The decided touch as the result names it; None for a touch the rule
    put in (no detected event to point at)."""
    return {"event_id": t["id"], "effect": effect} if t.get("id") else None


def decide(r) -> Verdict:
    """The loss reason for one settled rally and the touch that decided it."""
    w, l = r.get("winner"), r.get("loser")
    if not w:
        return Verdict(None, None)
    server = r.get("server")
    ts = reconstruct(r)
    if not ts:
        # Nothing detected all rally: a rally that was played leaves touches,
        # so it most likely ended on the serve (the video-checked missing
        # points were hidden serve faults). Without the server there is
        # nothing to go on.
        return Verdict("serve_error" if server == l else "receive_error" if server == w else None, None)
    last = ts[-1]
    k = last["kind"]
    if last["team"] == l:
        return loser_failed(ts, w, l, server)

    # The winner's ball was the last touch: the loser never played it, so
    # it won the point.
    def won(reason):
        return Verdict(reason, _deciding(last, "won"))

    proof = seen(last) and not last.get("fixed")
    if tracked_fault(last, w) and proof:
        # A tracked fault the score contradicts: the line call was off, or
        # the loser touched the ball on the way. Either way the loser failed
        # to play the ball that came over.
        return won({"serve": "receive_error", "spike": "defense_error", "block": "blocked"}.get(k, "chance_ball_error"))
    if k in STRIKES and proof and has_path(last) and not crossed(last):
        return Verdict(None, None)  # the winner's strike tracked staying on its own side
    prev = ts[-2] if len(ts) > 1 else None
    if (k == "spike" and prev and prev["team"] == l and prev["kind"] not in STRIKES and seen(prev)
            and has_path(prev) and not crossed(prev) and not prev.get("fixed")):
        # The loser's ball was tracked short of the net and the winner hit it
        # there: the loser's touch is what failed.
        return loser_failed(ts[:-1], w, l, server, last_touch=False)
    if k not in STRIKES and not crossed(last):
        # The ball was still on the winner's side: what followed went
        # undetected. With touches left a side most often sets and attacks,
        # so the likeliest end is the loser failing to dig it — a guess, so
        # no touch is named.
        return Verdict("defense_error" if run_length(ts) < 3 else None, None)
    if k == "serve":
        return won("receive_error")
    if free_ball(ts, len(ts) - 1):
        return won("chance_ball_error")
    if k == "spike":
        return won("defense_error")
    if k == "block":
        return won("blocked")
    return won("chance_ball_error")


# ---- the stat sheet ----

#: The stat sheet's lines (``touch_stats``): category -> its outcomes.
STAT_SHEET = {
    "serve": ("ace", "in", "error"),
    "receive": ("attack", "no_attack", "lost"),
    "attack": ("kill", "error", "blocked", "in"),
    "block": ("kill", "touch", "lost"),
    "dig": ("attack", "no_attack", "lost"),
    "free": ("attack", "no_attack", "lost"),
    "set": ("good", "bad", "lost"),
}
#: Every line a touch is filed on: ``category.outcome``.
STATS = frozenset(f"{category}.{outcome}" for category, outcomes in STAT_SHEET.items() for outcome in outcomes)
#: The lines that credit the point to the winner's touch.
WINNING_STATS = frozenset({"serve.ace", "attack.kill", "block.kill"})


def touch_stats(r, verdict: Verdict) -> list[dict]:
    """Each detected touch of a rally with a winner, filed on the stat sheet
    as ``{event_id, stat}``: a category and how the touch turned out.

    The deciding touch, and the winner's touch credited with the point, are
    filed by the loss reason (``_decided``), so the sheet tells the same
    story as the reason even where touches went undetected: a receive error
    is a ``receive.lost`` and the serve's ``ace`` whichever detected touch of
    the receiving side failed. The credit goes only to the winner's detected
    strike (serve, spike, block) the failed touch answered. The set an
    undetected attack was hit off is ``set.good``.

    Any other touch is filed by its place: a serve, a block or a spike is
    one; a side's first touch answers the other side's ball — a reception
    off the serve (or with the serve undetected), a dig off its attack or
    block, else a free ball taken; its second sets; its third and later send
    the ball over, an attack whatever the motion. A reception, dig, free
    ball or set that led to the side's attack is ``attack`` / ``good``, one
    that did not ``no_attack`` / ``bad``. A serve in play is ``in``, an
    attack played on ``in`` (``blocked`` when the block it met was credited
    with the point), a block that did not end the point ``touch``."""
    if not r.get("winner"):
        return []
    ts = reconstruct(r)
    decided = _decided(ts, verdict)
    return [
        {"event_id": t["id"], "stat": decided.get(i) or _stat(ts, i, decided)}
        for i, t in enumerate(ts)
        if t.get("id")  # a touch the rule put in has no detected event to file
    ]


#: The loser's deciding touch, by loss reason (defense_error: ``dig.lost``,
#: or ``block.lost`` for a block).
LOST_STATS = {
    "serve_error": "serve.error",
    "receive_error": "receive.lost",
    "set_error": "set.lost",
    "spike_error": "attack.error",
    "chance_ball_send_error": "attack.error",
    "chance_ball_error": "free.lost",
    "blocked": "attack.blocked",
}
#: The winner's touch credited with the point, by loss reason: the serve the
#: reception failed on, the attack the defence failed on, the block that put
#: the attack down. A free ball the loser failed to play is no kill.
WON_STATS = {
    "receive_error": "serve.ace",
    "defense_error": "attack.kill",
    "blocked": "block.kill",
    "chance_ball_error": "attack.in",
}
#: The loss reasons that are the winner's ace, kill or block seen from the
#: loser's side: the winner's point, never the loser's own error, whether or
#: not that strike was detected and credited.
EARNED_REASONS = frozenset(reason for reason, stat in WON_STATS.items() if stat in WINNING_STATS)
#: The strike each credit goes to, when the loser's deciding touch failed on
#: it: a winner's touch of another kind (its strike went undetected, e.g. a
#: set tracked to where sets are hit) is credited nothing.
CREDITED_KIND = {"serve.ace": "serve", "attack.kill": "spike", "block.kill": "block"}


def _decided(ts, verdict: Verdict) -> dict[int, str]:
    """Touch position -> its line, for the deciding touch and the winner's
    touch the loser's deciding touch failed on (the ball its run answered),
    both read off the loss reason. A reason outside the tables (``other``)
    files the deciding touch by its place, as lost. A spike error with no
    touch named was hit off the loser's last touch, its set, undetected: that
    set is ``set.good``."""
    deciding = verdict.deciding
    reason = verdict.reason
    if deciding is None:
        return {len(ts) - 1: "set.good"} if reason == "spike_error" and ts and ts[-1]["kind"] == "set" else {}
    at = next((i for i, t in enumerate(ts) if t.get("id") == deciding["event_id"]), None)
    if at is None:
        return {}
    t = ts[at]
    if deciding["effect"] == "won":
        return {at: WON_STATS[reason]}
    if reason == "defense_error":
        stat = "block.lost" if t["kind"] == "block" else "dig.lost"
    else:
        stat = LOST_STATS.get(reason) or _stat(ts, at, {}, lost=True)
    decided = {at: stat}
    credit = WON_STATS.get(reason)
    start = at
    while start > 0 and ts[start - 1]["team"] == t["team"]:
        start -= 1
    # The winner's touch the deciding touch failed on: the block right after
    # a blocked attack (none when it went undetected), else the ball the
    # loser's run answered.
    winners = at + 1 if reason == "blocked" else start - 1
    if (credit in CREDITED_KIND and 0 <= winners < len(ts) and ts[winners]["team"] != t["team"]
            and ts[winners]["kind"] == CREDITED_KIND[credit]):
        decided[winners] = credit
    return decided


def _stat(ts, i, decided: dict[int, str], lost: bool = False) -> str:
    """ts[i]'s line by its place; ``lost`` for a deciding touch the loss
    reason does not file."""
    t = ts[i]
    k = t["kind"]
    start = i
    while start > 0 and ts[start - 1]["team"] == t["team"]:
        start -= 1
    side = ts[start:]
    run = side[:next((j for j, u in enumerate(side) if u["team"] != t["team"]), len(side))]
    place = len(team_touches(ts[start:i + 1]))  # 1st, 2nd, ... touch of its side
    attacked = any(u["kind"] == "spike" for u in run[i - start + 1:])
    following = ts[i + 1] if i + 1 < len(ts) else None
    if k == "serve":
        return "serve.error" if lost else "serve.in"
    if k == "block":
        return "block.lost" if lost else "block.touch"
    if k == "spike" or place >= 3:
        if lost:
            return "attack.error"
        put_down = (following is not None and following["team"] != t["team"]
                    and following["kind"] == "block" and decided.get(i + 1) == "block.kill")
        return "attack.blocked" if put_down else "attack.in"
    if place == 2:
        return "set.lost" if lost else "set.good" if attacked else "set.bad"
    came = ts[start - 1]["kind"] if start > 0 else "serve"
    category = "receive" if came == "serve" else "dig" if came in ("spike", "block") else "free"
    return f"{category}.lost" if lost else f"{category}.attack" if attacked else f"{category}.no_attack"
