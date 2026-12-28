"""Court positions of one video's play: the actor's feet at each contact, the
ball's 3D point there, where it landed, and the arcs in between — fitted to
the detected ball where it was seen (court/trajectory.py), else the
ballistic path joining the two touches.

The one implementation: the labeling web page and the production worker's
court job both call `compute`, each gathering the inputs its own way (the web
from local records and annotations, the worker from the analysis and
identify results — through `compute_segments`, as an App match is
calibrated again wherever its camera moved). Pure — no file is read here.

`compute_segments(fix=True)` also hands back the action fix: the actions as
the trajectory's second check (court/recheck.py) revised them, and the
rallies it changed placed again — with the flights no arc fits split where
the ball turned (C4: a touch nobody labelled, drawn but never an action).
The court placement itself is never revised — the fix is a file of its own.

A position that cannot be real is left out rather than drawn: feet past the
free zone, or a contact higher than anyone reaches, is a failed projection —
and one bad point turns every arc it touches into nonsense.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Literal, NotRequired, TypedDict

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

from yp_video.action import rules
from yp_video.contracts.action import END_LABELS
from yp_video.court import camera, geometry, recheck, trajectory
from yp_video.court.annotations import Calibration

#: How far past the court lines a player can still stand (the free zone).
FREE_ZONE_M = 3.0
#: The highest a ball is plausibly touched.
MAX_CONTACT_Z_M = 4.5
#: Longest gap between two touches still drawn as one flight. Past this the
#: ball has surely been touched in between by something unlabeled.
MAX_FLIGHT_S = 2.0
SERVE_LABEL = "serve"
#: The ball meeting the net: no player touched it, it was on the net's plane.
NET_LABEL = "net"
#: How far above the net top a net contact can still be (the ball's
#: radius, and a tape the ball rolls over).
NET_TOP_SLACK_M = 0.3
#: How far inside its end line a server's feet may still be placed: a jump
#: serve is struck in the air past the line, and far feet project long.
SERVE_INSIDE_M = 2.0
#: The same for the end line far from the camera, when saying that an actor
#: is not the server: a few pixels are metres there, and right and wrong
#: actors look alike until one stands at the net.
FAR_SERVE_INSIDE_M = 7.0
#: A camera nearer an end line than this looks along it: where a ray
#: crosses that line says nothing about depth.
MIN_LINE_OFFSET_M = 1.0

#: Points sampled along each arc.
ARC_SAMPLES = 16
#: A turn this close before the next touch is that touch, seconds.
TURN_BEFORE_NEXT_S = 0.2
#: An arc crossing the net's plane this far under its top went through it.
UNDER_NET_M = 0.1
#: Windows after a touch the ball's own flight is fitted over, seconds: a
#: window past where the ball was touched again takes in a second flight,
#: one too short sees too little of the first.
OWN_FLIGHT_WINDOWS_S = (0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0)

#: An event's feet: normalized image (x, y), or why there are none.
Feet = Mapping[str, Sequence[float] | str]

#: Told how much of the placing is done, 0–1, as the flights are fitted —
#: the slow part; placing the touches themselves is instant.
Progress = Callable[[float], None]


def _unreported(_: float) -> None:
    pass


class Segment(BaseModel):
    """One camera position of a video: the calibration that holds from
    `start` until the next segment's start (a camera moved mid-match is
    calibrated again)."""

    model_config = ConfigDict(extra="forbid")
    #: Video seconds the calibration holds from.
    start: float = Field(ge=0, allow_inf_nan=False)
    calibration: Calibration


class Segments(RootModel[list[Segment]]):
    """A video's segments, covering it whole: the first from 0, each later
    one starting after the one before."""

    @model_validator(mode="after")
    def _cover(self) -> "Segments":
        starts = [s.start for s in self.root]
        if not starts or starts[0] != 0:
            raise ValueError("the first segment starts at 0")
        if any(b <= a for a, b in zip(starts, starts[1:])):
            raise ValueError("each segment starts after the one before")
        return self


class CourtSize(TypedDict):
    length: float
    width: float


class PositionedEvent(TypedDict):
    """One action placed on the court."""

    id: str
    frame: int
    time: float
    rally_id: int | None
    label: str | None
    #: The actor's feet in the frame (normalized); None for a landing or
    #: when unplaced.
    foot_image: tuple[float, float] | None
    #: The annotated ball point in the frame; None when not visible.
    ball_image: tuple[float, float] | None
    #: Actor's feet — or, for a landing, where the ball came down — in court
    #: metres; None when it cannot be placed (``reason`` says why).
    court_xy: tuple[float, float] | None
    in_court: bool
    #: The ball at the touch, metres; None without a camera or ball point.
    ball_3d: tuple[float, float, float] | None
    #: Why court_xy is None: occluded, no association, no detection,
    #: outside rally, no takeoff, off court, ball hidden, not the server
    #: (a serve whose actor stands nowhere near its end line), net edge on
    #: (the camera stands in the net's plane) or off the net (a net contact
    #: whose ray misses the net).
    reason: str | None
    #: Set on a serve whose actor stands too far into the court to have
    #: served it (`_not_server`): the touch is nobody's.
    not_server: NotRequired[bool]


#: One ballistic flight between touches, sampled evenly in time. ``from`` is
#: a keyword, hence the functional form.
Arc = TypedDict(
    "Arc",
    {
        "rally_id": int,
        #: The touch that sent the ball — what the flight is coloured by.
        "label": str | None,
        "from": str,
        #: None when nothing followed the touch within MAX_FLIGHT_S.
        "to": str | None,
        #: When the ball was really touched: the spotted time, moved by the
        #: fit (at most trajectory.TOUCH_SLACK_S).
        "start": float,
        "end": float,
        "points": list[tuple[float, float, float]],
        #: "ball": fitted to the detected ball; "touches": the gravity path
        #: joining its two touches, nothing seen in between.
        "source": Literal["ball", "touches"],
        #: Ball fits only: frames of the ball seen on the flight, and the fit's
        #: reprojection error.
        "frames": NotRequired[int],
        "rmse": NotRequired[float],
        #: A flight followed from its touch alone: seen up to this second,
        #: extrapolated after it.
        "seen_until": NotRequired[float],
        #: The flight of `from` after it turned (C4, the action fix only):
        #: continues the arc before it, the touch that turned it unlabelled.
        "turn": NotRequired[bool],
    },
)


class CourtPlacement(TypedDict):
    """Where the play happened: every event placed, and the flights between."""

    units: Literal["m"]
    court: CourtSize
    events: list[PositionedEvent]
    arcs: list[Arc]


class ActionFix(TypedDict):
    """The actions as the second check revised them, and where they were:
    the rallies it changed placed again, the rest as first placed."""

    version: Literal[1]
    #: The analysis' action_events revised, same shape: one relabelled or
    #: brought back from action_dropped carries ``revised_by`` (the check).
    action_events: list[dict]
    #: Recomputed over the revised action_events (action/rules.py).
    attacks: list[dict]
    rally_outcomes: list[dict]
    events: list[PositionedEvent]
    arcs: list[Arc]


ACTION_FIX_VERSION = 1
#: With the fix, the share of `compute_segments`' progress the first
#: placement fills; the check brings it to FIX_CHECKED, the refit to 1.
FIX_FIRST_PASS = 0.45
FIX_CHECKED = 0.5


def _in_play_area(court_xy: np.ndarray) -> bool:
    x, y = court_xy
    return (
        -FREE_ZONE_M <= x <= geometry.COURT_LENGTH + FREE_ZONE_M
        and -FREE_ZONE_M <= y <= geometry.COURT_WIDTH + FREE_ZONE_M
    )


def _lift(cam: camera.Camera | None, ball: Sequence[float] | None, court_xy: np.ndarray) -> np.ndarray | None:
    if cam is None or ball is None:
        return None
    point = camera.lift(cam, tuple(ball), tuple(court_xy))
    return point if point is not None and 0 <= point[2] <= MAX_CONTACT_Z_M else None


def _on_net(
    cam: camera.Camera | None, ball: Sequence[float] | None, net_height_m: float,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """A net contact's (court_xy, ball_3d, reason): the ball's image ray
    meets the net's plane, at most NET_TOP_SLACK_M over its top — no feet to
    ask, the net itself fixes the depth. A camera standing in that plane
    sees it edge on, so where the ray crosses says nothing."""
    if ball is None:
        return None, None, "ball hidden"
    if cam is None or abs(cam.center[0] - geometry.COURT_LENGTH / 2) < MIN_LINE_OFFSET_M:
        return None, None, "net edge on"
    point = camera.cross_x(cam, tuple(ball), geometry.COURT_LENGTH / 2)
    if point is None or not 0 <= point[2] <= net_height_m + NET_TOP_SLACK_M or not _in_play_area(point[:2]):
        return None, None, "off the net"
    return point[:2], point, None


def _inside(end: float, court_xy: np.ndarray) -> float:
    """How far into the court from the end line at x = `end`, metres;
    negative behind it."""
    return float(court_xy[0]) if end == 0 else end - float(court_xy[0])


def _serve_end(placed: list[dict], k: int) -> float | None:
    """The end line (court x) the serve at placed[k] was struck from: the
    one its actor stands at (SERVE_INSIDE_M), else the far end from the next
    touch of its rally that was placed — the receive, on the other side of
    the net, though one close to the net can project across it. A net
    contact is on neither side. None when nothing tells."""
    serve = placed[k]
    if serve["court_xy"] is not None:
        for end in (0.0, geometry.COURT_LENGTH):
            if _inside(end, serve["court_xy"]) <= SERVE_INSIDE_M:
                return end
    for e in placed[k + 1:]:
        if e["rally_id"] != serve["rally_id"]:
            return None
        if e["court_xy"] is not None and e["label"] not in (SERVE_LABEL, NET_LABEL):
            return geometry.COURT_LENGTH if e["court_xy"][0] < geometry.COURT_LENGTH / 2 else 0.0
    return None


def _not_server(cam: camera.Camera | None, floor: np.ndarray | None) -> bool:
    """Whether a serve's actor cannot have served it: seen by a camera
    behind an end line, they stand too far in from both lines
    (SERVE_INSIDE_M from the camera's own, FAR_SERVE_INSIDE_M from the
    other) — someone the ball passed in front of, the server behind them or
    out of the shot. `floor` is where their feet project, off the court
    too."""
    if cam is None or floor is None or 0 <= cam.center[0] <= geometry.COURT_LENGTH:
        return False
    end = 0.0 if cam.center[0] < 0 else geometry.COURT_LENGTH
    return SERVE_INSIDE_M < _inside(end, floor) < geometry.COURT_LENGTH - FAR_SERVE_INSIDE_M


def _place_serve(cam: camera.Camera | None, e: dict, end: float | None) -> dict:
    """A serve's feet where they can be the server's — behind the serving
    end line (SERVE_INSIDE_M) — else its ball where the ball's image ray
    crosses that line: the server is often out of the shot, or another
    player was picked. Unchanged when neither is known."""
    xy = e["court_xy"]
    if end is None or (xy is not None and abs(xy[0] - end) <= SERVE_INSIDE_M):
        return e
    if cam is None or e.get("ball") is None or abs(cam.center[0] - end) < MIN_LINE_OFFSET_M:
        return {**e, "court_xy": None, "ball_3d": None, "reason": "not the server"}
    c, d = np.array(cam.center), cam.ray(tuple(e["ball"]))
    s = (end - c[0]) / d[0] if abs(d[0]) > 1e-9 else -1.0
    point = c + s * d
    if s <= 0 or not (0 <= point[2] <= MAX_CONTACT_Z_M and _in_play_area(point[:2])):
        return {**e, "court_xy": None, "ball_3d": None, "reason": "not the server"}
    return {**e, "foot": None, "court_xy": point[:2], "ball_3d": point, "reason": None}


def _observations(track: Mapping, a: dict, last: int, touches: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The flight's ball sightings: every detected box from touch a's frame
    to frame `last`, plus the ball point of each of `touches` — (seconds
    from a, image xy)."""
    fps = float(track["fps"])
    t, xy = [], []
    for e in touches:
        if e.get("ball"):
            t.append(e["time"] - a["time"])
            xy.append(e["ball"])
    for frame in range(a["frame"], last + 1):
        for x, y, _score in track["frames"].get(str(frame), ()):
            t.append(frame / fps - a["time"])
            xy.append((x, y))
    return np.array(t, dtype=np.float64), np.array(xy, dtype=np.float64).reshape(-1, 2)


def _runs(events: list[dict]) -> list[list[dict]]:
    """Runs of consecutive touches of one rally, each no more than
    MAX_FLIGHT_S after the one before: the chains the ball is fitted along."""
    runs: list[list[dict]] = []
    for a, b in zip(events, events[1:]):
        if a["rally_id"] is None or a["rally_id"] != b["rally_id"] or not 0 < b["time"] - a["time"] <= MAX_FLIGHT_S:
            continue
        if runs and runs[-1][-1] is a:
            runs[-1].append(b)
        else:
            runs.append([a, b])
    return runs


def _flights(
    events: list[dict], cam: camera.Camera | None, aspect: float, track: Mapping | None,
    on_progress: Progress = _unreported,
) -> list[Arc]:
    """The ball's arc between each pair of consecutive touches of a rally.

    `events` (time order) holds every touch, placed or not, and only
    neighbours are joined — so an arc never jumps over an unplaced one, which
    would draw a single flight where the ball was really played twice.

    Each run of touches is fitted as one chain (trajectory.fit_chain): the
    detected ball over all its flights, with the touches already placed in
    3D (from the actor's feet, or a landing on the floor) as anchors. The
    fitted touch positions replace those events' ball_3d, so dots sit on the
    arcs. An arc is "ball" when enough of its flight was seen on it, else
    "touches" — the gravity path between its two placed touches.

    A placed touch no arc leaves — its next touch unplaced, or the two not
    joinable, or none following within MAX_FLIGHT_S — still gets the flight
    seen after it (`_open_flight`).

    A turn point among `events` (`compute`'s `turns`) is a touch to the fit,
    but its arcs are its touch's: `_ends`. It stands only when the flight
    into it is drawn: else its run is fitted again without it, the flight
    it split whole, as if the ball had never turned.

    `on_progress` hears each chain fitted, then each touch looked at for an
    open flight: the units of work, in order.
    """
    rng = np.random.default_rng(0)
    arcs: list[Arc] = []
    sent: set[str] = set()
    runs = _runs(events)
    open_flights = cam is not None and track is not None
    total = len(runs) + (len(events) if open_flights else 0)
    done = 0

    def advance() -> None:
        nonlocal done
        done += 1
        on_progress(done / total)

    def fit(run: list[dict]) -> tuple[list[tuple[dict, dict, Arc]], list[tuple[dict, np.ndarray]]]:
        """The run's arcs, each with the two touches it joins, and its
        touches' fitted ball points."""
        anchors = {k: e["ball_3d"] for k, e in enumerate(run) if e["ball_3d"] is not None}
        touches: list[np.ndarray | None] = [e["ball_3d"] for e in run]
        shifts = [0.0] * len(run)
        seen = [(0, float("nan"))] * (len(run) - 1)
        points = []
        if cam is not None:
            empty = (np.zeros(0), np.zeros((0, 2)))
            chain = trajectory.fit_chain(cam, aspect, [
                trajectory.Flight(
                    *(_observations(track, a, b["frame"], (a, b)) if track is not None else empty), b["time"] - a["time"],
                )
                for a, b in zip(run, run[1:])
            ], anchors, rng)
            touches, shifts, seen = chain.touches, chain.shifts, chain.seen
            points = [
                (e, point) for e, point in zip(run, touches)
                if point is not None and -trajectory.FLOOR_SLACK_M <= point[2] <= MAX_CONTACT_Z_M
            ]
        joined = []
        for k, (a, b) in enumerate(zip(run, run[1:])):
            start, end = a["time"] + shifts[k], b["time"] + shifts[k + 1]
            pa, pb, duration = touches[k], touches[k + 1], end - start
            if pa is None or pb is None or duration <= 0 or not trajectory.plausible(pa, pb, duration):
                continue
            frames, rmse = seen[k]
            evidence = (
                {"source": "ball", "frames": frames, "rmse": round(rmse, 4)}
                if frames >= trajectory.MIN_FRAMES else {"source": "touches"}
            )
            joined.append((a, b, {
                "rally_id": a["rally_id"],
                # The touch that sent the ball — what the flight is coloured by.
                "label": a["label"],
                **_ends(a, b),
                # When the ball was really touched: the spotted time, moved
                # by the fit (at most trajectory.TOUCH_SLACK_S).
                "start": round(start, 3),
                "end": round(end, 3),
                "points": [[round(float(v), 2) for v in p] for p in camera.arc(pa, pb, duration, ARC_SAMPLES)],
                **evidence,
            }))
        return joined, points

    lost: list[dict] = []
    for run in runs:
        joined, points = fit(run)
        # A turn stands only on the flight into it: without that, the
        # flight it splits is fitted whole.
        gone = [e for e in run if "turn_of" in e and not any(b is e for _, b, _ in joined)]
        if gone:
            lost += gone
            joined, points = fit([e for e in run if not any(e is g for g in gone)])
        for e, point in points:
            e["ball_3d"] = point
        for a, _, arc in joined:
            sent.add(a["id"])
            arcs.append(arc)
        advance()
    if open_flights:
        events = [e for e in events if not any(e is g for g in lost)]
        total -= len(lost)
        for a, b in zip(events, [*events[1:], None]):
            # A landing sends nothing: what follows it is a bounce.
            if a["id"] not in sent and a["ball_3d"] is not None and a["rally_id"] is not None and a["label"] not in END_LABELS:
                if b is not None and (b["rally_id"] != a["rally_id"] or not 0 < b["time"] - a["time"] <= MAX_FLIGHT_S):
                    b = None
                arc = _open_flight(cam, aspect, track, a, b, rng)
                if arc is not None:
                    arcs.append(arc)
            advance()
        arcs.sort(key=lambda arc: arc["start"])
    return arcs


def _ends(a: Mapping, b: Mapping | None) -> dict:
    """The arc from a to b's `from` and `to`: the touches. A turn point
    stands for the touch whose flight it splits — the arc from it is a
    `turn`, the one into it goes on to the touch after."""
    ends = {"from": a.get("turn_of", a["id"]), "to": b.get("next", b["id"]) if b is not None else None}
    return ends | {"turn": True} if "turn_of" in a else ends


def _open_flight(
    cam: camera.Camera, aspect: float, track: Mapping, a: dict, b: dict | None, rng: np.random.Generator,
) -> Arc | None:
    """The flight from a placed touch no arc leaves — a shank out past the
    free zone, a ball that left the shot, a touch nothing followed: fitted
    from the touch and the boxes seen after it alone, then followed down to
    the floor, or to the next touch `b` if that comes first. Past
    `seen_until` the path is extrapolated. None when too little of it was
    seen.
    """
    window = b["time"] - a["time"] if b is not None else MAX_FLIGHT_S
    last = b["frame"] if b is not None else a["frame"] + int(MAX_FLIGHT_S * float(track["fps"]))
    t, xy = _observations(track, a, last, (a,))
    fitted = trajectory.fit_open(cam, aspect, t, xy, a["ball_3d"], rng)
    if fitted is None:
        return None
    end = min(fitted.landing(), window)
    pa, pb = fitted.at(np.array([0.0, end]))
    if end <= 0 or not trajectory.plausible(pa, pb, end):
        return None
    return {
        "rally_id": a["rally_id"],
        "label": a["label"],
        # `to` None when nothing followed within MAX_FLIGHT_S.
        **_ends(a, b),
        "start": round(a["time"], 3),
        "end": round(a["time"] + end, 3),
        "points": [[round(float(v), 2) for v in p] for p in camera.arc(pa, pb, end, ARC_SAMPLES)],
        "source": "ball",
        "frames": fitted.frames,
        "rmse": round(fitted.rmse, 4),
        "seen_until": round(a["time"] + min(fitted.last, end), 3),
    }


def own_flight(
    camera: camera.Camera, aspect: float, track: Mapping, touch: Mapping, until_s: float, rng: np.random.Generator,
) -> trajectory.Trajectory | None:
    """The ball's own flight from placed `touch` (a PositionedEvent): fitted
    from its ball_3d to the detected ball alone over each of
    OWN_FLIGHT_WINDOWS_S up to `until_s` (just `until_s` when shorter than
    them all), the fit seen on the most frames kept — whatever the labelled
    touches after it say. None when the touch has no 3D ball point or no
    window fits."""
    if touch["ball_3d"] is None:
        return None
    a = {"frame": touch["frame"], "time": touch["time"], "ball": touch["ball_image"]}
    fps = float(track["fps"])
    best = None
    for window in [w for w in OWN_FLIGHT_WINDOWS_S if w <= until_s + 1e-9] or [until_s]:
        t, xy = _observations(track, a, touch["frame"] + int(window * fps), (a,))
        fitted = trajectory.fit_open(camera, aspect, t, xy, np.array(touch["ball_3d"], dtype=np.float64), rng)
        if fitted is not None and (best is None or fitted.frames > best.frames):
            best = fitted
    return best


def calibration_summary(calibration: Calibration) -> dict:
    """How well the marks fit, in a form a client can draw without any
    geometry of its own: the floor fit's error, the court's painted lines and
    the net projected back into the frame (normalized image points), and
    the camera — hence heights — when one could be solved.
    """
    fit = geometry.fit(calibration.points)
    to_image = np.array(fit.court_to_image)
    lines = [
        geometry.project(to_image, np.array([[x0, y0], [x1, y1]])).round(4).tolist()
        for x0, y0, x1, y1 in geometry.LINES
    ]
    try:
        cam = camera.solve(calibration)
    except camera.CameraError:
        cam = None
    net = None
    if cam is not None:
        half = geometry.COURT_LENGTH / 2
        net = camera.project(cam, np.array([
            [half, 0.0, calibration.net_height_m], [half, geometry.COURT_WIDTH, calibration.net_height_m],
        ])).round(4).tolist()
    return {
        "floor_rmse_m": round(fit.rmse_m, 3),
        "lines": lines,
        "net": net,
        "camera": {
            "rmse": round(cam.rmse, 4),
            "center": [round(v, 2) for v in cam.center],
            # Court metres to normalized image points, so a client can lay
            # any court point — a flight's every sample — onto the video.
            "projection": [[round(v, 6) for v in row] for row in cam.projection],
        } if cam else None,
    }


def compute(
    calibration: Calibration, events: Sequence[Mapping], feet: Feet, track: Mapping | None,
    on_progress: Progress = _unreported, *, turns: Sequence[Mapping] = (),
) -> CourtPlacement:
    """Place every event on the court.

    `events`: `{id, frame, time, label, ball, rally_id}` — `ball` the visible
    ball's normalized image point or None, `rally_id` None outside every
    rally. `feet`: event id → the actor's feet in the image, or the reason
    there are none (absent: no detection). `track`: the video's ball track
    (ball/track.py), None when the ball was not detected. `on_progress`:
    how much is done as the flights are fitted. `turns`: where the flight
    after a touch turned before the next one (`_turns`) — each splits that
    flight in two at its ball point, and is no event. Raises
    geometry.FitError when the marks cannot fit the floor.
    """
    to_court = np.array(geometry.fit(calibration.points).image_to_court)
    try:
        cam = camera.solve(calibration)
    except camera.CameraError:
        cam = None  # no camera, no heights: the floor positions still stand

    placed = []
    for event in sorted(events, key=lambda e: e["time"]):
        ball = event.get("ball")
        foot = floor = None
        if event["label"] in END_LABELS:
            # On the floor, so the floor homography places it on its own.
            court_xy = geometry.project(to_court, np.array([ball]))[0] if ball else None
            reason = "ball hidden" if ball is None else None if _in_play_area(court_xy) else "off court"
            if reason:
                court_xy = None
            ball_3d = np.array([court_xy[0], court_xy[1], 0.0]) if court_xy is not None else None
        elif event["label"] == NET_LABEL:
            court_xy, ball_3d, reason = _on_net(cam, ball, calibration.net_height_m)
        else:
            found = feet.get(event["id"], "no detection")
            if isinstance(found, str):
                court_xy, reason = None, found
            else:
                foot = (float(found[0]), float(found[1]))
                court_xy = floor = geometry.project(to_court, np.array([foot]))[0]
                reason = None if _in_play_area(court_xy) else "off court"
                if reason:
                    court_xy = None
            # The actor's feet anchor the ball's depth along its image ray.
            ball_3d = _lift(cam, ball, court_xy) if court_xy is not None else None
        placed.append({**event, "foot": foot, "court_xy": court_xy, "ball_3d": ball_3d, "reason": reason, "floor": floor})

    # The serving end can be read off the receive, so serves go second.
    placed = [
        {**_place_serve(cam, e, _serve_end(placed, k)), "not_server": _not_server(cam, e["floor"])}
        if e["label"] == SERVE_LABEL else e
        for k, e in enumerate(placed)
    ]

    labels = {e["id"]: e["label"] for e in placed}
    placed = sorted(placed + [
        {
            "id": f"turn:{t['after']}", "turn_of": t["after"], "next": t["before"], "frame": t["frame"],
            "time": t["time"], "rally_id": t["rally_id"], "label": labels[t["after"]], "foot": None,
            "court_xy": None, "ball_3d": np.array(t["ball_3d"], dtype=np.float64), "reason": None,
        }
        for t in turns
    ], key=lambda e: e["time"])

    length, width = geometry.COURT_LENGTH, geometry.COURT_WIDTH

    def out(e: dict) -> PositionedEvent:
        xy = e["court_xy"]
        return {
            "id": e["id"],
            "frame": e["frame"],
            "time": round(e["time"], 3),
            "rally_id": e["rally_id"],
            "label": e["label"],
            "foot_image": [round(v, 4) for v in e["foot"]] if e["foot"] and xy is not None else None,
            "ball_image": [round(float(v), 4) for v in e["ball"]] if e.get("ball") else None,
            "court_xy": [round(float(v), 2) for v in xy] if xy is not None else None,
            "in_court": xy is not None and bool(0 <= xy[0] <= length and 0 <= xy[1] <= width),
            "ball_3d": [round(float(v), 2) for v in e["ball_3d"]] if e["ball_3d"] is not None else None,
            "reason": e["reason"],
            **({"not_server": True} if e.get("not_server") else {}),
        }

    # First: fitting the arcs refines the touches' ball_3d.
    arcs = _flights(placed, cam, calibration.frame_size[0] / calibration.frame_size[1], track, on_progress)
    return {
        "units": "m",
        "court": {"length": length, "width": width},
        "events": [out(e) for e in placed if "turn_of" not in e],
        "arcs": arcs,
    }


def compute_segments(
    segments: Segments, events: Sequence[Mapping], feet: Feet, track: Mapping | None,
    on_progress: Progress = _unreported, *,
    fix: bool, analysis: Mapping | None, protected: Collection[str],
) -> tuple[CourtPlacement, ActionFix | None]:
    """`compute` for a video calibrated once per camera position: each
    segment places the events from its start until the next one's, so no
    arc joins touches seen through two cameras. `on_progress` hears the
    whole video's progress, each segment weighed by its share of the
    touches (with `fix`: the first placement up to FIX_FIRST_PASS, the
    check to FIX_CHECKED, placing the changed rallies again to 1). Raises geometry.FitError when any segment's marks cannot fit
    the floor.

    With `fix`, also the action fix: `events` must be the touches of
    `analysis` (the analysis result: rallies, action_events and, when the
    rules ran, action_dropped), and each segment's placed events are
    rechecked on its own camera — `protected`, the ids the user touched,
    never revised — and its flights no arc fits split where the ball turned
    (`_turns`). Without it the fix is None and the placement exactly what it
    always was."""
    parts = segments.root
    ends = [s.start for s in parts[1:]] + [float("inf")]
    shares = [
        sorted((e for e in events if part.start <= e["time"] < end), key=lambda e: e["time"])
        for part, end in zip(parts, ends)
    ]
    total = sum(len(share) for share in shares)
    first_pass = FIX_FIRST_PASS if fix else 1.0
    placed = []
    before = 0
    for part, share in zip(parts, shares):
        def scaled(f: float, start: int = before, weight: int = len(share)) -> None:
            on_progress(first_pass * (start + f * weight) / total)
        placed.append(compute(part.calibration, share, feet, track, scaled))
        before += len(share)
    placement: CourtPlacement = {
        "units": "m",
        "court": {"length": geometry.COURT_LENGTH, "width": geometry.COURT_WIDTH},
        "events": [e for p in placed for e in p["events"]],
        "arcs": [a for p in placed for a in p["arcs"]],
    }
    if not fix:
        return placement, None
    if analysis is None:
        raise ValueError("the action fix needs the analysis")
    return placement, _action_fix(parts, ends, shares, placed, feet, track, analysis, protected, on_progress)


def _action_fix(
    parts: Sequence[Segment], ends: Sequence[float], shares: Sequence[list[Mapping]],
    placed: Sequence[CourtPlacement], feet: Feet, track: Mapping | None,
    analysis: Mapping, protected: Collection[str], on_progress: Progress,
) -> ActionFix:
    """Each segment's placed events rechecked on its own camera, mapped back
    to the analysis' events, and the rallies the check changed or a flight
    turned in placed again — the rest keep their first events and arcs as
    they are."""
    # Two touches on one frame share an id: each placed event takes the next
    # analysis event of its id.
    sources: defaultdict[str, list[Mapping]] = defaultdict(list)
    for e in analysis["action_events"]:
        sources[e["id"]].append(e)
    dropped = analysis.get("action_dropped") or []
    action_events: list[dict] = []
    refits = []
    for part, end, share, first in zip(parts, ends, shares, placed):
        rows = []
        for given, e in zip(share, first["events"]):
            source = sources[e["id"]].pop(0)
            scores = {k: source[k] for k in ("score", "rule", "rule_score") if source.get(k) is not None}
            rows.append({**e, **scores, "_given": given, "_source": source})
        own_dropped = [d for d in dropped if part.start <= d["time"] < end]
        revised = recheck.recheck(rows, track, part.calibration, dropped=own_dropped, protected=protected)
        revived = {d["id"]: d for d in own_dropped}
        for e in revised:
            if "_source" not in e:
                source = {k: v for k, v in revived[e["id"]].items() if k != "rule"}
                action_events.append(source | {"revised_by": e["revised_by"]})
            elif "revised_by" in e:
                action_events.append({**e["_source"], "label": e["label"], "revised_by": e["revised_by"]})
            else:
                action_events.append(e["_source"])
        changed = {
            rally for rally in {e["rally_id"] for e in [*rows, *revised]}
            if _labelled(rows, rally) != _labelled(revised, rally)
        }
        # A turn stands while its two touches still follow one another.
        ids = [e["id"] for e in revised]
        follows = set(zip(ids, ids[1:]))
        turns = [t for t in _turns(first, part.calibration, track) if (t["after"], t["before"]) in follows]
        changed |= {t["rally_id"] for t in turns}
        again = [
            {**e["_given"], "label": e["label"]} if "_given" in e else {
                "id": e["id"], "frame": e["frame"], "time": revived[e["id"]]["time"], "label": e["label"],
                "ball": revived[e["id"]]["xy"], "rally_id": e["rally_id"],
            }
            for e in revised if e["rally_id"] in changed
        ]
        refits.append((part, first, changed, again, turns))
    on_progress(FIX_CHECKED)

    # Placing the changed rallies again, each segment weighed by its share.
    total = sum(len(again) for *_, again, _ in refits)
    positioned: list[PositionedEvent] = []
    arcs: list[Arc] = []
    before = 0
    for part, first, changed, again, turns in refits:
        if not changed:
            positioned += first["events"]
            arcs += first["arcs"]
            continue
        def scaled(f: float, start: int = before, weight: int = len(again)) -> None:
            on_progress(FIX_CHECKED + (1 - FIX_CHECKED) * (start + f * weight) / total)
        second = compute(part.calibration, again, feet, track, scaled, turns=turns)
        before += len(again)
        positioned += sorted(
            [e for e in first["events"] if e["rally_id"] not in changed] + second["events"], key=lambda e: e["time"],
        )
        arcs += sorted([a for a in first["arcs"] if a["rally_id"] not in changed] + second["arcs"], key=lambda a: a["start"])
    on_progress(1.0)
    return {
        "version": ACTION_FIX_VERSION,
        "action_events": action_events,
        "attacks": rules.attacks(analysis["rallies"], action_events),
        "rally_outcomes": rules.rally_outcomes(analysis["rallies"], action_events),
        "events": positioned,
        "arcs": arcs,
    }


def _turns(placement: CourtPlacement, calibration: Calibration, track: Mapping | None) -> list[dict]:
    """C4: where the ball turned between two consecutive touches of a rally
    at most MAX_FLIGHT_S apart that no arc fits — none joins them, no ball
    was seen on it, or it went through the net under its tape (a net
    contact's own flight aside): the end of the ball's own flight from the
    first touch (`own_flight`), when that is TURN_BEFORE_NEXT_S or more
    before the next one. Something unlabelled touched the ball there; the
    turn only anchors the flight, it is never an action.

    Each `{after, before, frame, time, rally_id, ball_3d}` — the touches
    around it and the ball there."""
    if track is None:
        return []
    try:
        cam = camera.solve(calibration)
    except camera.CameraError:
        return []
    aspect = calibration.frame_size[0] / calibration.frame_size[1]
    fps = float(track["fps"])
    rng = np.random.default_rng(0)
    arcs = {(arc["from"], arc["to"]): arc for arc in placement["arcs"]}
    events = placement["events"]
    turns = []
    for a, b in zip(events, events[1:]):
        if (
            a["rally_id"] is None or a["rally_id"] != b["rally_id"] or a["label"] in END_LABELS
            or not 0 < b["time"] - a["time"] <= MAX_FLIGHT_S
        ):
            continue
        arc = arcs.get((a["id"], b["id"]))
        if arc is not None and arc["source"] != "touches" and not (
            NET_LABEL not in (a["label"], b["label"]) and _under_net(arc, calibration.net_height_m)
        ):
            continue
        flight = own_flight(cam, aspect, track, a, b["time"] - a["time"], rng)
        if flight is None or b["time"] - (a["time"] + flight.last) < TURN_BEFORE_NEXT_S:
            continue
        time = a["time"] + flight.last
        turns.append({
            "after": a["id"], "before": b["id"], "frame": round(time * fps), "time": time, "rally_id": a["rally_id"],
            "ball_3d": [float(v) for v in flight.at(np.array([flight.last]))[0]],
        })
    return turns


def _under_net(arc: Mapping, net_top: float) -> bool:
    """Whether the arc crosses the net's plane more than UNDER_NET_M under
    its top."""
    p = np.array(arc["points"], dtype=np.float64)
    half = geometry.COURT_LENGTH / 2
    for p0, p1 in zip(p, p[1:]):
        if (p0[0] - half) * (p1[0] - half) < 0:
            u = (p0[0] - half) / (p0[0] - p1[0])
            if p0[2] + u * (p1[2] - p0[2]) < net_top - UNDER_NET_M:
                return True
    return False


def _labelled(events: Sequence[Mapping], rally: int | None) -> list[tuple[str, str | None]]:
    return [(e["id"], e["label"]) for e in events if e["rally_id"] == rally]
