"""The trajectory's second check on placed actions (court/recheck.py) and the
ball's own flight from a touch (positions.own_flight), on synthetic
parabolic ball tracks seen through a known sideline camera."""
import numpy as np
import pytest

from yp_video.court import camera, geometry, positions, recheck
from yp_video.court.annotations import Calibration

SIZE = (1920, 1080)
FPS = 30.0
G = np.array([0.0, 0.0, -9.81])


def _pinhole(focal=1.2, center=(9.0, -12.0, 3.0), target=(9.0, 4.5, 1.0)):
    """A sideline camera as a court-metres → normalized-image function."""
    aspect = SIZE[0] / SIZE[1]
    c, t = np.array(center), np.array(target)
    z = (t - c) / np.linalg.norm(t - c)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    rot = np.vstack([x, np.cross(z, x), z])
    k = np.array([[focal, 0, aspect / 2], [0, focal, 0.5], [0, 0, 1]])

    def see(p):
        u = k @ (rot @ np.asarray(p, float) - rot @ c)
        return (float(u[0] / u[2] / aspect), float(u[1] / u[2]))

    return see


SEE = _pinhole()
CALIBRATION = Calibration(
    points={n: SEE((*xy, 0.0)) for n, xy in geometry.LANDMARKS.items()}
    | {n: SEE((*xy, 2.43)) for n, xy in geometry.NET_LANDMARKS.items()},
    net_height_m=2.43, frame_size=SIZE,
)


def _path(p0, v0, t):
    t = np.asarray(t, float)[:, None]
    return np.asarray(p0, float) + np.asarray(v0, float) * t + 0.5 * G * t**2


def _track(frame0, p0, v0, frames):
    """Ball boxes on the flight leaving frame `frame0`, at each of `frames`."""
    points = _path(p0, v0, [(f - frame0) / FPS for f in frames])
    return {"fps": FPS, "frames": {str(f): [[*SEE(p), 0.9]] for f, p in zip(frames, points)}}


EMPTY = {"fps": FPS, "frames": {}}


def _event(frame, label, p, *, rally=1, fps=FPS, **extra):
    """A placed event as compute leaves it, with the analysis' score/rule;
    the player's feet under the ball unless `court_xy` says otherwise."""
    p = None if p is None else [float(v) for v in p]
    return {
        "id": f"f{frame}", "frame": frame, "time": round(frame / fps, 3), "rally_id": rally, "label": label,
        "ball_image": list(SEE(p)) if p is not None else None, "ball_3d": p,
        "court_xy": p[:2] if p is not None else None, **({"score": 0.9} | extra),
    }


def _ids(events):
    return [(e["id"], e["label"]) for e in events]


# A spike at frame 30 (1.0 s) that comes down at 1.604 s on (15.0, 3.6).
SPIKE_P0, SPIKE_V0 = (12.0, 3.0, 3.0), (5.0, 1.0, -2.0)
LAND_T = (-2.0 + np.sqrt(4.0 + 2 * 9.81 * 3.0)) / 9.81
LANDING = _path(SPIKE_P0, SPIKE_V0, [LAND_T])[0]
SPIKE_TRACK = _track(30, SPIKE_P0, SPIKE_V0, range(31, 49))


def _land_frame():
    return 30 + round(LAND_T * FPS)


# ── own_flight ───────────────────────────────────────────────────────────


def test_own_flight_follows_the_ball_from_the_touch_to_the_floor():
    cam = camera.solve(CALIBRATION)
    spike = _event(30, "spike", SPIKE_P0)
    # A lamp boxed over the two seconds after: the windows that cover only
    # the ball are the ones that fit it.
    track = {"fps": FPS, "frames": {**SPIKE_TRACK["frames"]}}
    for f in range(49, 90):
        track["frames"][str(f)] = [[0.9, 0.1, 0.9]]
    fit = positions.own_flight(cam, SIZE[0] / SIZE[1], track, spike, 2.0, np.random.default_rng(0))
    assert fit is not None and fit.frames >= 17
    assert fit.landing() == pytest.approx(LAND_T, abs=0.02)
    assert fit.at(np.array([fit.landing()]))[0][:2] == pytest.approx(LANDING[:2], abs=0.1)


def test_own_flight_needs_the_touch_placed():
    cam = camera.solve(CALIBRATION)
    spike = _event(30, "spike", None)
    assert positions.own_flight(cam, SIZE[0] / SIZE[1], SPIKE_TRACK, spike, 2.0, np.random.default_rng(0)) is None


# ── C1: end events against the ball's own landing ───────────────────────


def test_c1_keeps_the_end_event_nearest_the_landing():
    late_score = _event(60, "score", (16.0, 1.0, 0.0), score=0.7)
    events = [_event(30, "spike", SPIKE_P0), late_score]
    landed = {
        "id": f"f{_land_frame()}", "label": "ground", "frame": _land_frame(), "time": round(_land_frame() / FPS, 2),
        "xy": list(SEE(LANDING)), "visible": True, "score": 0.4, "rule": "end_dedupe",
    }
    out = recheck.recheck(events, SPIKE_TRACK, CALIBRATION, dropped=[landed], protected=())
    assert _ids(out) == [("f30", "spike"), (landed["id"], "ground")]
    assert out[1]["revised_by"] == "C1" and out[1]["score"] == 0.4 and "rule" not in out[1]
    # An analysis without the rules' dropped events: nothing to swap to.
    assert _ids(recheck.recheck(events, SPIKE_TRACK, CALIBRATION, dropped=[], protected=())) == _ids(events)


def test_c1_weighs_where_the_end_event_was_against_when():
    # The kept end at the landing's frame but 5 m off it; the dropped one a
    # tenth of a second later where the ball came down.
    off = _event(_land_frame(), "score", (LANDING[0], LANDING[1] + 5.0, 0.0))
    frame = _land_frame() + 3
    landed = {
        "id": f"f{frame}", "label": "ground", "frame": frame, "time": round(frame / FPS, 2),
        "xy": list(SEE(LANDING)), "visible": True, "score": 0.4, "rule": "end_dedupe",
    }
    out = recheck.recheck([_event(30, "spike", SPIKE_P0), off], SPIKE_TRACK, CALIBRATION, dropped=[landed], protected=())
    assert _ids(out) == [("f30", "spike"), (landed["id"], "ground")]


def test_c1_drops_a_filled_ground_far_from_the_landing():
    far = _event(_land_frame() + 40, "ground", (15.0, 3.6, 0.0), rule="ground_fill", rule_score=0.5, score=None)
    del far["score"]
    near = dict(far, id="near", frame=_land_frame() + 20, time=round((_land_frame() + 20) / FPS, 3))
    spike = _event(30, "spike", SPIKE_P0)
    assert _ids(recheck.recheck([spike, far], SPIKE_TRACK, CALIBRATION, dropped=[], protected=())) == [("f30", "spike")]
    # 0.67 s off the landing: kept.
    assert len(recheck.recheck([spike, near], SPIKE_TRACK, CALIBRATION, dropped=[], protected=())) == 2


@pytest.mark.parametrize(("vz", "kept"), [(5.0, False), (2.0, True)])
def test_c1_drops_a_filled_net_the_ball_flew_over(vz, kept):
    p0, v0 = (6.0, 3.0, 2.5), (4.0, 0.0, vz)
    track = _track(30, p0, v0, range(31, 61))
    at_net = _path(p0, v0, [22 / FPS])[0]  # x ≈ 8.9: at the net, 22 frames on
    events = [
        _event(30, "set", p0),
        _event(52, "net", at_net, rule="net_fill_end", rule_score=0.3),
    ]
    del events[1]["score"]
    out = recheck.recheck(events, track, CALIBRATION, dropped=[], protected=())
    assert _ids(out) == _ids(events if kept else events[:1])


# ── C2: a set whose ball came from the other side ───────────────────────


@pytest.mark.parametrize(("set_x", "label"), [(14.0, "receive"), (9.5, "set")])
def test_c2_a_set_after_a_touch_across_the_net_is_a_receive(set_x, label):
    events = [_event(30, "receive", (4.0, 3.0, 1.0)), _event(60, "set", (set_x, 3.0, 2.5))]
    out = recheck.recheck(events, EMPTY, CALIBRATION, dropped=[], protected=())
    assert out[1]["label"] == label
    assert ("revised_by" in out[1]) == (label == "receive")
    assert events[1]["label"] == "set"  # the input is not changed


@pytest.mark.parametrize(("receive_feet", "set_feet", "label"), [
    # The receive's ball placed across the net, its player's feet on the
    # set's side: the arc into it was fitted wrong, nothing is relabelled.
    ((14.0, 3.0), (14.0, 3.0), "set"),
    # Feet near the net tell no side: the ball decides (2026-1116-C-02
    # f20324, a receive whose player stood at the net).
    ((9.5, 3.0), (14.0, 3.0), "receive"),
    ((4.0, 3.0), (9.2, 3.0), "receive"),
    # The set's own feet back on the receive's side.
    ((4.0, 3.0), (4.0, 3.0), "set"),
    # No feet (none detected, or off court): the ball alone.
    (None, (14.0, 3.0), "receive"),
    (None, None, "receive"),
])
def test_c2_both_touches_sides_by_ball_and_feet(receive_feet, set_feet, label):
    events = [
        _event(30, "receive", (4.0, 3.0, 1.0), court_xy=receive_feet),
        _event(60, "set", (14.0, 3.0, 2.5), court_xy=set_feet),
    ]
    out = recheck.recheck(events, EMPTY, CALIBRATION, dropped=[], protected=())
    assert out[1]["label"] == label


# ── C3: two touches the ball cannot fly between ─────────────────────────


def test_c3_drops_the_non_spike_of_an_unreachable_pair():
    events = [
        _event(30, "spike", (6.0, 3.0, 3.0), score=0.3),
        _event(33, "block", (16.0, 3.0, 1.0), score=0.95),
    ]
    out = recheck.recheck(events, EMPTY, CALIBRATION, dropped=[], protected=())
    assert _ids(out) == [("f30", "spike")]


def test_c3_drops_the_lower_score_without_a_spike():
    filled = _event(33, "receive", (16.0, 3.0, 1.0), rule="receive_fill", rule_score=0.8)
    del filled["score"]
    events = [_event(30, "receive", (6.0, 3.0, 1.0), score=0.5), filled]
    out = recheck.recheck(events, EMPTY, CALIBRATION, dropped=[], protected=())
    assert _ids(out) == [("f33", "receive")]


def test_c3_keeps_both_without_scores():
    # An analysis from before results carried scores: nothing tells which
    # of the pair is the false one, so neither goes. A spike pair still
    # loses its non-spike.
    events = [_event(30, "receive", (6.0, 3.0, 1.0)), _event(33, "receive", (16.0, 3.0, 1.0))]
    for e in events:
        del e["score"]
    assert recheck.recheck(events, EMPTY, CALIBRATION, dropped=[], protected=()) == events
    events[0]["label"] = "spike"
    out = recheck.recheck(events, EMPTY, CALIBRATION, dropped=[], protected=())
    assert _ids(out) == [("f30", "spike")]


def test_short_gap_within_error_kept():
    # A spike, the net 0.05 s later, 0.8 m on: within two placement errors.
    events = [
        _event(60, "spike", (8.2, 3.0, 3.0), fps=60.0),
        _event(63, "net", (9.0, 3.0, 2.9), fps=60.0),
    ]
    assert recheck.recheck(events, EMPTY, CALIBRATION, dropped=[], protected=()) == events
    # 2.2 m in 0.05 s is 44 m/s point to point, but 24 m/s allowing for
    # where each was placed: kept.
    events[1]["ball_3d"] = [10.4, 3.0, 2.9]
    assert recheck.recheck(events, EMPTY, CALIBRATION, dropped=[], protected=()) == events


def test_protected_untouched():
    unreachable = [_event(30, "spike", (6.0, 3.0, 3.0)), _event(33, "block", (16.0, 3.0, 1.0))]
    assert _ids(recheck.recheck(unreachable, EMPTY, CALIBRATION, dropped=[], protected={"f33"})) == _ids(unreachable)
    across = [_event(30, "receive", (4.0, 3.0, 1.0)), _event(60, "set", (14.0, 3.0, 2.5))]
    assert recheck.recheck(across, EMPTY, CALIBRATION, dropped=[], protected={"f60"}) == across
    ground = _event(_land_frame() + 40, "ground", (15.0, 3.6, 0.0), rule="ground_fill", rule_score=0.5)
    spike = _event(30, "spike", SPIKE_P0)
    assert len(recheck.recheck([spike, ground], SPIKE_TRACK, CALIBRATION, dropped=[], protected={ground["id"]})) == 2


# ── Nothing to check ────────────────────────────────────────────────────


def test_no_track_returns_input():
    events = [_event(30, "spike", (6.0, 3.0, 3.0)), _event(33, "block", (16.0, 3.0, 1.0))]
    assert recheck.recheck(events, None, CALIBRATION, dropped=[], protected=()) == events


def test_rally_without_touches():
    ends = [_event(30, "score", (4.0, 3.0, 0.0)), _event(90, "ground", (5.0, 3.0, 0.0), rally=2)]
    assert recheck.recheck(ends, SPIKE_TRACK, CALIBRATION, dropped=[], protected=()) == ends
    assert recheck.recheck([], SPIKE_TRACK, CALIBRATION, dropped=[], protected=()) == []


def test_no_pair_across_segments():
    # The spike is the last event of one camera's segment, the block the
    # first of the next: each segment is checked on its own share, so the
    # pair is never judged.
    before, after = _event(30, "spike", (6.0, 3.0, 3.0)), _event(33, "block", (16.0, 3.0, 1.0))
    assert recheck.recheck([before], EMPTY, CALIBRATION, dropped=[], protected=()) == [before]
    assert recheck.recheck([after], EMPTY, CALIBRATION, dropped=[], protected=()) == [after]
