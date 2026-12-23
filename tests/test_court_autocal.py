"""Auto-calibrating a video's camera positions on synthetic views: the true court accepted, a
moving camera and two equally likely courts handed to a person, a return to an earlier view
kept as one position, and courts settled elsewhere in the folder used as starts."""

import numpy as np
import pytest

from fixtures.court_scene import look_at, render, video
from yp_video.court import autocal, paint, pinhole
from yp_video.court.fit import Fit, fit_all
from yp_video.court.judge import Decision, apart, decide
from yp_video.court.net import NL

SIZE = (1920, 1080)
THETA = look_at((-4.0, -5.0, 2.4))
PANNED = look_at((-4.0, -5.0, 2.4), target=(11.0, 4.5, 0.0))


def NO_MORE(times):
    """A video that gives no frames beyond those sampled."""
    return []


def _truth_points(theta, size):
    return paint.landmarks(paint.oriented(pinhole.hom_of(theta, size), size)[0], size)


def _worst_px(points, truth, size):
    common = [k for k in truth if k in points and 0 <= truth[k][0] <= 1 and 0 <= truth[k][1] <= 1]
    assert len(common) >= 4
    return max(np.hypot((points[k][0] - truth[k][0]) * size[0], (points[k][1] - truth[k][1]) * size[1]) for k in common)


def _close(pos, theta, size):
    """The court found lies on the true one: its lines in frame within 8 px (judge.apart; > 20 px is a
    wrong court; v1 settles 4–7 px off on these views, its far corners pulled by the crossing lines),
    and its landmarks named as geometry names them (a misnamed one lies 100s of px off)."""
    assert apart(pinhole.hom_of(theta, size), pinhole.hom_of(np.asarray(pos.theta), size), size, 0) < 8
    assert _worst_px(pos.points, _truth_points(theta, size), size) < 12


def _fit(theta, score):
    info = {"per": {0: 1.0, 1: 1.0, NL: 1.0}, "len": {0: 600.0, 1: 600.0, NL: 500.0}, "feet_on": None, "feet_all": None,
            "net_contig": None, "posts": [], "stage": "as is", "src": "test"}
    return Fit(score, theta, 2.24, info)


def test_reason_codes():
    def code(why, decision="ASK"):
        return autocal.reason_code(Decision(decision, why, None, []))
    assert code("floor 0.9 net 0.8", "ACCEPT") is None
    assert code("positions agree (own, P2): floor 0.9", "ACCEPT") is None
    assert code("ambiguous: floor") == "ambiguous"
    assert code("positions disagree (own | P2): floor") == "ambiguous"
    assert code("every court contradicts the scene: camera in an impossible place") == "contradiction"
    assert code("positions favour (P2) but none accepted: floor") == "contradiction"
    assert code("positions agree (P2) on a court this view does not hold: floor") == "contradiction"
    assert code("paint missing under the court: floor") == "paint_missing"
    assert code("no net where the court puts it: floor") == "no_net"
    assert code("net out of view: floor") == "net_out_of_view"
    assert code("no fit") == "no_fit"
    with pytest.raises(ValueError):
        code("something new")


def test_scene_accepts_true_court():
    frames, records = video([THETA] * 8)
    court = autocal.calibrate(frames, records, None, SIZE, [], NO_MORE)
    assert len(court.positions) == 1 and court.spans == [{"start": 0.0, "position": 0}] and court.main == 0
    pos = court.positions[0]
    assert pos.decision == "accept" and pos.reason_code is None and pos.rival is None
    _close(pos, THETA, SIZE)
    assert len(pos.net_image) == 4 and len(pos.guides) >= 5


def test_portrait_frames_keep_aspect():
    size = (1080, 1920)
    theta = look_at((-9.0, -8.0, 3.0), focal_h=0.55, size=size)
    assert autocal.scaled(np.zeros((1920, 1080, 3), np.uint8)).shape[:2] == (1080, 607)
    frames, records = video([theta] * 8, size=size)
    court = autocal.calibrate(frames, records, None, size, [], NO_MORE)
    pos = court.positions[0]
    assert court.frame_size == size and pos.decision == "accept"
    assert apart(pinhole.hom_of(look_at((-9.0, -8.0, 3.0), focal_h=0.55, size=(607, 1080)), (607, 1080)),
                 pinhole.hom_of(np.asarray(pos.theta), (607, 1080)), (607, 1080), 0) < 8
    assert _worst_px(pos.points, _truth_points(theta, size), (607, 1080)) < 12


def test_moving_camera_hands_to_people():
    thetas = [look_at((-4.0, -5.0, 2.4), target=(5.0 + 1.5 * i, 4.5, 0.0)) for i in range(10)]
    frames, records = video(thetas, wall_texture=True)
    court = autocal.calibrate(frames, records, None, SIZE, [], NO_MORE)
    assert len(court.positions) == 1 and court.spans == [{"start": 0.0, "position": 0}]
    pos = court.positions[0]
    assert pos.decision == "ask" and pos.reason_code == "moving" and pos.points == {}


def test_return_position_owns_two_spans():
    frames, records = video([THETA] * 6 + [PANNED] * 6 + [THETA] * 6, wall_texture=True)
    court = autocal.calibrate(frames, records, None, SIZE, [], NO_MORE)
    assert len(court.positions) == 2
    assert [s["position"] for s in court.spans] == [0, 1, 0] and [s["start"] for s in court.spans] == [0.0, 5.5, 11.5]
    assert court.main == 0
    for pos, theta in zip(court.positions, (THETA, PANNED)):
        assert pos.decision == "accept"
        _close(pos, theta, SIZE)


def test_a_brief_position_the_camera_holds_is_its_own():
    # tracking samples ~25 s apart: a view held over two samples only is looked at again around them
    frames, records = video([THETA] * 6 + [PANNED] * 2 + [THETA] * 6, wall_texture=True)
    for r in records:
        r["frames"] = [f * 25 for f in r["frames"]]
    frames = [(f * 25, t * 25, im) for f, t, im in frames]
    held = render(PANNED, wall_texture=True)[0]
    court = autocal.calibrate(frames, records, None, SIZE, [], lambda times: [(round(t * 30), t, held) for t in times])
    assert len(court.positions) == 2 and [s["position"] for s in court.spans] == [0, 1, 0]
    assert court.positions[0].share == pytest.approx(12 / 14) and court.positions[1].share == pytest.approx(2 / 14)
    assert court.positions[1].decision == "accept"
    _close(court.positions[1], PANNED, SIZE)


def test_ambiguous_has_points_and_rival():
    bg, *_ = render(THETA)
    other = look_at((-6.0, -2.0, 2.4))
    D = decide([_fit(THETA, 1000.0), _fit(other, 860.0)], SIZE, 400, np.empty((0, 2)))
    pos = autocal.camera_position(D, THETA, paint.segments(bg, 400), SIZE, 1.0)
    assert pos.decision == "ask" and pos.reason_code == "ambiguous"
    assert _worst_px(pos.points, _truth_points(THETA, SIZE), SIZE) < 0.5
    assert _worst_px(pos.rival["points"], _truth_points(other, SIZE), SIZE) < 0.5
    assert pos.guides and pos.net_image


def test_contradiction_has_no_points():
    D = Decision("ASK", "paint missing under the court: floor 0.1", _fit(THETA, 10.0), [])
    pos = autocal.camera_position(D, THETA, np.empty((0, 4)), SIZE, 1.0)
    assert pos.reason_code == "paint_missing" and pos.points == {} and pos.guides == [] and pos.rival is None


def _cal(theta, size, frame_size=None, match_id="m1"):
    return {"match_id": match_id, "frame_size": frame_size or size, "segments": [{"start": 0.0, "points": _truth_points(theta, size)}]}


def test_seed_with_other_aspect_is_ignored():
    assert autocal.seeds_from_calibrations([_cal(THETA, SIZE, frame_size=(1080, 1920))], SIZE) == []
    seeds = autocal.seeds_from_calibrations([_cal(THETA, SIZE, frame_size=(3840, 2160))], SIZE)
    assert len(seeds) == 1 and seeds[0].match_id == "m1"
    h_seed, h_true = pinhole.hom_of(seeds[0].theta, SIZE), pinhole.hom_of(THETA, SIZE)
    assert apart(h_true, h_seed, SIZE, 0) < 1.0


def test_seed_rescues_far_start():
    bg, boxes, scores, feet = render(THETA)
    top = paint.floor_top(boxes, scores) * SIZE[1]
    ev, _, _ = autocal.evidence(bg, top, boxes, scores, feet)
    first = fit_all(look_at((24.0, -6.0, 2.4), target=(4.0, 4.5, 0.0)), ev, "wrong")
    assert autocal.reseed(first, ev, bg, [], []).decision == "ASK"
    seed = autocal.seeds_from_calibrations([_cal(THETA, SIZE)], SIZE)
    assert autocal.reseed(first, ev, bg, seed, []).decision == "ACCEPT"
