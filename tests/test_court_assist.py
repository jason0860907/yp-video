"""Aligning a person's court marks to the floor's paint (court/assist.py) on synthetic views: rough marks
pulled onto the lines, a mark placed at the neighbouring line, a floor without paint, a court the scene
contradicts, too few floor marks, marks past the frame's edge, and no evidence to align on."""

import numpy as np

from fixtures.court_scene import look_at, render
from yp_video.court import assist, paint, pinhole
from yp_video.court.annotations import Calibration
from yp_video.court.evidence import PositionEvidence
from yp_video.court.geometry import LANDMARKS

SIZE = (1920, 1080)
THETA = look_at((-4.0, -5.0, 2.4))


def _truth(theta=THETA):
    """Every floor landmark's true normalised point (geometry's naming)."""
    return paint.landmarks(paint.oriented(pinhole.hom_of(theta, SIZE), SIZE)[0], SIZE)


def _evidence(theta=THETA, **kw):
    bg, boxes, scores, feet = render(theta, SIZE, **kw)
    return PositionEvidence(bg, paint.floor_top(boxes, scores) * SIZE[1], boxes, scores, feet)


def _marks(truth, offset, seed=0, inside_only=True):
    """The true points, each moved ``offset`` px in a random direction."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, (x, y) in truth.items():
        if inside_only and not (0 <= x <= 1 and 0 <= y <= 1):
            continue
        a = rng.uniform(0, 2 * np.pi)
        out[k] = (x + offset * np.cos(a) / SIZE[0], y + offset * np.sin(a) / SIZE[1])
    return out


def _cal(points):
    return Calibration(frame_size=SIZE, points=points, net_height_m=2.24)


def _worst_px(points, truth):
    return max(np.hypot((points[k][0] - truth[k][0]) * SIZE[0], (points[k][1] - truth[k][1]) * SIZE[1])
               for k in points if k in truth and 0 <= truth[k][0] <= 1 and 0 <= truth[k][1] <= 1)


def test_aligns_rough_marks():
    truth = _truth()
    marks = _marks(truth, 15)
    out = assist.assist(_cal(marks), _evidence())
    assert out.mode == "aligned" and out.moved == [] and not out.marks_contradict
    # v1 settles 4–7 px off on these synthetic views; the marks were 15 px off
    assert _worst_px(out.calibration.points, truth) < 9
    assert set(out.calibration.points) == set(marks) and out.floor >= 0.4


def test_neighbour_line_is_review():
    """One mark put on the next line along (a person's slip): the court the paint settles on moves it
    past T, so the person is asked about it."""
    truth = _truth()
    marks = _marks(truth, 5)
    marks["left_attack_near"] = truth["center_near"]
    out = assist.assist(_cal(marks), _evidence())
    assert out.mode == "review" and "left_attack_near" in out.moved and all(type(k) is str for k in out.moved)
    assert out.calibration.points == _cal(marks).points


def test_no_paint_keeps_marks():
    marks = _marks(_truth(), 10)
    out = assist.assist(_cal(marks), _evidence(paint=False))
    assert out.mode == "marks" and out.calibration == _cal(marks)


def test_contradiction_is_review():
    """The aligned court holds none of the players (they stand off it): the scene contradicts it."""
    off = np.array([[-6.0 - i % 3, -3.0 + i] for i in range(12)])
    marks = _marks(_truth(), 10)
    out = assist.assist(_cal(marks), _evidence(feet=off))
    assert out.mode == "review" and out.calibration == _cal(marks)


def test_marks_contradict_flagged():
    off = np.array([[-6.0 - i % 3, -3.0 + i] for i in range(12)])
    marks = _marks(_truth(), 10)
    out = assist.assist(_cal(marks), _evidence(feet=off, paint=False))
    assert out.mode == "marks" and out.marks_contradict


def test_three_floor_marks_with_net_tops():
    truth = _truth()
    three = {k: truth[k] for k in ("left_near", "left_far", "center_near")}
    out = assist.assist(_cal({**three, "net_top_near": (0.3, 0.3), "net_top_far": (0.7, 0.3)}), _evidence())
    assert out.mode == "marks" and out.calibration.points == _cal({**three, "net_top_near": (0.3, 0.3), "net_top_far": (0.7, 0.3)}).points


def test_marks_outside_frame():
    """A landmark past the frame's edge is marked where the person guessed it (here 80 px off): it is no
    anchor, the rest align, and it comes back where the aligned court puts it."""
    theta = look_at((-4.0, -5.0, 2.4), focal_h=1.8)
    truth = _truth(theta)
    outside = [k for k, (x, y) in truth.items() if not (0 <= x <= 1 and 0 <= y <= 1)]
    assert outside and len(truth) - len(outside) >= 4
    marks = _marks(truth, 10)
    k = outside[0]
    marks[k] = (truth[k][0] + 80 / SIZE[0], truth[k][1])
    out = assist.assist(_cal(marks), _evidence(theta))
    assert out.mode == "aligned" and k not in out.moved
    assert _worst_px(out.calibration.points, truth) < 9


def test_no_evidence_is_marks():
    marks = _marks(_truth(), 10)
    out = assist.assist(_cal(marks), None)
    assert out.mode == "marks" and out.calibration == _cal(marks)


def test_anchors_off_leave_the_fit_unchanged():
    """Without anchors every solve is v1's own (the regression's 375 positions rest on this)."""
    from yp_video.court import autocal
    from yp_video.court.fit import fit_all
    ev = autocal.evidence(*_evidence())[0]
    a = fit_all(THETA, ev, "t")
    b = fit_all(THETA, ev, "t", anchors=None)
    assert [f.score for f in a] == [f.score for f in b] and all(np.array_equal(f.theta, g.theta) for f, g in zip(a, b))
    assert set(LANDMARKS) >= set(_truth())


def test_a_landmark_the_frame_cannot_hold_is_left_out():
    """A landmark the aligned court puts past OUTSIDE_FRAME (the person could only mark it at the limit) is
    left out of the aligned marks, which stay a valid calibration."""
    theta = look_at((0.0, -2.0, 2.0), focal_h=1.5)
    court = np.array([[x, y, 0.0] for x, y in LANDMARKS.values()])
    truth = dict(zip(LANDMARKS, (pinhole.project(theta, court, SIZE) / SIZE).tolist()))
    assert truth["left_near"][1] > 2.0
    marks = _marks(truth, 8)
    marks["left_near"] = (max(truth["left_near"][0], -1.0), 2.0)
    out = assist.assist(_cal(marks), _evidence(theta))
    assert out.mode == "aligned" and "left_near" not in out.calibration.points
    assert Calibration.model_validate(out.calibration.model_dump()) == out.calibration


def test_evidence_saved_at_the_rounded_width_still_aligns():
    """1366×768 is 1920.9 px wide at 1080: the court frames are kept 1921 wide, the calibration size rounds
    down. The marks are normalised, so the evidence's own size is the one to align at."""
    size = (1921, 1080)
    theta = look_at((-4.0, -5.0, 2.4), size=size)
    truth = paint.landmarks(paint.oriented(pinhole.hom_of(theta, size), size)[0], size)
    bg, boxes, scores, feet = render(theta, size)
    ev = PositionEvidence(bg, paint.floor_top(boxes, scores) * size[1], boxes, scores, feet)
    marks = _marks(truth, 10)
    out = assist.assist(Calibration(frame_size=(1366, 768), points=marks, net_height_m=2.24), ev)
    assert out.mode == "aligned"
