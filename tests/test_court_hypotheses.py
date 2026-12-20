"""Where the court finder starts: the paint's line pairs, and cameras placed from the
vanishing points, each hold the true court of a synthetic view among their candidates."""

import cv2
import numpy as np

from fixtures.court_scene import look_at, render
from yp_video.court import hypotheses, paint, pinhole

SIZE = (1920, 1080)
CORNERS = np.array([[0, 0], [18, 0], [18, 9], [0, 9]], np.float64).reshape(-1, 1, 2)


def _corner_error(hom, truth):
    want = cv2.perspectiveTransform(CORNERS, truth).reshape(-1, 2)
    return min(np.abs(cv2.perspectiveTransform(CORNERS, hom @ s).reshape(-1, 2) - want).max() for s in paint.SYMMETRIES)


def _scene():
    theta = look_at((-4.0, -5.0, 2.4))
    bg, boxes, scores, _ = render(theta)
    return theta, bg, boxes, scores, paint.floor_top(boxes, scores) * SIZE[1]


def test_candidates_contain_true_court():
    theta, bg, boxes, scores, top = _scene()
    cands = hypotheses.paint_candidates(bg, top, None, None)
    truth = pinhole.hom_of(theta, SIZE)
    assert min(_corner_error(c["hom"], truth) for c in cands) < 5


def test_vp_focal_recovered():
    theta, bg, boxes, scores, top = _scene()
    truth = pinhole.hom_of(theta, SIZE)
    near = [th for split in hypotheses.vp_hypotheses(bg, top, None, None) for _, th, _ in split
            if _corner_error(pinhole.hom_of(th, SIZE), truth) < 20]
    assert near
    f = np.exp(theta[0])
    assert min(abs(np.exp(th[0]) - f) / f for th in near) < 0.03


def test_focal_from_orthogonal_vanishing_points():
    theta = look_at((-4.0, -5.0, 2.4))
    R, _ = cv2.Rodrigues(theta[1:4])
    k = pinhole.intrinsics(theta, SIZE)
    vx, vy = k @ R[:, 0], k @ R[:, 1]
    assert abs(hypotheses.focal(vx, vy, SIZE) - np.exp(theta[0])) < 1e-6 * np.exp(theta[0])


def test_batched_scores_equal_single():
    """paint.scores over many homographies is paint.score on each, bit for bit: the candidates'
    order (and so which are refined) must not move."""
    theta, bg, boxes, scores, top = _scene()
    segs = hypotheses._floor_segments(bg, top, None, None)
    distance = hypotheses._distance(segs, SIZE)
    rng = np.random.default_rng(0)
    truth = pinhole.hom_of(theta, SIZE)
    near = [truth @ np.array([[1 + a, b, c], [d, 1 + e, f], [g, k, 1]])
            for a, b, c, d, e, f, g, k in rng.normal(0, [0.02, 0.02, 0.5, 0.02, 0.02, 0.5, 0.002, 0.002], (600, 8))]
    wild = list(rng.normal(0, 1, (400, 3, 3)) * [[100, 100, 1000], [100, 100, 1000], [0.01, 0.01, 1]])
    homs = np.array(near + wild)
    want = np.array([paint.score(h, distance, top) for h in homs])
    got = paint.scores(homs, distance, top)
    assert np.isfinite(want).sum() > 300 and np.isinf(want).sum() > 100
    assert np.array_equal(got, want)
