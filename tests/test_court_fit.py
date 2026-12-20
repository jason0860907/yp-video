"""The refinement: a camera started 15 px off slides back onto the paint, and the floor-only
refinement does not follow a net drawn in the wrong place."""

import numpy as np

from fixtures.court_scene import look_at, render
from yp_video.court import fit, net, paint, pinhole, stripes

SIZE = (1920, 1080)
THETA = look_at((-4.0, -5.0, 2.4))


def _evidence(**kw):
    bg, boxes, scores, feet = render(THETA, **kw)
    top = paint.floor_top(boxes, scores) * SIZE[1]
    segs = np.r_[net.vertical_segments(bg), net.post_blobs(bg)[:, :4]]
    return fit.Evidence(stripes.paint_map(bg, top), segs, SIZE, top, None, boxes, scores, feet)


def _gap(theta, other=THETA, q=90):
    """How far the court's floor lines in view lie from ``other``'s (px, percentile q over the samples)."""
    P = net.floor_samples()[0]
    a, b = pinhole.project(other, P, SIZE), pinhole.project(theta, P, SIZE)
    v = (a[:, 0] > 0) & (a[:, 0] < SIZE[0]) & (a[:, 1] > 460) & (a[:, 1] < SIZE[1])
    return np.percentile(np.linalg.norm(a[v] - b[v], axis=1), q)


def _start():
    """THETA moved so the court lands ≈ 15 px off."""
    start = THETA + np.r_[0.0, 0.004, -0.006, 0.003, 0.08, -0.05, 0.06]
    assert 10 < _gap(start) < 25
    return start


# Where two lines meet, the stripe search of one is pulled by the other (1–3 px): the refinement
# settles a few px from the drawn court even when started on it. A court > 20 px off is a wrong one.
def test_refine_snaps_back_from_15px():
    th = fit.refine(_start(), _evidence(), 2.24, fit.RADII)
    assert th is not None and _gap(th) < 6 and _gap(th, q=50) < 3


def test_floor_only_ignores_net():
    right = fit.refine(_start(), _evidence(), 2.24, fit.RADII, floor_only=True)
    wrong = fit.refine(_start(), _evidence(tape_offset=0.4, posts=False), 2.24, fit.RADII, floor_only=True)
    assert _gap(right) < 8
    assert _gap(wrong, right, q=100) < 0.5


def test_fit_all_keeps_every_start_and_finds_the_net():
    fits = fit.fit_all(_start(), _evidence(), "test")
    assert {f.info["stage"] for f in fits} >= {"as is", "joint", "floor", "floor+joint"}
    best = max(fits, key=lambda f: f.score)
    assert _gap(best.theta) < 7
    assert len(best.info["posts"]) == 2
