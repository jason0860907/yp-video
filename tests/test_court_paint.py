"""The paint homography refinement: a hypothesis that is no court is refused, never raised on."""

import numpy as np

from yp_video.court import paint

W, H = 1920, 1080


def test_refine_degenerate_hypothesis_returns_none():
    """A hypothesis with no inverse (four corners on one line) is not a court: no
    refinement, and no LinAlgError out of the fit."""
    singular = np.zeros((3, 3))
    singular[2, 2] = 1.0
    segs = np.array([[100.0, 900, 1800, 880], [300, 500, 1600, 520], [500, 1000, 700, 400]])
    assert paint.refine(singular, segs, (W, H)) is None
