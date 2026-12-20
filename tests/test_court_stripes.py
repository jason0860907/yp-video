"""The eye of the court finder: a stripe found where it is, the floor found the same
way however the process was used before, and wide sample grids read like narrow ones."""

import cv2
import numpy as np

from yp_video.court import stripes


def test_search_finds_stripe_offset():
    bg = np.full((200, 1000, 3), (70, 115, 165), np.uint8)
    bg[:, 500:506] = 235                                   # pixel centres 500…505: the stripe's centre at 502.5
    lab = stripes.paint_map(bg, 0)
    xy = np.array([[499.5, 60.0], [499.5, 100.0], [499.5, 140.0]])
    nrm = np.tile([1.0, 0.0], (3, 1))
    off, peak = stripes.search(lab, xy, nrm, 8, np.full(3, 5.0))
    assert np.allclose(off, 3.0, atol=0.3)
    assert (peak > stripes.MIN_STRIPE).all()


def test_floor_mask_is_deterministic():
    # a floor whose colours run on smoothly: how kmeans splits them depends on where it starts
    rng = np.random.default_rng(3)
    bg = cv2.resize(rng.integers(40, 220, (9, 16, 3), dtype=np.uint8), (1920, 1080), interpolation=cv2.INTER_CUBIC)
    xy = rng.uniform([0.05, 0.3], [0.95, 0.95], (60, 2))
    boxes = np.c_[xy[:, 0] - 0.01, xy[:, 1] - 0.1, xy[:, 0] + 0.01, xy[:, 1]]
    scores = np.full(len(boxes), 0.9)
    first = stripes.floor_mask(bg, boxes, scores)
    cv2.kmeans(rng.random((50, 3), np.float32), 4, None, (cv2.TERM_CRITERIA_MAX_ITER, 5, 0), 2, cv2.KMEANS_PP_CENTERS)
    second = stripes.floor_mask(bg, boxes, scores)
    assert first is not None and second is not None
    assert all((a == b).all() for a, b in zip(first, second))


def test_remap_wide_rows():
    rng = np.random.default_rng(0)
    lab = rng.random((300, 400, 3)).astype(np.float32)
    q = np.stack([rng.uniform(0, 399, (3, 40000)), rng.uniform(0, 299, (3, 40000))], axis=-1)
    got = stripes._remap(lab, q)
    x, y = q[..., 0].astype(np.float32), q[..., 1].astype(np.float32)
    want = np.concatenate([cv2.remap(lab, x[:, i:i + 1000], y[:, i:i + 1000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                           for i in range(0, 40000, 1000)], axis=1)
    assert got.shape == (3, 40000, 3)
    assert np.array_equal(got, want)
