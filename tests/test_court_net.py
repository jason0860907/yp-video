"""The net as a measured object: its height scanned from the two tapes, and posts that
stand on the floor and rise off it."""

import numpy as np
import pytest

from fixtures.court_scene import look_at, render
from yp_video.court import net, paint, pinhole, stripes

SIZE = (1920, 1080)
THETA = look_at((-4.0, -5.0, 2.4))


@pytest.mark.parametrize("height", [2.24, 2.43])
def test_best_h_recovers_net_height(height):
    bg, boxes, scores, _ = render(THETA, net_h=height)
    top = paint.floor_top(boxes, scores) * SIZE[1]
    h = net.best_h(THETA, stripes.paint_map(bg, top), SIZE, top, net.H_COARSE, None)
    # every height whose tapes land within HIT_PX of the real ones hits alike, and the lowest of them
    # wins: the tape found lies within HIT_PX of the real one, not the height within one grid step
    def ends(z):
        return pinhole.project(THETA, np.array([[9, 0, z], [9, 9, z]]), SIZE)
    assert np.abs(ends(h) - ends(height)).max() <= net.HIT_PX


def test_post_must_rise_off_floor():
    bg, *_ = render(THETA)
    segs = np.r_[net.vertical_segments(bg), net.post_blobs(bg)[:, :4]]
    assert sorted(p[0] for p in net.posts(THETA, segs, SIZE, 2.24, 6.0, None)) == [0, 1]
    floor = np.ones(bg.shape[:2], bool)          # everything floor: a vertical stripe is paint lying on it
    assert net.posts(THETA, segs, SIZE, 2.24, 6.0, floor) == []
