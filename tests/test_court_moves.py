"""Camera positions within a video: frames split where the view moves, a return to an earlier
view rejoins it, and a court carried from one position to another follows the view."""

import cv2
import numpy as np

from yp_video.court import moves

W, H = 960, 540


def _scene(seed=0, size=(1400, 900)):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (size[1] // 12, size[0] // 12, 3), dtype=np.uint8)
    return cv2.GaussianBlur(cv2.resize(small, size, interpolation=cv2.INTER_NEAREST), (0, 0), 1.0)


SCENE = _scene()


def _view(dx, dy=0):
    return SCENE[100 + dy:100 + dy + H, 100 + dx:100 + dx + W].copy()


def test_two_positions_split():
    labels, kept = moves.positions([_view(0)] * 30 + [_view(120)] * 18)
    assert labels == [0] * 30 + [1] * 18 and kept == [0, 1]


def test_return_rejoins():
    labels, kept = moves.positions([_view(0)] * 10 + [_view(120)] * 10 + [_view(0)] * 10)
    assert labels == [0] * 10 + [1] * 10 + [0] * 10 and kept == [0, 1]


def test_no_kept_position_when_every_frame_moves():
    labels, kept = moves.positions([_view(25 * i) for i in range(12)])
    assert len(set(labels)) == 12 and kept == []


def test_carry_follows_shift():
    court = np.array([[40.0, 2.0, 300.0], [-3.0, -20.0, 400.0], [0.0, 0.004, 1.0]])
    carried = moves.carry(court, _view(0), _view(60, 20))
    want = np.array([[1, 0, -60.0], [0, 1, -20.0], [0, 0, 1]]) @ court
    p = np.array([[0, 0], [18, 0], [18, 9], [0, 9]], np.float64).reshape(-1, 1, 2)
    assert np.abs(cv2.perspectiveTransform(p, carried) - cv2.perspectiveTransform(p, want)).max() < 1.0


def test_spans_give_dropped_samples_to_previous():
    labels = [0] * 10 + [1, 2] + [3] * 10
    assert moves.spans(labels, [0, 3], [float(t) for t in range(22)]) == [(0.0, 0), (11.5, 1)]


def test_spans_return_to_a_position():
    labels = [0] * 5 + [1] * 5 + [0] * 5
    assert moves.spans(labels, [0, 1], [float(t) for t in range(15)]) == [(0.0, 0), (4.5, 1), (9.5, 0)]


def test_spans_samples_before_the_first_position_go_to_the_next():
    labels = [5] + [0] * 6 + [1] * 4
    assert moves.spans(labels, [0, 1], [float(t) for t in range(11)]) == [(0.0, 0), (6.5, 1)]


def test_shift_corners_follow_frame_size():
    portrait = cv2.resize(SCENE, (1080, 1920))[:, :, :]
    zoom = cv2.warpAffine(portrait, cv2.getRotationMatrix2D((540, 960), 0, 1.02), (1080, 1920))
    s = moves.shift(moves.features(portrait), moves.features(zoom), (1080, 1920))
    assert abs(s - 0.02 * np.hypot(540, 960)) < 3     # landscape corners would read ≈ 34 px
