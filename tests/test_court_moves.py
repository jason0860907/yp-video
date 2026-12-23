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
    labels, kept, _ = moves.positions([_view(0)] * 30 + [_view(120)] * 18)
    assert labels == [0] * 30 + [1] * 18 and kept == [0, 1]


def test_return_rejoins():
    labels, kept, _ = moves.positions([_view(0)] * 10 + [_view(120)] * 10 + [_view(0)] * 10)
    assert labels == [0] * 10 + [1] * 10 + [0] * 10 and kept == [0, 1]


def test_no_kept_position_when_every_frame_moves():
    labels, kept, _ = moves.positions([_view(25 * i) for i in range(12)])
    assert len(set(labels)) == 12 and kept == []


def test_a_dropped_frame_near_a_kept_position_takes_its_time_only():
    # _view(30) stays with the brief _view(20) it follows, yet lies 10 px from the kept _view(40):
    # its time goes there (homes), its image does not (labels: the position's background)
    labels, kept, homes = moves.positions([_view(0)] * 10 + [_view(20)] + [_view(30)] * 2 + [_view(40)] * 12)
    assert kept == [2, 0] and labels == [0] * 10 + [1] * 3 + [2] * 12
    assert homes == [0] * 10 + [1] + [2] * 14


def _clock(views, dt=25.0):
    """(frame, time, image) of views seen dt s apart at 30 fps, as tracking samples a video."""
    return [(round(i * dt * 30), i * dt, v) for i, v in enumerate(views)]


def test_a_brief_position_the_camera_holds_is_kept():
    frames = _clock([_view(0)] * 10 + [_view(60)] * 2 + [_view(120)] * 10)
    asked = []

    def more(times):
        asked.extend(times)
        return [(round(t * 30), t, _view(60)) for t in times]

    frames, labels, kept, homes = moves.settle(frames, more)
    assert sorted(asked) == sorted(t + o for t in (250.0, 275.0) for o in moves.NEAR_S)
    assert [t for _, t, _ in frames] == sorted(t for _, t, _ in frames) and len(frames) == 30
    brief = {labels[i] for i, (_, t, _) in enumerate(frames) if 244 <= t <= 281}
    assert len(kept) == 3 and len(brief) == 1 and brief <= set(kept) and homes == labels
    # the positions it did not leave keep their frames: their backgrounds stay as they were
    assert [k for (_, t, _), k in zip(frames, labels) if t < 244] == [0] * 10
    assert [k for (_, t, _), k in zip(frames, labels) if t > 281] == [2] * 10


def test_a_brief_position_the_camera_passes_through_stays_dropped():
    frames = _clock([_view(0)] * 10 + [_view(60)] * 2 + [_view(120)] * 10)
    passing = iter(_view(60, 30 * k) for k in range(1, 9))
    frames, labels, kept, _ = moves.settle(frames, lambda times: [(round(t * 30), t, next(passing)) for t in times])
    assert len(kept) == 2 and labels[10] not in kept


def test_a_brief_position_the_camera_wobbles_around_stays_dropped():
    # a broadcast camera: around its samples the view stays within SEG_PX yet never holds still;
    # its near-identical views would vote for each other's court
    frames = _clock([_view(0)] * 10 + [_view(60)] * 2 + [_view(120)] * 10)
    wobble = iter(_view(60 + d) for d in (9, -9, 10, -10) * 2)
    out, labels, kept, _ = moves.settle(frames, lambda times: [(round(t * 30), t, next(wobble)) for t in times])
    assert out == frames and len(kept) == 2 and labels[10] not in kept


def test_a_camera_that_seldom_holds_still_is_not_looked_at_again():
    # a hand-held or broadcast camera: most samples are brief views; looking again only multiplies them
    frames = _clock([_view(0)] * 10 + [_view(60, 20 * k) for k in range(1, 13)])

    def more(times):
        raise AssertionError("asked for frames")

    out, labels, kept, _ = moves.settle(frames, more)
    assert out == frames and kept == [0]


def test_no_brief_position_asks_for_no_frames():
    frames = _clock([_view(0)] * 10 + [_view(120)] * 10)

    def more(times):
        raise AssertionError("asked for frames")

    out, labels, kept, _ = moves.settle(frames, more)
    assert out == frames and labels == [0] * 10 + [1] * 10 and kept == [0, 1]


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
