"""The 48 frames tracking keeps for the court: picked evenly over the frames it decodes, kept
at height 1080 beside the tracklets, and handed out only for the frames asked for."""

import cv2
import numpy as np

from yp_video.person.seg_batch import span_frames
from yp_video.tracklets import store
from yp_video.tracklets.tracking import court_frame_picks


def _decoded(spans, stride):
    return [f for _, f0, f1 in spans for f in range(f0, f1 + 1, stride)]


def test_picks_even_over_decoded_frames():
    spans = [(1, 0, 99), (2, 200, 299), (3, 1000, 1399)]
    decoded = _decoded(spans, 2)
    picks = court_frame_picks(spans, 2)
    assert len(picks) == 48 and picks == sorted(set(picks)) and set(picks) <= set(decoded)
    assert picks[0] == decoded[0] and picks[-1] == decoded[-1]
    gaps = np.diff([decoded.index(p) for p in picks])
    assert gaps.max() - gaps.min() <= 1


def test_picks_fewer_than_48():
    assert court_frame_picks([(1, 0, 19)], 1) == list(range(20))


def test_save_load_roundtrip_height_1080(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "TRACKS_DIR", tmp_path)
    yy, xx = np.mgrid[0:2160, 0:3840]
    image = np.dstack([(xx // 15) % 256, (yy // 9) % 256, ((xx + yy) // 24) % 256]).astype(np.uint8)
    store.save_court_frames("v", [(30, 1.0, image), (60, 2.0, image[:, ::-1])])
    loaded = store.load_court_frames("v")
    assert [(f, t) for f, t, _ in loaded] == [(30, 1.0), (60, 2.0)]
    assert loaded[0][2].shape == (1080, 1920, 3)
    small = cv2.resize(image, (1920, 1080), interpolation=cv2.INTER_AREA)
    assert np.abs(loaded[0][2].astype(int) - small).mean() < 3
    assert store.load_court_frames("missing") == []


class _Cap:
    """cv2.VideoCapture over in-memory frames: grab/retrieve/set/get as span_frames uses them."""

    def __init__(self, n, size=(320, 180)):
        self.frames = [np.full((size[1], size[0], 3), i, np.uint8) for i in range(n)]
        self.pos = 0

    def set(self, prop, value):
        self.pos = int(value)

    def grab(self):
        self.pos += 1
        return self.pos <= len(self.frames)

    def retrieve(self):
        return True, self.frames[self.pos - 1]

    def get(self, prop):
        return (self.pos - 1) * 1000 / 30


def test_span_frames_hands_out_kept_images_only():
    with span_frames(_Cap(40), [(1, 0, 39)], stride=2, resolution=32, name="t", keep=frozenset({4, 10})) as items:
        got = list(items)
    kept = {p.frame: p.image for p in got if p.image is not None}
    assert sorted(kept) == [4, 10] and kept[4].shape == (180, 320, 3) and int(kept[10][0, 0, 0]) == 10


def test_court_frames_that_fail_to_save_cost_the_court_only(tmp_path, monkeypatch, caplog):
    """A kept frame that cannot be written leaves no court frames (not last tracking's), and tracking goes on."""
    import logging

    from yp_video.tracklets import tracking
    monkeypatch.setattr(store, "TRACKS_DIR", tmp_path)
    image = np.zeros((1080, 1920, 3), np.uint8)
    store.save_court_frames("v", [(30, 1.0, image)])

    def full(*args):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(tracking, "save_court_frames", full)
    with caplog.at_level(logging.ERROR):
        tracking.keep_court_frames("v", [(60, 2.0, image)])
    assert store.load_court_frames("v") == [] and "court frames" in caplog.text
