"""Players' ground points: one per tracked person per frame, only where the feet touch the floor."""

import numpy as np

from yp_video.court import ground

SIZE = (1920, 1080)


def _track(frames, bottoms, x=900.0, height=200.0, rally=1, track=1):
    return {"rally_id": rally, "track_id": track, "frames": list(frames), "scores": [0.9] * len(frames),
            "boxes": [[x - 30, b - height, x + 30, b] for b in bottoms]}


def test_jump_dropped():
    frames = list(range(0, 62, 2))
    bottoms = [800.0] * len(frames)
    bottoms[15] = 780.0                     # frame 30: feet 0.1 × the box's height above the floor on both sides
    xy, fr = ground.ground_points([_track(frames, bottoms)], None, SIZE)
    assert 30 not in fr.tolist() and len(fr) == len(frames) - 1
    assert np.allclose(xy[:, 1], 800 / 1080)


def test_edge_cut_dropped():
    cut = _track([0, 2], [800.0, 800.0], x=SIZE[0] - 20, track=2)
    low = _track([0, 2], [SIZE[1] - 1.0, SIZE[1] - 1.0], x=500, track=3)
    xy, fr = ground.ground_points([cut, low, _track([0, 2], [800.0, 800.0])], None, SIZE)
    assert len(fr) == 2 and np.allclose(xy[:, 0], 900 / 1920)


def test_feet_behind_someone_nearer_dropped():
    near = _track([0], [900.0], x=900, height=400, track=2)      # stands nearer, in front of the other's feet
    far = _track([0], [700.0], x=905, height=150, track=3)
    xy, fr = ground.ground_points([near, far], None, SIZE)
    assert np.allclose(xy[:, 1], [900 / 1080])


def test_mask_bottom_sets_the_ground_point():
    rec = _track([0], [800.0], x=900, height=200)
    mask = np.zeros((1, 40, 20), bool)
    mask[0, 5:30, 2:6] = True               # the silhouette ends a quarter up the box, at its left
    xy, _ = ground.ground_points([rec], {"1:1": mask}, SIZE)
    assert np.allclose(xy[0], [(870 + 4 / 20 * 60) / 1920, (600 + 30 / 40 * 200) / 1080])
