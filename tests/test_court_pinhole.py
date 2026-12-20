"""The pinhole camera the court finder reasons with: its analytic Jacobian is the
finite-difference one, and a court homography gives back the camera that made it."""

import numpy as np

from fixtures.court_scene import look_at
from yp_video.court import pinhole

SIZE = (1920, 1080)


def test_jacobian_matches_finite_difference():
    theta = np.r_[look_at((-4.0, -6.0, 2.2)), 0.03, -0.02]
    pts = np.array([[0, 0, 0], [18, 0, 0], [18, 9, 0], [0, 9, 0], [9, 4.5, 2.24], [6, 3, 0.0]], float)
    xy, jac = pinhole.project_jac(theta, pts, SIZE)
    assert np.allclose(xy, pinhole.project(theta, pts, SIZE))
    num = np.zeros_like(jac)
    for k in range(len(theta)):
        e = np.zeros(len(theta))
        e[k] = 1e-6 * max(1.0, abs(theta[k]))
        num[:, k] = (pinhole.project(theta + e, pts, SIZE) - pinhole.project(theta - e, pts, SIZE)).ravel() / (2 * e[k])
    assert np.abs(jac - num).max() / np.abs(num).max() < 1e-4


def test_hom_roundtrip():
    theta = look_at((9.0, -11.0, 2.5))
    back = pinhole.cam_from_hom(pinhole.hom_of(theta, SIZE), SIZE)
    corners = np.array([[0, 0, 0], [18, 0, 0], [18, 9, 0], [0, 9, 0]], float)
    assert back is not None
    assert np.abs(pinhole.project(back, corners, SIZE) - pinhole.project(theta, corners, SIZE)).max() < 0.5


def test_camera_inside_the_floor_is_not_plausible():
    assert pinhole.plausible_camera(look_at((9.0, -11.0, 2.5)))
    assert not pinhole.plausible_camera(look_at((9.0, -11.0, 0.1)))
    assert not pinhole.plausible_camera(look_at((9.0, -60.0, 2.5)))


def test_normals_are_unit_and_across_the_line():
    theta = look_at((9.0, -11.0, 2.5))
    pts = np.array([[0, 0, 0], [9, 0, 0.0]])
    dirs = np.tile([1.0, 0, 0], (2, 1))
    n = pinhole.normals(theta, pts, dirs, SIZE)
    along = pinhole.project(theta, pts + 0.05 * dirs, SIZE) - pinhole.project(theta, pts, SIZE)
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    assert np.allclose((n * along).sum(axis=1), 0, atol=1e-9)
