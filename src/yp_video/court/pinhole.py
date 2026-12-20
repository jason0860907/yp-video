"""The pinhole camera the court finder reasons with.

theta = (log f, rvec, tvec), or with (ppx, ppy) after it: the principal point
moved from the frame centre by those fractions of the width and height. Court
coordinates are metres (geometry.py), the image is pixels of a ``size`` =
(width, height) frame.
"""

from __future__ import annotations

import cv2
import numpy as np

from yp_video.court import paint
from yp_video.court.geometry import COURT_LENGTH, COURT_WIDTH, LANDMARKS

#: A camera is plausible this high above the floor (m) and this near the court's centre (m, on the floor).
CAMERA_Z = (0.3, 12.0)
CAMERA_REACH = 40.0


def K(f: float, size: tuple[int, int], pp=(0.0, 0.0)) -> np.ndarray:
    """Intrinsics: focal f (px), principal point at the frame centre moved by pp (fractions of width, height)."""
    w, h = size
    return np.array([[f, 0, w / 2 + pp[0] * w], [0, f, h / 2 + pp[1] * h], [0, 0, 1.0]])


def intrinsics(theta: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return K(np.exp(theta[0]), size, theta[7:9] if len(theta) > 7 else (0.0, 0.0))


def project(theta: np.ndarray, pts3: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    p, _ = cv2.projectPoints(np.asarray(pts3, np.float64), theta[1:4], theta[4:7], intrinsics(theta, size), None)
    return p.reshape(-1, 2)


def project_jac(theta: np.ndarray, pts3: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The image points and their Jacobian (2N × len(theta): rows x0, y0, x1, …; columns in theta's order)."""
    p, j = cv2.projectPoints(np.asarray(pts3, np.float64), theta[1:4], theta[4:7], intrinsics(theta, size), None)
    f = np.exp(theta[0])
    cols = [f * (j[:, 6] + j[:, 7]), j[:, 0:3], j[:, 3:6]]
    if len(theta) > 7:
        cols += [size[0] * j[:, 8], size[1] * j[:, 9]]
    return p.reshape(-1, 2), np.column_stack(cols)


def depth(theta: np.ndarray, pts3: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(theta[1:4])
    return (np.asarray(pts3, np.float64) @ R.T + theta[4:7])[:, 2]


def hom_of(theta: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The court-floor (z = 0) → image homography of camera theta, scaled to H[2, 2] = 1."""
    R, _ = cv2.Rodrigues(theta[1:4])
    H = intrinsics(theta, size) @ np.c_[R[:, 0], R[:, 1], theta[4:7]]
    return H / H[2, 2]


def center(theta: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(theta[1:4])
    return -R.T @ theta[4:7]


def cam_from_hom(hom: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """(log f, rvec, tvec) of the pinhole that sees the court as ``hom`` does, camera above the
    floor, the court laid out as geometry names it (paint._oriented); None when none does."""
    o = paint._oriented(hom, size)
    if o is None:
        return None
    hom_o, c = o
    f = c.focal * size[1]
    court = np.array(list(LANDMARKS.values()), np.float64)
    img = cv2.perspectiveTransform(court.reshape(-1, 1, 2), hom_o).reshape(-1, 2)
    ok, rv, tv = cv2.solvePnP(np.c_[court, np.zeros(len(court))], img, K(f, size), None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    return np.r_[np.log(f), rv.ravel(), tv.ravel()]


def plausible_camera(theta: np.ndarray) -> bool:
    c = center(theta)
    return CAMERA_Z[0] < c[2] < CAMERA_Z[1] and np.linalg.norm(c[:2] - [COURT_LENGTH / 2, COURT_WIDTH / 2]) < CAMERA_REACH


def normals(theta: np.ndarray, pts: np.ndarray, dirs: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Unit image normal of each court line at each sample (``dirs``: the line's court direction)."""
    a = project(theta, pts, size)
    t = project(theta, pts + 0.05 * dirs, size) - a
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.c_[-t[:, 1], t[:, 0]]
