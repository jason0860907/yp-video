"""A synthetic court scene for the court-finder tests: a camera placed by hand, and the
background a tripod phone would see from it — floor, the seven painted lines, the net's top
and bottom tapes, padded posts — with players' boxes and ground points on the court."""

import cv2
import numpy as np

from yp_video.court.geometry import LINES

FLOOR_BGR = (70, 115, 165)
WALL_BGR = (95, 95, 90)
PAINT_BGR = (235, 235, 235)
POST_BGR = (200, 90, 20)


def look_at(center, target=(9.0, 4.5, 0.0), focal_h=1.1, size=(1920, 1080)) -> np.ndarray:
    """theta = (log f, rvec, tvec) of a pinhole at ``center`` (court metres) looking at ``target``."""
    c, t = np.asarray(center, float), np.asarray(target, float)
    z = (t - c) / np.linalg.norm(t - c)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    rot = np.vstack([x, np.cross(z, x), z])
    rv, _ = cv2.Rodrigues(rot)
    return np.r_[np.log(focal_h * size[1]), rv.ravel(), -rot @ c]


def _k(theta, size):
    w, h = size
    pp = theta[7:9] if len(theta) > 7 else (0.0, 0.0)
    f = np.exp(theta[0])
    return np.array([[f, 0, w / 2 + pp[0] * w], [0, f, h / 2 + pp[1] * h], [0, 0, 1.0]])


def _image(theta, pts, size):
    """Image points of ``pts`` and whether each lies in front of the camera."""
    pts = np.asarray(pts, float)
    rot, _ = cv2.Rodrigues(np.asarray(theta[1:4], float))
    depth = (pts @ rot.T + theta[4:7])[:, 2]
    xy, _ = cv2.projectPoints(pts, theta[1:4], theta[4:7], _k(theta, size), None)
    return xy.reshape(-1, 2), depth > 0.3


def _polyline(img, theta, a, b, size, colour, thickness, n=400):
    t = np.linspace(0, 1, n)[:, None]
    xy, front = _image(theta, np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t, size)
    run = []
    for p, ok in zip(xy, front):
        if ok and np.all(np.abs(p) < 1e5):
            run.append(p)
        elif run:
            cv2.polylines(img, [np.int32(np.round(np.array(run) * 16))], False, colour, thickness, cv2.LINE_AA, shift=4)
            run = []
    if run:
        cv2.polylines(img, [np.int32(np.round(np.array(run) * 16))], False, colour, thickness, cv2.LINE_AA, shift=4)


_TEXTURE = np.random.default_rng(7).integers(40, 230, (64, 256, 3)).astype(np.uint8)


def _wall(theta, size, rows):
    """The wall above row ``rows``: a pattern fixed to the viewing direction (azimuth, elevation), so a
    camera turning on its tripod sees it move as a real wall does."""
    w, _ = size
    rot, _ = cv2.Rodrigues(np.asarray(theta[1:4], float))
    v, u = np.mgrid[0:rows, 0:w].astype(np.float64)
    ray = np.linalg.inv(_k(theta, size)) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    d = rot.T @ ray
    az = np.arctan2(d[1], d[0])
    el = np.arctan2(d[2], np.hypot(d[0], d[1]))
    i = (np.floor(el / 0.03) % 64).astype(int)
    j = (np.floor(az / 0.03) % 256).astype(int)
    return _TEXTURE[i, j].reshape(rows, w, 3)


def render(theta, size=(1920, 1080), net_h=2.24, feet=None, posts=True, paint=True, tape_offset=0.0, wall_texture=False):
    """(background BGR, boxes (N,4) normalised, scores (N,), ground points (N,2) normalised).
    ``feet``: court (x, y) metres where players stand (default: six each side). ``tape_offset``:
    the tapes drawn this far (m, up) from ``net_h`` — a net the finder must not trust. ``wall_texture``:
    a patterned wall (camera positions are told apart by the walls)."""
    w, h = size
    img = np.full((h, w, 3), FLOOR_BGR, np.uint8)
    horizon, _ = _image(theta, [[9 - 200, 4.5, 0], [9 + 200, 4.5, 0], [9, 4.5 - 200, 0], [9, 4.5 + 200, 0]], size)
    wall = int(np.clip(horizon[:, 1].max() + 0.06 * h, 0, h))
    img[:wall] = _wall(theta, size, wall) if wall_texture else WALL_BGR
    if paint:
        for x0, y0, x1, y1 in LINES:
            _polyline(img, theta, (x0, y0, 0), (x1, y1, 0), size, PAINT_BGR, 4)
    top_h = net_h + tape_offset
    _polyline(img, theta, (9, -0.5, top_h), (9, 9.5, top_h), size, PAINT_BGR, 5)
    _polyline(img, theta, (9, -0.5, top_h - 1), (9, 9.5, top_h - 1), size, (215, 215, 215), 3)
    if posts:
        for y in (-1.0, 10.0):                     # a flat-ended upright 16 cm thick, foot on the floor
            quad, _ = _image(theta, [(9, y - 0.08, 0), (9, y + 0.08, 0), (9, y + 0.08, top_h + 0.1), (9, y - 0.08, top_h + 0.1)], size)
            cv2.fillConvexPoly(img, np.int32(np.round(quad * 16)), POST_BGR, cv2.LINE_AA, shift=4)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    if feet is None:
        feet = [(x, y) for x in (3.0, 6.0, 7.5) for y in (2.0, 7.0)] + [(x, y) for x in (10.5, 12.0, 15.0) for y in (2.0, 7.0)]
    xy, _ = _image(theta, [(x, y, 0.0) for x, y in feet], size)
    boxes = np.array([[(p[0] - 20) / w, (p[1] - 120) / h, (p[0] + 20) / w, p[1] / h] for p in xy])
    return img, boxes, np.full(len(boxes), 0.9), xy / [w, h]


def video(thetas, size=(1920, 1080), **kw):
    """(frames [(frame, time, image)], tracklet records) of a video whose frame i (1 s apart, frame
    number 30 i) is seen by thetas[i]; one tracklet per player, boxes in px."""
    frames, tracks = [], {}
    for i, th in enumerate(thetas):
        bg, boxes, scores, _ = render(th, size=size, **kw)
        frames.append((i * 30, float(i), bg))
        for p, (b, s) in enumerate(zip(boxes * [*size, *size], scores)):
            t = tracks.setdefault(p, {"rally_id": 1, "track_id": p, "frames": [], "boxes": [], "scores": []})
            t["frames"].append(i * 30)
            t["boxes"].append(b.tolist())
            t["scores"].append(float(s))
    return frames, list(tracks.values())
