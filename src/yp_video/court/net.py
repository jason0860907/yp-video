"""The court model's samples, and the net as a measured object.

Real nets sit anywhere from ~2.1 to 2.45 m (recreational nets, sag); a few cm off is
several px off. So the net height h is scanned for the height where the top tape
(z = h) and the bottom tape (z = h − 1 m, the mesh is 1 m tall) sit on stripes; the
1 m between them is a known length.

A post is a vertical structure standing on the floor on the centre line's extension,
outside a sideline, reaching up to the tape. Nothing about its colour is assumed for the
straight ones: the image's near-vertical segments are joined along their line, and one
counts as a post when, under the camera, it is aligned with the true vertical there, its
line crosses the centre line's extension 0.15–1.6 m outside a sideline, its lower end
sits on that crossing (the foot), and it reaches the tape but not far above it. The
foot is on the floor (z = 0), so unlike the tape its height is known. Padded posts
bulge, so LSD misses their edges: they are found as tall even-width blobs of one
saturated colour (post_blobs).
"""

from __future__ import annotations

import cv2
import numpy as np

from yp_video.court.geometry import COURT_LENGTH, COURT_WIDTH, LINES
from yp_video.court.pinhole import K, depth, hom_of, normals, plausible_camera, project
from yp_video.court.stripes import MIN_STRIPE, search

#: Court samples per metre along a line.
PER_M = 4
#: Painted lines are 5 cm wide; the net's top tape 7 cm.
PAINT_M, TAPE_M = 0.05, 0.07
#: A sample has paint under it when the stripe found lies within this (px).
HIT_PX = 3.0
#: Line id of the top tape; NL + 1 the bottom tape.
NL = len(LINES)
MESH_M = 1.0
H_COARSE = np.round(np.arange(2.00, 2.501, 0.02), 3)

SIDES = ((-1.6, -0.15), (9.15, 10.6))      # where a post may stand (m, along y)
ALIGN_DEG = 8.0                             # segment vs the camera's vertical there
CHAIN_PX = 5.0                              # a piece continues the last one's line
POST_HUES = ((95, 130), (0, 10), (170, 180), (15, 35), (35, 95))   # OpenCV hue bands a post's padding may take
POST_BLOBS, POST_STARTS = 8, 40


def floor_samples() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Court points along each painted line (z = 0), each point's line direction in court space, its line id."""
    pts, dirs, ids = [], [], []
    for k, (x0, y0, x1, y1) in enumerate(LINES):
        n = int(max(abs(x1 - x0), abs(y1 - y0)) * PER_M) + 1
        t = np.linspace(0, 1, n)
        pts.append(np.c_[x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, np.zeros(n)])
        d = np.array([x1 - x0, y1 - y0, 0.0])
        dirs.append(np.tile(d / np.linalg.norm(d), (n, 1)))
        ids += [k] * n
    return np.vstack(pts), np.vstack(dirs), np.array(ids)


def tape_samples(h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two tapes' samples at net height h (top z = h, bottom z = h − 1 m)."""
    y = np.linspace(-0.3, COURT_WIDTH + 0.3, int(COURT_WIDTH * PER_M) + 3)
    pts = np.vstack([np.c_[np.full_like(y, COURT_LENGTH / 2), y, np.full_like(y, z)] for z in (h, h - MESH_M)])
    return pts, np.tile([0, 1.0, 0], (len(pts), 1)), np.repeat([NL, NL + 1], len(y))


def samples(h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Floor paint and both tapes at net height h."""
    pts, dirs, ids = floor_samples()
    tp, td, ti = tape_samples(h)
    return np.vstack([pts, tp]), np.vstack([dirs, td]), np.r_[ids, ti]


def visible(theta, pts, ids, size, top, floor) -> tuple[np.ndarray, np.ndarray]:
    """Image points and which are in view: in front, inside the frame; floor paint below ``top``
    (the floor ends at the highest feet) and on the ``floor`` mask when there is one."""
    w, hgt = size
    xy = project(theta, pts, size)
    tape = ids >= NL
    ok = (depth(theta, pts) > 0.5) & (xy[:, 0] > 2) & (xy[:, 0] < w - 3) & (xy[:, 1] > 2) & (xy[:, 1] < hgt - 3)
    ok &= (xy[:, 1] > top) | tape
    if floor is not None:
        x = np.clip(xy[:, 0].astype(int), 0, w - 1)
        y = np.clip(xy[:, 1].astype(int), 0, hgt - 1)
        ok &= floor[y, x] | tape
    return xy, ok


def widths(theta, pts, dirs, ids, size) -> np.ndarray:
    """How far either side of each sample the floor lies (px): half the paint's (or tape's) projected width, plus 2."""
    cn = np.c_[-dirs[:, 1], dirs[:, 0], np.zeros(len(dirs))]
    tape = ids >= NL
    cn[tape] = [0, 0, 1.0]
    m = np.where(tape, TAPE_M, PAINT_M)[:, None]
    w = np.linalg.norm(project(theta, pts + m * cn, size) - project(theta, pts, size), axis=1)
    return np.clip(0.5 * w + 2.0, 2.5, 12.0)


def net_hit(per: dict) -> float:
    """The top tape is always there and white; the bottom one often is a dark cable: a bonus only."""
    return (per.get(NL, 0.0) + 0.5 * per.get(NL + 1, 0.0)) / 1.5


def best_h(theta, lab, size, top, grid, floor) -> float:
    """The net height in grid whose tapes sit best on stripes (the first, on a tie). Only the tapes
    move with h, so the floor's samples are looked at once (for the "≥ 8 samples in view" rule)."""
    fp, _, fi = floor_samples()
    n_floor = int(visible(theta, fp, fi, size, top, floor)[1].sum())

    def score(h):
        pts, dirs, ids = tape_samples(h)
        xy, ok = visible(theta, pts, ids, size, top, floor)
        if n_floor + ok.sum() < 8 or not ok.any():
            return 0.0
        off, s = search(lab, xy[ok], normals(theta, pts, dirs, size)[ok], 6, widths(theta, pts, dirs, ids, size)[ok])
        hit = (np.abs(off) <= HIT_PX) & (s > MIN_STRIPE)
        return net_hit({int(k): float(hit[ids[ok] == k].mean()) for k in np.unique(ids[ok])})
    return max(grid, key=score)


def net_contig(theta, lab, size, top, h, seen=0.10) -> float | None:
    """The top tape's continuity: the share of its samples that hit paint in runs of >= 4 neighbours
    (a tape is one line; a court whose tape lands on trees or a fence hits in scattered spots).
    None when the tape is out of view or short (< ``seen`` of the width)."""
    ys = np.linspace(0, 9, 37)
    P = np.c_[np.full_like(ys, 9.0), ys, np.full_like(ys, h)]
    xy = project(theta, P, size)
    ok = (depth(theta, P) > 0.5) & (xy[:, 0] > 2) & (xy[:, 0] < size[0] - 3) & (xy[:, 1] > 2) & (xy[:, 1] < size[1] - 3)
    if ok.sum() < 4 or np.linalg.norm(xy[ok][-1] - xy[ok][0]) < seen * size[0]:
        return None
    D = np.tile([0, 1.0, 0], (len(ys), 1))
    wid = np.clip(0.5 * np.linalg.norm(project(theta, P + [0, 0, 0.07], size) - xy, axis=1) + 2, 2.5, 12)
    off, s = search(lab, xy[ok], normals(theta, P, D, size)[ok], 6, wid[ok])
    hit = (np.abs(off) <= HIT_PX) & (s > MIN_STRIPE)
    run = np.zeros(len(hit), bool)
    i = 0
    while i < len(hit):
        j = i
        while j < len(hit) and hit[j]:
            j += 1
        run[i:j] = j - i >= 4
        i = j + 1
    return float(run.mean())


def vertical_segments(bg: np.ndarray) -> np.ndarray:
    """Near-vertical LSD segments (within 25°, longer than 2 % of the height), each ordered top → bottom."""
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    segs = cv2.createLineSegmentDetector().detect(gray)[0]
    if segs is None:
        return np.empty((0, 4))
    segs = segs.reshape(-1, 4).astype(np.float64)
    d = segs[:, 2:] - segs[:, :2]
    keep = (np.abs(d[:, 0]) < np.tan(np.deg2rad(25)) * np.abs(d[:, 1])) & (np.hypot(*d.T) > 0.02 * bg.shape[0])
    segs = segs[keep]
    flip = segs[:, 1] > segs[:, 3]
    segs[flip] = segs[flip][:, [2, 3, 0, 1]]
    return segs


def post_blobs(bg: np.ndarray) -> np.ndarray:
    """Padded posts: tall, straight, even-width blobs of one saturated colour, as segments ordered
    top → bottom (their axis) with their width: (N, 5). Wall corners and door frames are not one
    saturated colour."""
    H, _ = bg.shape[:2]
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    sat = (hsv[..., 1] > 90) & (hsv[..., 2] > 40)
    out = []
    for lo, hi in POST_HUES:
        m = (sat & (hsv[..., 0] >= lo) & (hsv[..., 0] < hi)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        for k in range(1, n):
            x, y, w, h, a = st[k]
            if h < 0.08 * H or h < 2.5 * w or a < 0.5 * w * h:
                continue
            ys, xs = np.nonzero(lab[y:y + h, x:x + w] == k)
            A = np.polyfit(ys, xs, 1)
            if abs(A[0]) > np.tan(np.deg2rad(25)):
                continue
            wid = np.array([np.ptp(xs[ys == r]) + 1 for r in np.unique(ys)])
            if np.std(wid) > 0.35 * np.median(wid) + 2:
                continue
            out.append((x + np.polyval(A, 0), y, x + np.polyval(A, h - 1), y + h - 1, float(np.median(wid))))
    return np.array(out).reshape(-1, 5)


def post_starts(blobs: np.ndarray, size: tuple[int, int]) -> list[np.ndarray]:
    """Cameras that put two of the blobs on the two posts: feet on the floor on the centre line's
    extension 1 m outside each sideline, tops at a post's height (2.0 or 2.4 m), for a grid of focal
    lengths: the POST_STARTS that fit best, among the tallest POST_BLOBS blobs."""
    W, H = size
    out = []
    blobs = blobs[np.argsort(blobs[:, 1] - blobs[:, 3])[:POST_BLOBS]]
    for a in blobs:
        for b in blobs:
            if b[2] - a[2] < 0.08 * W:
                continue
            img = np.array([[a[2], a[3]], [a[0], a[1]], [b[2], b[3]], [b[0], b[1]]], np.float64)
            for ya, yb in ((-1.0, 10.0), (10.0, -1.0)):
                for hp in (2.0, 2.4):
                    obj = np.array([[9, ya, 0], [9, ya, hp], [9, yb, 0], [9, yb, hp]], np.float64)
                    best = []
                    for fr in np.geomspace(0.5, 3.0, 12):
                        f = fr * H
                        ok, rv, tv = cv2.solvePnP(obj, img, K(f, size), None, flags=cv2.SOLVEPNP_IPPE)
                        if not ok:
                            continue
                        th = np.r_[np.log(f), rv.ravel(), tv.ravel()]
                        if plausible_camera(th) and (depth(th, obj) > 0).all():
                            best.append((float(np.abs(project(th, obj, size) - img).max()), th))
                    out += [b for b in best if b[0] < 0.02 * H]
    out.sort(key=lambda x: x[0])
    return [t for _, t in out[:POST_STARTS]]


def homline(a, b) -> np.ndarray:
    """The image line through points a and b, normalised (unit normal)."""
    line = np.cross([*a, 1.0], [*b, 1.0])
    return line / np.linalg.norm(line[:2])


def centre_line(theta, size) -> np.ndarray:
    """The centre line (x = 9) extended past both sidelines, as an image line."""
    return homline(*project(theta, np.array([[9, -3, 0], [9, 12, 0.0]]), size))


def posts(theta, segs, size, h, tol, floor) -> list[tuple]:
    """Per side, the best post under camera theta: (side, foot_img, gap_px, top_img, yp)."""
    found = []
    if len(segs) == 0:
        return found
    L0 = centre_line(theta, size)
    Hinv = np.linalg.inv(hom_of(theta, size))
    u = segs[:, 2:] - segs[:, :2]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    lines = np.cross(np.c_[segs[:, :2], np.ones(len(segs))], np.c_[segs[:, 2:], np.ones(len(segs))])
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    X = np.cross(lines, L0)                          # each segment's line ∩ centre line
    ok = np.abs(X[:, 2]) > 1e-9
    X = X[:, :2] / np.where(ok, X[:, 2], 1)[:, None]
    g = np.c_[X, np.ones(len(X))] @ Hinv.T
    yp = g[:, 1] / g[:, 2]
    for side, (lo, hi) in enumerate(SIDES):
        best = None
        for i in np.flatnonzero(ok & (yp > lo) & (yp < hi)):
            f0, f1, ftape = project(theta, np.array([[9, yp[i], 0.0], [9, yp[i], 1.0], [9, yp[i], h]]), size)
            v = (f0 - f1) / np.linalg.norm(f0 - f1)          # image direction of "down" at the foot
            if abs(u[i] @ v) < np.cos(np.deg2rad(ALIGN_DEG)):
                continue
            gap = float((X[i] - segs[i, 2:]) @ v)           # > 0: the piece stops above the foot
            if abs(gap) > tol:
                continue
            # climb: chain the pieces that continue this one upward (each on the last one's line)
            cur, top_pt, post_len = i, segs[i, :2], np.linalg.norm(f0 - ftape)
            for _ in range(30):
                n = lines[cur]
                bot = segs[:, 2:]
                nxt = (np.abs(bot @ n[:2] + n[2]) < CHAIN_PX) & (np.abs(u @ u[cur]) > np.cos(np.deg2rad(6)))
                rise = (top_pt - bot) @ v                    # bottom of the next piece, above (−) or below top_pt
                nxt &= (rise < 0.3 * post_len) & (rise > -0.5 * post_len) & ((top_pt - segs[:, :2]) @ v > 4)
                if not nxt.any():
                    break
                cur = int(np.argmin(np.where(nxt, segs[:, :2] @ v, np.inf)))   # the one reaching highest
                top_pt = segs[cur, :2]
            if (top_pt - X[i]) @ v > (ftape - f0) @ v + 0.15 * post_len:   # must reach the tape
                continue
            if floor is not None:                                           # a post rises off the floor; paint on it does not
                tx, ty = np.clip(top_pt.astype(int), 0, [floor.shape[1] - 1, floor.shape[0] - 1])
                if floor[ty, tx]:
                    continue
            if best is None or abs(gap) < abs(best[2]):
                best = (side, segs[i, 2:].copy(), gap, top_pt.copy(), float(yp[i]))
        if best:
            found.append(best)
    return found
