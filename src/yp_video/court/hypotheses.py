"""Where the court finder starts: candidate courts from the floor's straight lines.

Two sources, each blind where the other sees:
- the paint's line pairs (paint.py's own hypotheses: two lines along the court, two
  across, every assignment to court lines), refined against the segments;
- cameras placed from vanishing points, with no camera-position prior. The floor paint
  runs in two world directions and the posts, pillars and door frames in a third (up);
  two orthogonal vanishing points give the focal length in closed form,
  f² = −(v₁−p)·(v₂−p), and the rotation. With f and R known, the image of a court line
  is one linear equation in the camera translation t:
    along line y = c (direction world x):   (Kᵀl)·t = −c (Kᵀl)·r_y
    across line x = c (direction world y):  (Kᵀl)·t = −c (Kᵀl)·r_x
  so any three assigned lines (two of one family, one of the other) place the camera.
  This holds for any placement: behind an end line, at the side, high up, any focal length.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from yp_video.court import paint
from yp_video.court.geometry import COURT_LENGTH, COURT_WIDTH, LINES
from yp_video.court.pinhole import K

#: Lines tried from each family (longest first).
PER_FAMILY = 6
#: Vanishing points paired, splits kept (see partitions).
CANDIDATES, PARTITIONS = 8, 5
#: Two lines this parallel and this close are one stripe's two edges (a stripe is at most 12 px wide).
SAME_DEG, SAME_PX = 1.0, 12.0
#: Focal lengths (× width) tried when the vanishing points cannot give one.
F_FALLBACK = (0.4, 0.55, 0.75, 1.0, 1.4, 2.0, 3.0)
F_RANGE = (0.2, 8.0)
#: Scoring tolerance (px): a placement from three lines and estimated vanishing points is a few px off.
TAU = 15.0
#: Hypotheses handed on per split.
KEEP = 60

_ALONG_Y = sorted({y0 for _, y0, _, y1 in LINES if y0 == y1})
_ACROSS_X = sorted({x0 for x0, _, x1, _ in LINES if x0 == x1})
_PAINT = np.concatenate([np.linspace((x0, y0), (x1, y1), int(max(abs(x1 - x0), abs(y1 - y0)) * 4) + 1) for x0, y0, x1, y1 in LINES])
_CORNERS = np.array([[0, 0], [COURT_LENGTH, 0], [COURT_LENGTH, COURT_WIDTH], [0, COURT_WIDTH]], np.float64)


def lsd(gray: np.ndarray) -> np.ndarray:
    found = cv2.createLineSegmentDetector().detect(gray)[0]
    return np.empty((0, 4)) if found is None else found.reshape(-1, 4).astype(np.float64)


def vertical_vp(gray: np.ndarray) -> np.ndarray | None:
    """The verticals' vanishing point (homogeneous) by RANSAC on near-vertical segments; None when there are too few."""
    h, _ = gray.shape
    segs = lsd(gray)
    d = segs[:, 2:] - segs[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    vert = (np.abs(d[:, 0]) < np.tan(np.deg2rad(20)) * np.abs(d[:, 1])) & (length > 0.05 * h)
    segs, d, length = segs[vert], d[vert], length[vert]
    if len(segs) < 6:
        return None
    lines = np.cross(np.c_[segs[:, :2], np.ones(len(segs))], np.c_[segs[:, 2:], np.ones(len(segs))])
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    mid = (segs[:, :2] + segs[:, 2:]) / 2
    u = d / length[:, None]
    rng = np.random.default_rng(0)

    def inliers(v):
        to = v[:2] - mid * v[2]
        to /= np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-9)
        return np.abs(to[:, 0] * u[:, 1] - to[:, 1] * u[:, 0]) < np.sin(np.deg2rad(1.0))

    best, best_w = None, 0
    p = length / length.sum()
    for _ in range(500):
        i, j = rng.choice(len(segs), 2, replace=False, p=p)
        v = np.cross(lines[i], lines[j])
        if np.linalg.norm(v) < 1e-12:
            continue
        inl = inliers(v)
        wsum = length[inl].sum()
        if wsum > best_w:
            best, best_w = inl, wsum
    if best is None or best.sum() < 5:
        return None
    return np.linalg.svd(lines[best] * length[best, None])[2][-1]


def on_floor(segs: np.ndarray, floor: np.ndarray | None) -> np.ndarray:
    """The segments lying on the floor mask (10 %, 50 % and 90 % along them inside it)."""
    if floor is None or not len(segs):
        return segs
    h, w = floor.shape
    inside = np.ones(len(segs), bool)
    for f in (0.1, 0.5, 0.9):
        p = segs[:, :2] * (1 - f) + segs[:, 2:] * f
        inside &= floor[np.clip(p[:, 1].astype(int), 0, h - 1), np.clip(p[:, 0].astype(int), 0, w - 1)]
    return segs[inside]


def _floor_segments(bg, top, floor, extra):
    segs = on_floor(paint.segments(bg, top), floor)
    if extra is not None and len(extra):
        segs = np.vstack([segs, extra])
    return segs


def _distance(segs, size):
    w, h = size
    mask = np.full((h, w), 255, np.uint8)
    for x0, y0, x1, y1 in segs:
        cv2.line(mask, (int(x0), int(y0)), (int(x1), int(y1)), 0, 1)
    return cv2.distanceTransform(mask, cv2.DIST_L2, 3)


def paint_candidates(bg: np.ndarray, top: float, floor: np.ndarray | None, extra: np.ndarray | None) -> list[dict]:
    """paint.py's refined hypotheses, best score first: [{"hom", "score", "plausible"}]. ``floor``:
    keep only segments on it; ``extra``: segments added (the court-colour region's edges)."""
    h, w = bg.shape[:2]
    size = (w, h)
    segs = _floor_segments(bg, top, floor, extra)
    if len(segs) < 4:
        return []
    families = paint.vanishing_families(paint.merge(segs))
    if len(families) < 2:
        return []
    distance = _distance(segs, size)
    courts = [np.float32([[xa, 0], [xb, 0], [xa, COURT_WIDTH], [xb, COURT_WIDTH]])
              for xa, xb in itertools.combinations(paint.ACROSS_X, 2)]
    homs = []
    for along, across in (families, families[::-1]):
        for s0, s1 in itertools.permutations(along[: paint.ALONG], 2):
            for c0, c1 in itertools.permutations(across[: paint.ACROSS], 2):
                corners = np.array([np.cross(s, c) for s in (s0, s1) for c in (c0, c1)])
                if (np.abs(corners[:, 2]) < 1e-9).any():
                    continue
                image = (corners[:, :2] / corners[:, 2:]).astype(np.float32)
                homs += [cv2.getPerspectiveTransform(court, image).astype(np.float64) for court in courts]
    hyps = list(zip(paint.scores(np.array(homs).reshape(-1, 3, 3), distance, top), homs))
    hyps.sort(key=lambda x: -x[0])
    out = []
    for hm in paint.distinct(hyps, paint.REFINE_TOP):
        r = paint.refine(hm, segs, size)
        if r is not None:
            out.append({"hom": r, "score": paint.score(r, distance, top), "plausible": paint.plausible(r, distance, top, size)})
    out.sort(key=lambda c: -c["score"])
    return out


def family_vp(lines) -> np.ndarray:
    L = np.array([ln / np.linalg.norm(ln[:2]) for ln in lines])
    return np.linalg.svd(L)[2][-1]


def focal(v1: np.ndarray, v2: np.ndarray, size: tuple[int, int]) -> float | None:
    """f from two orthogonal directions' vanishing points; None when either is (near) infinite
    or they are not compatible."""
    w, h = size
    if min(abs(v1[2]) / np.linalg.norm(v1[:2]), abs(v2[2]) / np.linalg.norm(v2[:2])) < 1e-6:
        return None
    p = np.array([w / 2, h / 2])
    f2 = -np.dot(v1[:2] / v1[2] - p, v2[:2] / v2[2] - p)
    if f2 <= 0:
        return None
    f = np.sqrt(f2)
    return f if F_RANGE[0] * w < f < F_RANGE[1] * w else None


def partitions(lines, size) -> list[list[list[np.ndarray]]]:
    """The floor's lines split into two families, each converging on one vanishing point, several
    ways, best first.
    - Parallel floor lines converge toward the horizon, beyond the whole floor, so a family's
      vanishing point lies above (farther than) each of its lines' visible paint: two lines
      meeting below their paint meet on the floor (a corner just out of frame), and two (nearly)
      coinciding lines (the two edges of one stripe) meet anywhere; neither defines one.
    - The first split is paint.vanishing_families'; then the same greedy split with the two rules
      above, and every pair of the CANDIDATES best-supported vanishing points without a line in
      common whose directions can be the court's two (they give a focal length), by support, up
      to PARTITIONS in all (a far sideline and an attack line seen from a corner run nearly
      parallel in the image, and a greedy split puts them in one family)."""
    top = lines[:paint.VP_LINES]
    eqs = np.array([line / np.linalg.norm(line[:2]) for line, _, _ in top])
    weight = np.array([s for _, s, _ in top])
    centres = np.array([c for _, _, c in top])

    def best(free):
        out = []
        for i, j in itertools.combinations(np.flatnonzero(free), 2):
            vp = np.cross(eqs[i], eqs[j])
            if abs(eqs[i][:2] @ eqs[j][:2]) > np.cos(np.radians(SAME_DEG)) and abs(eqs[i] @ np.r_[centres[j], 1]) < SAME_PX:
                continue                                                 # one line seen twice
            agree = paint.through(eqs, centres, vp) & free
            if abs(vp[2]) > 1e-9 * np.linalg.norm(vp) and (vp[1] / vp[2] >= centres[agree, 1]).any():
                continue                                                 # meets below its paint: a corner
            out.append((weight[agree].sum(), agree))
        return sorted(out, key=lambda x: -x[0])

    def fams(*ms):
        return [[eqs[k] for k in np.flatnonzero(m)] for m in ms]
    out = [f for f in [paint.vanishing_families(lines)] if f]
    cands = best(np.ones(len(top), bool))
    if not cands:
        return out
    first = cands[0][1]
    rest = best(~first)
    out.append(fams(first, rest[0][1]) if rest else fams(first))
    seen = {(frozenset(np.flatnonzero(first)), frozenset(np.flatnonzero(rest[0][1])) if rest else frozenset())}
    uniq = []
    for w, m in cands:
        if not any((m == u).all() for _, u in uniq):
            uniq.append((w, m))
        if len(uniq) == CANDIDATES:
            break
    pairs = []
    for (wa, a), (wb, b) in itertools.combinations(uniq, 2):
        if (a & b).any() or a.sum() < 2 or b.sum() < 2:
            continue
        if focal(family_vp(fams(a)[0]), family_vp(fams(b)[0]), size) is None:
            continue
        pairs.append((wa + wb, a, b))
    for _, a, b in sorted(pairs, key=lambda x: -x[0]):
        key = (frozenset(np.flatnonzero(a)), frozenset(np.flatnonzero(b)))
        if key in seen or key[::-1] in seen:
            continue
        seen.add(key)
        out.append(fams(a, b))
        if len(out) == PARTITIONS:
            break
    return out


def _dir(v, f, size):
    d = np.linalg.inv(K(f, size)) @ v
    return d / np.linalg.norm(d)


def _nearest_rotation(A):
    u, _, vt = np.linalg.svd(A)
    R = u @ vt
    return R if np.linalg.det(R) > 0 else None


def rotations(v_along, v_across, v_up, f, size) -> list[np.ndarray]:
    """World→camera rotations (columns: images of world x, y, z) with world x toward v_along,
    y toward v_across, z toward v_up (any may be None, two are needed); world up pointing up
    the image."""
    out = []
    dx = _dir(v_along, f, size) if v_along is not None else None
    dy = _dir(v_across, f, size) if v_across is not None else None
    dz = _dir(v_up, f, size) if v_up is not None else None
    if dz is not None and dz[1] > 0:
        dz = -dz
    for sx, sy in itertools.product((1, -1), repeat=2):
        if dx is not None and dy is not None:
            x, y = sx * dx, sy * dy
            z = np.cross(x, y)
            if dz is not None and np.dot(z, dz) < 0.9:
                continue
        elif dz is not None and dx is not None:
            if sy < 0:
                continue
            x = sx * dx
            z = dz
            y = np.cross(z, x)
        elif dz is not None and dy is not None:
            if sx < 0:
                continue
            y = sy * dy
            z = dz
            x = np.cross(y, z)
        else:
            continue
        if z[1] > 0:   # world up must point up the image
            continue
        R = _nearest_rotation(np.c_[x, y, z])
        if R is not None:
            out.append(R)
    return out


def translations(R, f, size, along, across) -> list[np.ndarray]:
    """Camera translations for every assignment of two lines of one family and one of the other
    to court lines (in one batch: each is a 3×3 linear system)."""
    k = K(f, size)
    ma = [k.T @ ln for ln in along]
    mc = [k.T @ ln for ln in across]
    rx, ry = R[:, 0], R[:, 1]
    A, b = [], []
    for two, one, n_two, n_one in ((ma, mc, _ALONG_Y, _ACROSS_X), (mc, ma, _ACROSS_X, _ALONG_Y)):
        if len(two) < 2 or not one:
            continue
        r_two, r_one = (ry, rx) if two is ma else (rx, ry)
        b_two = {(i, c): -c * two[i] @ r_two for i in range(len(two)) for c in n_two}
        b_one = {(j, c): -c * one[j] @ r_one for j in range(len(one)) for c in n_one}
        for i, j in itertools.permutations(range(len(two)), 2):
            for ci, cj in itertools.combinations(n_two, 2):
                for m in range(len(one)):
                    for cm in n_one:
                        A.append((two[i], two[j], one[m]))
                        b.append((b_two[i, ci], b_two[j, cj], b_one[m, cm]))
    if not A:
        return []
    A, b = np.array(A), np.array(b)
    keep = np.abs(np.linalg.det(A / np.linalg.norm(A, axis=2, keepdims=True))) >= 1e-3
    return list(np.linalg.solve(A[keep], b[keep][..., None])[..., 0])


def _score_batch(homs, distance, top):
    """paint.coverage for many homographies at once (4 samples per metre), graded within TAU."""
    h, w = distance.shape
    p = np.einsum("nij,kj->nki", homs, np.c_[_PAINT, np.ones(len(_PAINT))])
    z = p[..., 2]
    xy = p[..., :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[..., None]
    c = np.einsum("nij,kj->nki", homs, np.c_[_CORNERS, np.ones(4)])
    cxy = c[..., :2] / np.where(np.abs(c[..., 2]) < 1e-9, 1e-9, c[..., 2])[..., None]
    x, y = cxy[..., 0], cxy[..., 1]
    area = 0.5 * np.abs((x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1))
    seen = (z > 0) & (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= top) & (xy[..., 1] < h)
    q = np.clip(xy, 0, [w - 1, h - 1]).astype(int)
    close = np.clip(1 - distance[q[..., 1], q[..., 0]] / TAU, 0, 1) * seen
    d = np.diff(xy, axis=1)
    pix = np.concatenate([np.minimum(np.hypot(d[..., 0], d[..., 1]), 20.0), np.zeros((len(homs), 1))], 1)
    s = (pix * close).sum(1) - 0.5 * (pix * (seen - close)).sum(1)
    bad = ((c[..., 2] <= 0).any(1)) | (area < paint.MIN_COURT_AREA * w * h) | (seen.sum(1) < 50)
    return np.where(bad, -np.inf, s)


def _place(families_, v_up, size):
    """Cameras (f, R, t) from one split of the floor's lines into two families."""
    w = size[0]
    vps = [family_vp(f) if len(f) >= 2 else None for f in families_] + [None] * (2 - len(families_))
    fam = [f[:PER_FAMILY] for f in families_] + [[]] * (2 - len(families_))
    thetas = []
    for a, b in ((0, 1), (1, 0)):              # which family runs along the court
        va, vb = vps[a], vps[b]
        fs = {}
        for p_ in ((va, vb, None), (va, None, v_up), (None, vb, v_up)):
            known = [v for v in p_ if v is not None]
            if len(known) == 2:
                f = focal(known[0], known[1], size)
                if f is not None:
                    fs.setdefault(round(np.log(f), 2), (f, p_))
        trials = list(fs.values()) or [(fr * w, (va, vb, v_up)) for fr in F_FALLBACK]
        for f, (x_vp, y_vp, z_vp) in trials:
            if sum(v is not None for v in (x_vp, y_vp, z_vp)) < 2:
                continue
            for R in rotations(x_vp, y_vp, z_vp, f, size):
                for t in translations(R, f, size, fam[a], fam[b]):
                    thetas.append((f, R, t))
    return thetas


def _ranked(thetas, distance, top, size):
    """The KEEP best-scoring cameras of one split, the camera above the floor and near enough to film it."""
    w = size[0]
    thetas = [(f, R, t) for f, R, t in thetas
              if (C := -R.T @ t)[2] > 0.3 and np.linalg.norm(C[:2] - [COURT_LENGTH / 2, COURT_WIDTH / 2]) < 60]
    if not thetas:
        return []
    homs = np.array([K(f, size) @ np.column_stack((R[:, 0], R[:, 1], t)) for f, R, t in thetas])
    sc = np.concatenate([_score_batch(homs[i:i + 2000], distance, top) for i in range(0, len(homs), 2000)])
    out = []
    for i in np.argsort(-sc)[:KEEP]:
        if not np.isfinite(sc[i]):
            break
        f, R, t = thetas[i]
        rv, _ = cv2.Rodrigues(R)
        out.append((float(sc[i]), np.r_[np.log(f), rv.ravel(), t], {"src": "vp", "f_w": f / w}))
    return out


def vp_hypotheses(bg: np.ndarray, top: float, floor: np.ndarray | None, extra: np.ndarray | None) -> list[list[tuple]]:
    """Per split of the floor's lines (partitions, best split first): [(score, theta, info)] best
    first. Each split keeps its own list: a split that groups two of the court's directions as one
    can score higher than the right one without being nearer the court."""
    h, w = bg.shape[:2]
    size = (w, h)
    segs = _floor_segments(bg, top, floor, extra)
    if len(segs) < 3:
        return []
    splits = partitions(paint.merge(segs), size)
    v_up = vertical_vp(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY))
    distance = _distance(segs, size)
    return [_ranked(_place(families_, v_up, size), distance, top, size) for families_ in splits]
