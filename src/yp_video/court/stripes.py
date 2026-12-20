"""The court finder's eye: where the paint is, looked for along a line's normal,
and where the floor is (paint lies on it).

A person checking a drawn court line zooms in and slides it onto the paint: a
matched filter across the line, far more sensitive to faint, worn paint than a
segment detector. The floor is where the players stand: the colours under their
feet, joined into the regions those feet stand on.
"""

from __future__ import annotations

import cv2
import numpy as np

from yp_video.court import paint

#: Stripe contrast (8-bit Lab units) that counts as paint, and that weighs fully.
MIN_STRIPE, FULL_STRIPE = 5.0, 20.0
#: cv2.remap takes maps with fewer than SHRT_MAX rows and columns.
_REMAP_BLOCK = 32000
#: Lab distance (8-bit units) within which a pixel has a floor colour.
FLOOR_DE = 14.0
#: Paint lies on the floor, so within this (px) of floor-coloured pixels.
FLOOR_GROW = 15


def paint_map(bg: np.ndarray, top: float = 0) -> np.ndarray:
    """The image as the eye reads it: Lab, lightly smoothed."""
    return cv2.GaussianBlur(cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 0.8)


def _remap(lab: np.ndarray, q: np.ndarray) -> np.ndarray:
    """lab bilinearly at the points q (rows, cols, 2), all three channels at once; each point is read
    on its own, so the grid goes to cv2.remap in blocks of rows and of columns."""
    x, y = q[..., 0].astype(np.float32), q[..., 1].astype(np.float32)
    b = _REMAP_BLOCK
    return np.concatenate([
        np.concatenate([cv2.remap(lab, x[i:i + b, j:j + b], y[i:i + b, j:j + b], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        for j in range(0, x.shape[1], b)], axis=1)
        for i in range(0, x.shape[0], b)])


def _weighted(d_up: np.ndarray, d_down: np.ndarray) -> np.ndarray:
    """Channel combination: lighter counts fully, darker 0.6, either chroma 1.5."""
    return np.maximum.reduce([d_up[..., 0], 0.6 * d_down[..., 0], 1.5 * np.maximum(d_up[..., 1], d_down[..., 1]),
                              1.5 * np.maximum(d_up[..., 2], d_down[..., 2])])


def stripe_profile(lab: np.ndarray, xy: np.ndarray, nrm: np.ndarray, t: np.ndarray, side: np.ndarray) -> np.ndarray:
    """Court-marking strength at each offset t along each sample's normal, the better of:
    - a stripe: differs from the floor on BOTH sides the same way (lighter, darker, another
      colour), in a band as wide as the paint (``side``: px either side of the sample);
    - a boundary between two floor colours (courts with no painted line): a sharp step with
      even floor on either side of it — a stripe's own edges fail the evenness, so they do
      not count twice;
    along the line: the minimum over three points 6 px apart."""
    tan = np.c_[nrm[:, 1], -nrm[:, 0]]
    far = np.maximum(2 * side, 5.0)
    # every point read below, in one remap: 3 points along the line × 7 offsets across it
    offs = np.stack([0 * side, -side, side, np.full_like(side, -1.5), np.full_like(side, 1.5), -far, far])   # (7, n)
    q = np.stack([xy[:, None, :] + a * tan[:, None, :] + (t[None, None, :] + offs[:, :, None])[..., None] * nrm[None, :, None, :]
                  for a in (-6.0, 0.0, 6.0)])                                                                 # (3, 7, n, T, 2)
    n, T = len(xy), len(t)
    v = _remap(lab, q.transpose(2, 0, 1, 3, 4).reshape(n, 21 * T, 2)).reshape(n, 3, 7, T, 3).transpose(1, 2, 0, 3, 4)
    out = None
    for c, m, p, lo, hi, flo, fhi in v:
        d1, d2 = c - m, c - p
        stripe = _weighted(np.clip(np.minimum(d1, d2), 0, None), np.clip(np.minimum(-d1, -d2), 0, None))
        g = hi - lo
        uneven = np.abs(fhi - hi) + np.abs(flo - lo)
        step = _weighted(np.clip(g - uneven, 0, None), np.clip(-g - uneven, 0, None))
        s = np.maximum(stripe, 0.7 * step)
        out = s if out is None else np.minimum(out, s)
    return out


def search(lab: np.ndarray, xy: np.ndarray, nrm: np.ndarray, radius: float, side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per sample: the offset (px, along the normal) of the strongest stripe within ``radius``
    (nearer preferred), to a fraction of a pixel, and its strength."""
    t = np.arange(-radius, radius + 1, 1.0)
    prof = stripe_profile(lab, xy, nrm, t, side)
    prior = np.exp(-0.5 * (t / (0.7 * max(radius, 3))) ** 2)
    k = np.argmax(prof * prior, axis=1)
    peak = prof[np.arange(len(k)), k]
    off = t[k].astype(np.float64)
    i = np.flatnonzero((k > 0) & (k < len(t) - 1))
    y0, y1, y2 = prof[i, k[i] - 1], prof[i, k[i]], prof[i, k[i] + 1]
    den = y0 - 2 * y1 + y2
    safe = np.where(np.abs(den) > 1e-6, den, 1.0)
    off[i] += np.where(np.abs(den) > 1e-6, 0.5 * (y0 - y2) / safe, 0)
    return off, peak


def floor_mask(bg: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(grown, region): where the floor is — pixels coloured like the floor under the players'
    feet (median background, so the players are gone), joined into the regions those feet stand
    on, grown a little so the paint itself (not floor-coloured) is inside; and the one region of
    the colour most feet stand on (on many courts the playing area is painted apart from the
    free zone, and its edge is the court line). None when there are too few feet to tell.
    ``boxes`` normalised (x0, y0, x1, y1)."""
    h, w = bg.shape[:2]
    good = scores > paint.FEET_SCORE
    if good.sum() < 20:
        return None
    lab = cv2.GaussianBlur(cv2.cvtColor(bg, cv2.COLOR_BGR2LAB), (0, 0), 2).astype(np.float32)
    fx = np.clip(((boxes[good, 0] + boxes[good, 2]) / 2 * w).astype(int), 0, w - 1)
    fy = np.clip((boxes[good, 3] * h + 4).astype(int), 0, h - 1)
    under = lab[fy, fx]
    k = min(4, len(under))
    cv2.setRNGSeed(0)   # kmeans++ draws from OpenCV's process-wide RNG: unseeded, the answer depends on what ran before
    _, label, centres = cv2.kmeans(under, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                                   cv2.KMEANS_PP_CENTERS)
    share = np.bincount(label.ravel(), minlength=k) / len(label)
    order = np.argsort(-share)
    palette = centres[order][share[order] >= 0.1]
    dist = [np.linalg.norm(lab - c, axis=2) for c in palette]
    mask = (np.min(dist, axis=0) < FLOOR_DE).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    _, comp = cv2.connectedComponents(mask)
    keep = np.unique(comp[fy, fx])
    mask = np.isin(comp, keep[keep > 0]).astype(np.uint8)
    grown = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FLOOR_GROW + 1,) * 2)) > 0
    region = (dist[0] < FLOOR_DE).astype(np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    _, comp = cv2.connectedComponents(region)
    ids, counts = np.unique(comp[fy, fx], return_counts=True)
    counts[ids == 0] = 0
    return grown, comp == ids[np.argmax(counts)]


def region_segments(region: np.ndarray | None) -> np.ndarray:
    """Straight stretches of the court-colour region's edge (not along the frame's border), as segments."""
    if region is None:
        return np.empty((0, 4))
    h, w = region.shape
    img = (region * 255).astype(np.uint8)
    found = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(img, (0, 0), 1.5))[0]
    if found is None:
        return np.empty((0, 4))
    segs = found.reshape(-1, 4).astype(np.float64)
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    def border(x, y):
        return (x < 6) | (x > w - 7) | (y < 6) | (y > h - 7)
    keep = (length > 40) & ~(border(segs[:, 0], segs[:, 1]) & border(segs[:, 2], segs[:, 3]))
    return segs[keep]
