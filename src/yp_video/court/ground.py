"""Where the players' feet touch the floor, from the tracks: one ground point per tracked person
per frame, kept only when it is a real ground contact.

  ground point  the lowest row of the person's silhouette (the box is the silhouette's extent);
                x from the silhouette's bottom rows, not the box centre (an arm out to the side
                moves the box, not the feet)
  dropped       the box is cut by the frame's side or bottom; another person stands in front of
                the feet (their box covers this one's bottom); the person is in the air (feet
                higher than the ground level both just before and just after: a jump, not a walk
                away)
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from yp_video.court import paint
from yp_video.tracklets.store import track_key

EDGE = 0.004          # box within this of the frame's side or bottom: feet may be cut
JUMP_WIN = 15         # native frames each side (0.5 s at 30 fps, 0.25 s at 60)
JUMP_TOL = 0.08       # × box height: feet this much above the ground level on both sides = in the air


def _track(rec, mask, w, h):
    """One tracklet's ground points (frames, x, y in px, boxes px) and which are kept."""
    fr = np.asarray(rec["frames"])
    b = np.asarray(rec["boxes"], np.float64)
    sc = np.asarray(rec["scores"])
    x = (b[:, 0] + b[:, 2]) / 2
    if mask is not None and len(mask) == len(fr):
        rows = mask.any(axis=2)                                       # (n, H)
        last = np.where(rows.any(axis=1), rows.shape[1] - 1 - np.argmax(rows[:, ::-1], axis=1), rows.shape[1] - 1)
        mh, mw = mask.shape[1:]
        cols = np.arange(mw) + 0.5
        for i in range(len(fr)):                                      # mean column of the bottom 4 silhouette rows
            band = mask[i, max(0, last[i] - 3): last[i] + 1]
            if band.any():
                x[i] = b[i, 0] + (band.any(axis=0) * cols).sum() / band.any(axis=0).sum() / mw * (b[i, 2] - b[i, 0])
        y = b[:, 1] + (last + 1) / mh * (b[:, 3] - b[:, 1])
    else:
        y = b[:, 3]
    keep = (sc > paint.FEET_SCORE) & (b[:, 0] > EDGE * w) & (b[:, 2] < (1 - EDGE) * w) & (b[:, 3] < (1 - EDGE) * h)
    hb = b[:, 3] - b[:, 1]
    for i in range(len(fr)):                                          # in the air: above the ground on both sides
        before = (fr >= fr[i] - JUMP_WIN) & (fr <= fr[i])
        after = (fr >= fr[i]) & (fr <= fr[i] + JUMP_WIN)
        if y[i] < min(y[before].max(), y[after].max()) - JUMP_TOL * hb[i]:
            keep[i] = False
    return fr, x, y, b, keep


def _occluded(frames, boxes, feet_y):
    """Per point: another person's box covers this one's feet (that person stands nearer, in front)."""
    out = np.zeros(len(frames), bool)
    order = np.argsort(frames, kind="stable")
    cuts = np.flatnonzero(np.diff(frames[order])) + 1
    for g in np.split(order, cuts):
        if len(g) < 2:
            continue
        bx = boxes[g]
        fy = feet_y[g]
        fx = (bx[:, 0] + bx[:, 2]) / 2
        for a in range(len(g)):
            cover = (bx[:, 3] > bx[a, 3] + 0.005) & (bx[:, 1] < fy[a]) & (bx[:, 0] < fx[a]) & (bx[:, 2] > fx[a])
            cover[a] = False
            out[g[a]] = cover.any()
    return out


def ground_points(records: list[dict], masks: Mapping | None, frame_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Every kept ground point of a video's tracklets: (xy normalised (N, 2), frame (N,)). ``records``:
    the tracklets (frames, boxes px xyxy, scores, rally_id, track_id); ``masks``: their silhouettes by
    track_key (tracklets.store.open_track_masks), or None."""
    w, h = frame_size
    F, X, Y, B, K = [], [], [], [], []
    for rec in records:
        m = masks[track_key(rec["rally_id"], rec["track_id"])] if masks is not None else None
        fr, x, y, b, keep = _track(rec, m, w, h)
        F.append(fr)
        X.append(x / w)
        Y.append(y / h)
        B.append(b / [w, h, w, h])
        K.append(keep)
    if not F:
        return np.empty((0, 2)), np.empty(0, int)
    F, X, Y, B, K = (np.concatenate(a) for a in (F, X, Y, B, K))
    K &= ~_occluded(F, B, Y)
    return np.c_[X, Y][K], F[K]
