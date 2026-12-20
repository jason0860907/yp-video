"""Camera positions within one video, and carrying a court from one to another.

A phone on a tripod is sometimes re-aimed mid-video. The frames are compared on their upper
part (walls and ceiling: the players run on the floor) by ORB features and a RANSAC
homography; a frame whose corners move more than SEG_PX from its position's first frame is
another position, and one back within SEG_PX of an earlier position rejoins it. The phone
only turned, so two positions' empty-court backgrounds differ by one image homography, and
so do their courts (carry). Frames are taken at height 1080 (px constants are set there).
"""

from __future__ import annotations

import cv2
import numpy as np

SEG_PX = 15.0       # farther than this from a position's first frame: another position
MIN_FRAMES = 4      # a position seen in fewer frames is the re-aiming itself
UPPER = 0.6         # compare the top 60 % of the frame
MIN_INLIERS = 40    # fewer: two frames cannot be compared
CARRY_INLIERS = 30  # fewer: two backgrounds do not share a view to carry a court through


def features(frame: np.ndarray):
    """ORB keypoints and descriptors of the frame's upper part."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g[int(g.shape[0] * UPPER):] = 0
    return cv2.ORB_create(3000).detectAndCompute(g, None)


def shift(fa, fb, size: tuple[int, int]) -> float | None:
    """The largest move (px) of a frame corner from features fa's frame to fb's (``size``: the frames'
    width, height); None when they cannot be compared."""
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < MIN_INLIERS:
        return None
    a = np.float32([ka[x.queryIdx].pt for x in m])
    b = np.float32([kb[x.trainIdx].pt for x in m])
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if H is None or inl.sum() < MIN_INLIERS:
        return None
    w, h = size
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    return float(np.abs(cv2.perspectiveTransform(corners, H) - corners).reshape(-1, 2).max())


def positions(frames: list[np.ndarray]) -> tuple[list[int], list[int]]:
    """(each frame's position label, the positions kept: seen in ≥ MIN_FRAMES frames, most seen first).
    A frame that cannot be compared with its position's first frame stays there (no evidence of a move)."""
    if not frames:
        return [], []
    size = frames[0].shape[1::-1]
    feats = [features(f) for f in frames]
    refs, label = [], []
    for i, ft in enumerate(feats):
        if not refs:
            refs.append(i)
            label.append(0)
            continue
        cur = label[-1]
        s = shift(feats[refs[cur]], ft, size)
        if s is None or s <= SEG_PX:
            label.append(cur)
            continue
        back = [(b, k) for k, r in enumerate(refs) if k != cur and (b := shift(feats[r], ft, size)) is not None and b <= SEG_PX]
        if back:
            label.append(min(back)[1])
        else:
            refs.append(i)
            label.append(len(refs) - 1)
    counts = {k: label.count(k) for k in set(label)}
    return label, [k for k, n in sorted(counts.items(), key=lambda x: -x[1]) if n >= MIN_FRAMES]


def spans(labels: list[int], kept: list[int], times: list[float]) -> list[tuple[float, int]]:
    """The video's time cut by position: (start s, index into ``kept``), the first starting at 0. Each
    frame owns the time halfway to its neighbours; a frame of no kept position (the re-aiming, a
    position seen too briefly) goes with the kept position before it, at the video's start with the
    one after it."""
    pos = [kept.index(k) if k in kept else None for k in labels]
    for i in range(1, len(pos)):
        if pos[i] is None:
            pos[i] = pos[i - 1]
    nxt = next((p for p in pos if p is not None), None)
    pos = [nxt if p is None else p for p in pos]
    out = []
    for i, p in enumerate(pos):
        if p is None:
            continue
        if not out or out[-1][1] != p:
            out.append((0.0 if not out else (times[i - 1] + times[i]) / 2, p))
    return out


def image_h(bg_a: np.ndarray, bg_b: np.ndarray) -> tuple[np.ndarray | None, int]:
    """The image homography taking background a's pixels to background b's, and its RANSAC inliers
    (None when too few features match)."""
    orb = cv2.ORB_create(4000)
    ka, da = orb.detectAndCompute(cv2.cvtColor(bg_a, cv2.COLOR_BGR2GRAY), None)
    kb, db = orb.detectAndCompute(cv2.cvtColor(bg_b, cv2.COLOR_BGR2GRAY), None)
    if da is None or db is None:
        return None, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 40:
        return None, len(m)
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
    n = int(inl.sum()) if inl is not None else 0
    return (H if n >= CARRY_INLIERS else None), n


def carry(court_hom: np.ndarray, bg_from: np.ndarray, bg_to: np.ndarray) -> np.ndarray | None:
    """``bg_from``'s court homography as seen from ``bg_to`` (None when the backgrounds do not match)."""
    H, _ = image_h(bg_from, bg_to)
    return None if H is None else H @ np.asarray(court_hom, float)
