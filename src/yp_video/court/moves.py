"""Camera positions within one video, and carrying a court from one to another.

A phone on a tripod is sometimes re-aimed mid-video. The frames are compared on their upper
part (walls and ceiling: the players run on the floor) by ORB features and a RANSAC
homography; a frame whose corners move more than SEG_PX from its position's first frame is
another position, and one back within SEG_PX of an earlier position rejoins it. Tracking samples
a frame every ~25 s of play, so a view held for a rally or two is seen in fewer frames than
MIN_FRAMES, as a re-aiming is: the video is looked at again NEAR_S around those frames (settle),
and a view the camera held (within HOLD_PX) is seen there again — it is kept — while one it passed
through is not. A camera that never holds still that well (broadcast, hand-held), or with more than
MAX_BRIEF of its frames brief, is not looked at again: its near-alike views would only multiply, and
vote for each other's court. Looking again never moves a frame between the other positions: their
backgrounds, and so their courts, stay as they were. The phone only turned, so two positions'
empty-court backgrounds differ by one image homography, and so do their courts (carry). Frames are
taken at height 1080 (px constants are set there).
"""

from __future__ import annotations

import cv2
import numpy as np

SEG_PX = 15.0       # farther than this from a position's first frame: another position
MIN_FRAMES = 4      # a position seen in fewer frames is the re-aiming itself
UPPER = 0.6         # compare the top 60 % of the frame
MIN_INLIERS = 40    # fewer: two frames cannot be compared
CARRY_INLIERS = 30  # fewer: two backgrounds do not share a view to carry a court through
NEAR_S = (-6.0, -3.0, 3.0, 6.0)  # a briefly seen position's frames are looked at again this far around
MAX_BRIEF = 0.25   # more of the frames brief: a camera that seldom holds still, not looked at again
HOLD_PX = 5.0      # a tripod holds a view within this over seconds; a broadcast or hand-held one drifts 8–15 px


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


def positions(frames: list[np.ndarray]) -> tuple[list[int], list[int], list[int]]:
    """(each frame's position label, the positions kept: seen in ≥ MIN_FRAMES frames, most seen first,
    each frame's home). A frame that cannot be compared with its position's first frame stays there (no
    evidence of a move). A frame's home is its position, or — for a frame of no kept position within
    SEG_PX of a kept one's first frame — the nearest such: its time goes there, its image does not
    (a position's background is made of its own frames)."""
    if not frames:
        return [], [], []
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
    kept = [k for k, n in sorted(counts.items(), key=lambda x: -x[1]) if n >= MIN_FRAMES]
    home = list(label)
    for i, k in enumerate(label):
        if k in kept:
            continue
        near = [(b, j) for j in kept if (b := shift(feats[refs[j]], feats[i], size)) is not None and b <= SEG_PX]
        if near:
            home[i] = min(near)[1]
    return label, kept, home


def settle(frames: list, more) -> tuple[list, list[int], list[int], list[int]]:
    """positions of ``frames`` [(frame number, time s, image)]. When some frames, but no more than
    MAX_BRIEF of them, are of no kept position, ``more(times)`` gives the video's frames NEAR_S around
    each of them; a brief position with a frame the camera held there (every one within HOLD_PX of it)
    is kept, those frames its own. The other positions keep their frames. (frames, labels, kept, homes)."""
    labels, kept, homes = positions([im for _, _, im in frames])
    brief = [i for i, k in enumerate(labels) if k not in kept]
    if not brief or len(brief) > MAX_BRIEF * len(frames):
        return frames, labels, kept, homes
    have = {f for f, _, _ in frames}
    extra = [x for x in more(sorted({frames[i][1] + o for i in brief for o in NEAR_S if frames[i][1] + o >= 0}))
             if x[0] not in have]
    size = frames[0][2].shape[1::-1]
    feats = {x[0]: features(x[2]) for x in extra}
    reach = max(abs(o) for o in NEAR_S) + 0.5
    held = {}
    for i in brief:
        _, t, im = frames[i]
        near = [x for x in extra if abs(x[1] - t) <= reach]
        own = features(im)
        moved = [m for x in near if (m := shift(own, feats[x[0]], size)) is not None]
        if len(moved) >= 2 and max(moved) <= HOLD_PX:
            held.update({x[0]: (x, labels[i]) for x in near})
    if not held:
        return frames, labels, kept, homes
    raised = {k for _, k in held.values()}
    rows = [(x, k, k if k in raised else h) for x, k, h in zip(frames, labels, homes)]
    rows = sorted(rows + [(x, k, k) for x, k in held.values()], key=lambda r: r[0][0])
    labels = [k for _, k, _ in rows]
    kept = kept + sorted(raised, key=lambda k: -labels.count(k))
    return [x for x, _, _ in rows], labels, kept, [h for _, _, h in rows]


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
