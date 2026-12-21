"""Refining a camera onto the evidence, and scoring it.

Cues, all measured in the same unit (image length, px, of model that lands on evidence),
so none needs a hand-set weight against another:
  floor paint   the 7 painted lines (stripe or colour boundary, any colours);
  net tapes     top tape at the scanned height h, bottom tape 1 m below it (a bonus only:
                often a dark cord);
  posts         each counts its image height, scaled by how well its foot sits;
  players' feet the fit must keep them in and around the court (a factor).
Posts and tape are tied: in the refinement the foot must lie on the centre line and the
tape must meet the post at the post's own y.
"""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from yp_video.court import net, paint
from yp_video.court.geometry import COURT_LENGTH, COURT_WIDTH
from yp_video.court.net import HIT_PX, NL, PER_M
from yp_video.court.pinhole import hom_of, normals, plausible_camera, project
from yp_video.court.stripes import FULL_STRIPE, MIN_STRIPE, search, stripe_profile

#: Search radii (px) of the successive refinements, coarse to fine.
RADII = (20, 12, 8, 5, 3)
#: Robust scale (px) of a residual.
SOFT = 2.0
POST_TOL = 6.0
POST_W = 4.0           # residual weight of one foot (≈ that many paint samples)
NET_W = 0.7            # refinement weight of a top-tape sample against a floor one (bottom tape: half)
PP_PRIOR = 50.0        # px of residual per frame fraction of principal-point offset (0.2 off: 10 px, one strong line's worth)
LENS_RADII = (8, 5, 3)
FEET_PX = 4.0          # ground-point localisation error (px), turned into metres where each point stands
FEET_MARGIN = 1.0      # m around the court where players' feet still count as on it
CROWD_M = 0.5          # feet gathered into crowds on this grid (m): the players are the crowds reaching onto the court
CROWD_MIN = 0.0005     # a grid cell is part of a crowd with this share of the feet (stray detections are not)
CROWD_REACH = 12.0     # how far around the court (m) crowds are traced
SERVE_M = 5.0          # servers stand up to this far behind an end line
REFEREE_M = 3.0        # referees stand up to this far beside the net posts
SERVE_SHARE = 0.06     # one server at a time: the most of the players' feet excused behind the end lines
REFEREE_SHARE = 0.04   # one standing referee: the most excused beside the posts
ALT_REACH = 40         # px beside a drawn floor line where another straight stripe is looked for ...
ALT_SHARE = 0.4        # ... that this share of the line's samples lie on ...
ALT_LINE_PX = 2.5      # ... within this of one image line
ALT_TRIES, ALT_SPAN_PX = 500, 50   # RANSAC draws; two points this far apart at least fix a line's direction
TAPE_REACH_M = 1.0     # the top tape is looked for this far (vertical, in m) from where the court puts it ...
TAPE_DEG = 15          # ... along stripes running within this of the tape's own image direction


class Evidence(NamedTuple):
    """One camera position's image evidence. ``lab``: stripes.paint_map; ``segs``: vertical segments and
    post blobs (net.vertical_segments, net.post_blobs[:, :4]); ``top``: px above which nothing is floor;
    ``floor``: stripes.floor_mask's grown mask or None; ``boxes``/``scores``: tracked people (normalised
    xyxy); ``feet``: ground points (normalised xy)."""
    lab: np.ndarray
    segs: np.ndarray
    size: tuple[int, int]
    top: float
    floor: np.ndarray | None
    boxes: np.ndarray
    scores: np.ndarray
    feet: np.ndarray


class Anchors(NamedTuple):
    """A person's floor marks held while refining (court/assist.py): each landmark's court point (n, 3),
    where it was marked (n, 2, px) and 1 / the marks' accuracy (px): one residual pair per mark."""
    world: np.ndarray
    image: np.ndarray
    weight: float


def _anchored(anchors: Anchors | None, theta, size) -> np.ndarray:
    if anchors is None:
        return np.empty(0)
    return anchors.weight * (project(theta, anchors.world, size) - anchors.image).ravel()


class Fit(NamedTuple):
    score: float
    theta: np.ndarray
    h: float
    info: dict


def refine(theta, ev: Evidence, h, radii, *, floor_only=False, anchors: Anchors | None = None):
    """ICP-style: each round every in-view sample looks along its normal for the paint within the
    round's radius, and the camera moves to put the samples there. ``floor_only``: the floor paint
    alone; otherwise also both tapes at height h and the posts (foot on the centre line, tape meeting
    the post), and a 9-parameter theta pays PP_PRIOR for its principal-point offset. ``anchors``: a
    person's marks, held too."""
    size = ev.size
    pts, dirs, ids = net.floor_samples() if floor_only else net.samples(h)
    for radius in radii:
        xy, ok = net.visible(theta, pts, ids, size, ev.top, ev.floor)
        if ok.sum() < 8:
            return None
        nrm = normals(theta, pts, dirs, size)
        off, s = search(ev.lab, xy[ok], nrm[ok], radius, net.widths(theta, pts, dirs, ids, size)[ok])
        good = s > MIN_STRIPE
        P, Nn = pts[ok][good], nrm[ok][good]
        target = xy[ok][good] + off[good, None] * Nn
        wgt = np.clip(s[good] / FULL_STRIPE, 0, 1)
        wgt[ids[ok][good] == NL] *= NET_W
        wgt[ids[ok][good] == NL + 1] *= NET_W / 2
        if len(P) < 8:
            return None
        found = [] if floor_only else net.posts(theta, ev.segs, size, h, max(POST_TOL, 1.5 * radius), ev.floor)
        feet = np.array([f[1] for f in found]).reshape(-1, 2)
        tapes = np.array([[9, f[4], h] for f in found]).reshape(-1, 3)
        plines = np.array([net.homline(f[1], f[3]) for f in found]).reshape(-1, 3)

        def resid(t):
            r = ((project(t, P, size) - target) * Nn).sum(axis=1) * wgt
            if len(feet):
                L0 = net.centre_line(t, size)
                tp = project(t, tapes, size)
                r = np.r_[r, POST_W * (feet @ L0[:2] + L0[2]),                       # foot on the centre line
                          POST_W * ((tp * plines[:, :2]).sum(1) + plines[:, 2])]   # tape meets the post
            if len(t) > 7:                                                         # the principal point's offset costs
                r = np.r_[r, PP_PRIOR * np.asarray(t[7:9])]
            return np.r_[r, _anchored(anchors, t, size)]

        theta = least_squares(resid, theta, loss="soft_l1", f_scale=SOFT * 2 if radius > 8 else SOFT, max_nfev=200).x
    return theta


def support(theta, ev: Evidence, h) -> tuple[float, dict, dict]:
    """Image length (px) of model on paint, the misses counting half against (the bottom tape a bonus
    only); per line its hit fraction and image length."""
    size = ev.size
    pts, dirs, ids = net.samples(h)
    xy, ok = net.visible(theta, pts, ids, size, ev.top, ev.floor)
    if ok.sum() < 8:
        return -np.inf, {}, {}
    off, s = search(ev.lab, xy[ok], normals(theta, pts, dirs, size)[ok], 6, net.widths(theta, pts, dirs, ids, size)[ok])
    hit = (np.abs(off) <= HIT_PX) & (s > MIN_STRIPE)
    step = np.minimum(np.linalg.norm(project(theta, pts + dirs / PER_M, size) - xy, axis=1)[ok], 40)
    k = ids[ok]
    w_hit = np.where(k == NL + 1, 0.5, 1.0)
    w_miss = np.where(k == NL + 1, 0.0, 0.5)
    score = float((step * (hit * w_hit - ~hit * w_miss)).sum())
    per = {int(i): float(hit[k == i].mean()) for i in np.unique(k)}
    per_len = {int(i): float(step[k == i].sum()) for i in np.unique(k)}
    return score, per, per_len


def post_support(theta, ev: Evidence, h) -> tuple[float, list]:
    found = net.posts(theta, ev.segs, ev.size, h, POST_TOL, ev.floor)
    s = 0.0
    for _, _, gap, _, yp in found:
        f0, ft = project(theta, np.array([[9, yp, 0.0], [9, yp, h]]), ev.size)
        s += np.linalg.norm(f0 - ft) * max(0.0, 1 - abs(gap) / POST_TOL)
    return s, found


def feet_ok(theta, boxes, scores, size) -> float:
    """Share of confident feet within 3.5 m of the court (players and the free zone): low when the
    fit stretches the court over the stands."""
    w, h = size
    good = scores > paint.FEET_SCORE
    if good.sum() < 10:
        return 1.0
    feet = np.c_[(boxes[good, 0] + boxes[good, 2]) / 2 * w, boxes[good, 3] * h]
    c = cv2.perspectiveTransform(feet.reshape(-1, 1, 2), np.linalg.inv(hom_of(theta, size))).reshape(-1, 2)
    m = 3.5
    return float(((c[:, 0] > -m) & (c[:, 0] < COURT_LENGTH + m) & (c[:, 1] > -m) & (c[:, 1] < COURT_WIDTH + m)).mean())


def total(theta, ev: Evidence, h):
    s, per, per_len = support(theta, ev, h)
    p, found = post_support(theta, ev, h)
    fo = feet_ok(theta, ev.boxes, ev.scores, ev.size)
    return (s + p) * (0.5 + 0.5 * fo), per, per_len, found


def on_court(theta, feet, size):
    """Which feet stand on the court: inside ±(FEET_MARGIN/2 m + FEET_PX in metres at that spot; a
    pixel far away is a long way), in front of the camera. Also their court xy and depth sign."""
    feet = feet * np.asarray(size, float)
    Hi = np.linalg.inv(hom_of(theta, size))

    def court(p):
        q = np.c_[p, np.ones(len(p))] @ Hi.T
        return q[:, :2] / q[:, 2:], q[:, 2]
    c, z = court(feet)
    c2, _ = court(feet + [0, FEET_PX])
    tol = np.clip(FEET_MARGIN / 2 + np.linalg.norm(c2 - c, axis=1), FEET_MARGIN / 2, 3.0)
    x, y = c[:, 0], c[:, 1]
    return (x > -tol) & (x < 18 + tol) & (y > -tol) & (y < 9 + tol) & (z > 0), x, y, z


def feet_all(theta, feet, size) -> float | None:
    """The share of all the feet in view standing on the court (None: too few feet). The court being
    filmed is where most people standing on the floor stand."""
    return float(on_court(theta, feet, size)[0].mean()) if len(feet) >= 10 else None


def feet_on(theta, feet, size) -> float | None:
    """Of the people who play on this court, the share standing on it. Their feet, in court metres,
    gathered on a CROWD_M grid into crowds (cells with feet, touching): the crowds that reach onto the
    court are the players; a crowd apart from it (the next court, a bench, the stands) is not. Of the
    players' feet, those off the court count against it, however far, except where people stand off
    it by right: up to SERVE_M behind an end line, the server, and up to REFEREE_M beside the net
    posts, the referees; each is one person, so at most SERVE_SHARE and REFEREE_SHARE of the players'
    feet are excused there. None when too few feet were tracked."""
    if len(feet) < 10:
        return None
    on, x, y, z = on_court(theta, feet, size)
    server = (((x < 0) & (x > -SERVE_M)) | ((x > 18) & (x < 18 + SERVE_M))) & (y > -0.5) & (y < 9.5)
    referee = (x > 7) & (x < 11) & (((y < 0) & (y > -REFEREE_M)) | ((y > 9) & (y < 9 + REFEREE_M)))
    lo, n = -CROWD_REACH, int((18 + 2 * CROWD_REACH) / CROWD_M)
    gx, gy = np.floor((x - lo) / CROWD_M).astype(int), np.floor((y - lo) / CROWD_M).astype(int)
    inside = (z > 0) & (gx >= 0) & (gx < n) & (gy >= 0) & (gy < n)
    grid = np.zeros((n, n), np.int32)
    np.add.at(grid, (gy[inside], gx[inside]), 1)
    _, comp = cv2.connectedComponents((grid >= max(2, CROWD_MIN * inside.sum())).astype(np.uint8), connectivity=8)
    ours = np.unique(comp[gy[on & inside], gx[on & inside]])
    ours = ours[ours > 0]
    player = np.zeros(len(x), bool)
    player[inside] = np.isin(comp[gy[inside], gx[inside]], ours)
    n = (player | on).sum()
    excused = min((player & ~on & server).sum(), SERVE_SHARE * n) + min((player & ~on & referee).sum(), REFEREE_SHARE * n)
    off = (player & ~on).sum() - excused
    return float(on.sum() / (on.sum() + off)) if on.sum() + off >= 10 else float(on.mean())


def quality(info: dict, size) -> dict:
    """What a decision reads: the floor hit fraction weighted by each line's image length (a venue
    whose inner lines are faint still shows its outer four), the top tape's hit fraction and image length."""
    per, ln = info["per"], info["len"]
    fl = [k for k in per if k < NL]
    tot = sum(ln[k] for k in fl)
    return {"floor": sum(per[k] * ln[k] for k in fl) / tot if tot else 0.0,
            "net": per.get(NL, 0.0), "net_len": ln.get(NL, 0.0), "feet_on": info["feet_on"]}


def fit_all(theta0, ev: Evidence, src: str, anchors: Anchors | None = None) -> list[Fit]:
    """Every start's result (not only the best): the final ranking decides. Starts: the candidate as
    it stands, it refined with net and posts, it refined on the floor alone, and that refined with net
    and posts (a net at a wrongly assumed height may have bent the camera to fit it). ``anchors``: a
    person's marks, held in every refinement."""
    if theta0 is None or not plausible_camera(theta0):
        return []
    size = ev.size
    h = net.best_h(theta0, ev.lab, size, ev.top, net.H_COARSE, ev.floor)
    starts = [(theta0, h, "as is"), (refine(theta0, ev, h, RADII, anchors=anchors), h, "joint")]
    tf = refine(theta0, ev, None, RADII, floor_only=True, anchors=anchors)
    if tf is not None and plausible_camera(tf):
        hf = net.best_h(tf, ev.lab, size, ev.top, net.H_COARSE, ev.floor)
        starts += [(tf, hf, "floor"), (refine(tf, ev, hf, RADII, anchors=anchors), hf, "floor+joint")]
    out = []
    for t, hh, tag in starts:
        if t is None or not plausible_camera(t):
            continue
        hh = net.best_h(t, ev.lab, size, ev.top, np.round(np.arange(hh - 0.06, hh + 0.061, 0.01), 3), ev.floor)
        s, per, per_len, found = total(t, ev, hh)
        out.append(Fit(s, t, hh, {"per": per, "len": per_len, "feet_on": feet_on(t, ev.feet, size), "feet_all": feet_all(t, ev.feet, size),
                                  "net_contig": net.net_contig(t, ev.lab, size, ev.top, hh),
                                  "posts": [(int(a), round(float(c), 1), round(e, 2)) for a, b, c, d, e in found],
                                  "stage": tag, "src": src}))
    return out


def image_line(q, rng, idx=None, normal=None):
    """The straight image line through the points q of the most samples (idx: each point's sample;
    default one point each), with its normal within TAPE_DEG of ``normal`` when given (RANSAC, then a
    least-squares fit to its inliers): (unit normal n, c) with n·p + c = 0, and the inlier mask; None
    when q is too short."""
    if len(q) < 2:
        return None
    idx = np.arange(len(q)) if idx is None else idx
    best, most = None, 0
    for _ in range(ALT_TRIES):
        a, b = q[rng.choice(len(q), 2, replace=False)]
        L = np.linalg.norm(b - a)
        if L < ALT_SPAN_PX:
            continue
        n = np.array([a[1] - b[1], b[0] - a[0]]) / L
        if normal is not None and abs(n @ normal) < np.cos(np.radians(TAPE_DEG)):
            continue
        inl = np.abs(q @ n - n @ a) < ALT_LINE_PX
        k = len(np.unique(idx[inl]))
        if k > most:
            best, most = inl, k
    if best is None:
        return None
    vx, vy, x0, y0 = cv2.fitLine(q[best].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    n = np.array([-vy, vx], float)
    c = -(n @ [x0, y0])
    return n, c, np.abs(q @ n + c) < ALT_LINE_PX


def alternatives(theta, h, ev: Evidence, anchors: Anchors | None = None) -> list[np.ndarray]:
    """The fit with one floor line moved onto the nearest other straight stripe beside it (either side),
    the camera re-solved with the other lines held where they are: starts a refinement never reaches
    when a strong edge beside a line (a wall foot, a netting base) holds it there. Likewise the top tape
    moved onto the straight stripe along it, above or below, within TAPE_REACH_M, with the floor held:
    a court whose floor lies right but whose camera height is wrong puts its tape far off the net,
    beyond a refinement's reach. ``anchors``: a person's marks, held in every solve."""
    size, lab = ev.size, ev.lab
    pts, dirs, ids = net.samples(h)
    xy, ok = net.visible(theta, pts, ids, size, ev.top, ev.floor)
    if not ok.any():                              # a court out of view has no line to move
        return []
    xy, nrm, side, K, pts = xy[ok], normals(theta, pts, dirs, size)[ok], net.widths(theta, pts, dirs, ids, size)[ok], ids[ok], pts[ok]
    off, s = search(lab, xy, nrm, 4, side)
    held = s > MIN_STRIPE
    t = np.arange(-ALT_REACH, ALT_REACH + 1, 1.0)
    prof = stripe_profile(lab, xy, nrm, t, side)
    peak = (prof > MIN_STRIPE) & (prof >= np.roll(prof, 1, 1)) & (prof >= np.roll(prof, -1, 1))
    peak[:, [0, -1]] = False
    rng = np.random.default_rng(0)
    out = []

    def solve(sel, n, c, keep):                   # samples sel onto the image line n·p + c = 0, samples keep held
        if not keep.any():                        # nothing held: the camera is not pinned
            return
        P, Nn = pts[keep], nrm[keep]
        target = xy[keep] + off[keep, None] * Nn
        Q = pts[sel]
        x = least_squares(lambda x: np.r_[((project(x, P, size) - target) * Nn).sum(1), project(x, Q, size) @ n + c,
                                          _anchored(anchors, x, size)],
                          theta, loss="soft_l1", f_scale=SOFT, max_nfev=200).x
        if not plausible_camera(x):
            return
        x = refine(x, ev, net.best_h(x, lab, size, ev.top, net.H_COARSE, ev.floor), (6, 4), anchors=anchors)
        if x is not None and plausible_camera(x):
            out.append(x)

    tape = np.flatnonzero(K == NL)
    if len(tape) >= 8:
        reach = np.linalg.norm(project(theta, pts[tape] + [0, 0, TAPE_REACH_M], size) - xy[tape], axis=1)
        tt = np.arange(-np.ceil(reach.max()), np.ceil(reach.max()) + 1)
        pr = stripe_profile(lab, xy[tape], nrm[tape], tt, side[tape])
        pk = (pr > MIN_STRIPE) & (pr >= np.roll(pr, 1, 1)) & (pr >= np.roll(pr, -1, 1))
        pk &= (np.abs(tt) <= reach[:, None]) & (np.abs(tt) > side[tape, None] + 2)
        pk[:, [0, -1]] = False
        along = nrm[tape].mean(0) / np.linalg.norm(nrm[tape].mean(0))
        for sign in (-1, 1):
            row, col = np.nonzero(pk & (sign * tt > 0))
            line = image_line(xy[tape][row] + tt[col][:, None] * nrm[tape][row], rng, idx=row, normal=along)
            if line is not None and len(np.unique(row[line[2]])) >= ALT_SHARE * len(tape):
                solve(tape, line[0], line[1], (K < NL) & held)
    for k in range(NL):
        sel = np.flatnonzero(K == k)
        if len(sel) < 8:
            continue
        for sign in (-1, 1):
            cols = np.flatnonzero(sign * t > side[sel].max() + 2)       # past the line's own paint
            cols = cols if sign > 0 else cols[::-1]                     # nearest first
            pk = peak[np.ix_(sel, cols)]
            has = pk.any(1)
            if has.sum() < 8:
                continue
            q = xy[sel[has]] + t[cols[pk[has].argmax(1)]][:, None] * nrm[sel[has]]
            line = image_line(q, rng)
            if line is None or line[2].sum() < ALT_SHARE * len(sel):
                continue
            solve(sel, line[0], line[1], (K != k) & held)
    return out


def lens(theta, h, ev: Evidence):
    """(theta refit with its principal point free, floor hit of theta, floor hit of the refit). A
    cropped or stabilised video has its principal point off the centre, and the plain pinhole then
    cannot lay the near and far lines down at once."""
    def floor(t):
        _, per, ln = support(t, ev, h)
        return quality({"per": per, "len": ln, "feet_on": None}, ev.size)["floor"]
    t9 = refine(np.r_[theta[:7], 0.0, 0.0], ev, h, LENS_RADII)
    return t9, floor(theta), (floor(t9) if t9 is not None else -np.inf)
