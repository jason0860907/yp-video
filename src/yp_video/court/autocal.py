"""Auto-calibrating every camera position of a video.

The frames sampled over the video are split into camera positions (moves.settle). Each
position is calibrated on its own (first pass: every hypothesis, refined against floor paint,
net tapes and posts, ranked and judged), then again with the video's other positions carried
over and voting, and with courts already settled in the same folder as extra starts (second
pass). An accepted position's court is refit with its principal point free (fit.lens). A
position asked about goes to a person, with the reason, and — when two courts are equally
likely — both of them.

Images are taken at height 1080, keeping their aspect (the px constants are set there);
every point handed out is normalised to the frame.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from typing import Literal, NamedTuple

import cv2
import numpy as np

from yp_video.court import geometry, moves, paint
from yp_video.court.evidence import PositionEvidence
from yp_video.court.fit import Evidence, Fit, fit_all, lens, refine, support
from yp_video.court.ground import ground_points
from yp_video.court.hypotheses import paint_candidates, vp_hypotheses
from yp_video.court.judge import Decision, agree, decide, distinct, reseat
from yp_video.court.net import post_blobs, post_starts, vertical_segments
from yp_video.court.pinhole import (
    cam_from_hom,
    center,
    hom_of,
    plausible_camera,
    project,
)
from yp_video.court.stripes import floor_mask, paint_map, region_segments

HEIGHT = 1080          # images are calibrated at this height
BG_FRAMES = 12         # frames stacked per position into its empty-court background
PAINT_SCREEN, VP_SCREEN, KEEP = 30, 30, 12
POST_KEEP = 2          # starts from the posts kept apart: their floor support may trail the paint's
SCREEN_RADII = (20, 12, 8)
SCREEN_NET_H = 2.24
FIRST_KEEP = 12        # first-pass fits handed to the second pass
PP_GAIN = 0.10         # lens: the refit is kept when its floor hit is up by this
ASPECT_TOL = 0.01      # a seed from a frame of another shape is not this camera's
WORKERS = 4

ReasonCode = Literal["ambiguous", "contradiction", "paint_missing", "no_net", "net_out_of_view", "moving", "no_fit"]

#: Why a position is asked about, by the start of the decision's reason.
_REASONS: tuple[tuple[str, ReasonCode], ...] = (
    ("ambiguous", "ambiguous"),
    ("positions disagree", "ambiguous"),
    ("every court contradicts the scene", "contradiction"),
    ("positions favour", "contradiction"),
    ("positions agree", "contradiction"),          # asked: "… on a court this view does not hold"
    ("paint missing under the court", "paint_missing"),
    ("no net where the court puts it", "no_net"),
    ("net out of view", "net_out_of_view"),
    ("no fit", "no_fit"),
)


class Seed(NamedTuple):
    """A court settled in another video of the folder, as a camera: an extra start."""
    match_id: str
    theta: np.ndarray


@dataclass
class CameraPosition:
    decision: Literal["accept", "ask"]
    reason: str
    reason_code: ReasonCode | None
    guides: list[paint.Segment]
    points: dict[geometry.FloorLandmark, paint.Point]
    rival: dict | None
    net_image: list[paint.Point]
    theta: list[float]
    share: float


@dataclass
class AutoCourt:
    frame_size: tuple[int, int]
    positions: list[CameraPosition]
    spans: list[dict]
    main: int
    #: What each position was calibrated on (court/evidence.py), in positions' order; not serialised.
    evidence: list[PositionEvidence] = field(default_factory=list, repr=False)


def to_json(court: AutoCourt) -> dict:
    """The court as identify ships it: everything but the evidence, points rounded to 1e-4."""
    def r(p):
        return [round(float(v), 4) for v in p]
    def lines(gs):
        return [[r(a), r(b)] for a, b in gs]
    def marks(ps):
        return {k: r(v) for k, v in ps.items()}
    positions = []
    for p in court.positions:
        d = asdict(p)
        d.update(guides=lines(p.guides), points=marks(p.points), net_image=[r(q) for q in p.net_image],
                 theta=[round(float(v), 6) for v in p.theta], share=round(float(p.share), 4),
                 rival=None if p.rival is None else {"guides": lines(p.rival["guides"]), "points": marks(p.rival["points"])})
        positions.append(d)
    return {"frame_size": list(court.frame_size), "positions": positions,
            "spans": [{"start": round(float(s["start"]), 3), "position": int(s["position"])} for s in court.spans],
            "main": int(court.main)}


def reason_code(decision: Decision) -> ReasonCode | None:
    if decision.decision == "ACCEPT":
        return None
    for prefix, code in _REASONS:
        if decision.why.startswith(prefix):
            return code
    raise ValueError(f"no reason code for: {decision.why}")


def working_size(frame_size: tuple[int, int]) -> tuple[int, int]:
    """The size a frame is calibrated at: height HEIGHT, its aspect kept (cameras are in its px)."""
    w, h = frame_size
    return (int(w * HEIGHT / h), HEIGHT)


def scaled(image: np.ndarray) -> np.ndarray:
    """The image at its working size."""
    h, w = image.shape[:2]
    return image if h == HEIGHT else cv2.resize(image, working_size((w, h)), interpolation=cv2.INTER_AREA)


def seeds_from_calibrations(cals: list[dict], size: tuple[int, int]) -> list[Seed]:
    """Cameras of courts settled in other videos: ``cals`` [{match_id, frame_size, segments: [{start,
    points}]}] (points normalised, by landmark). One of another frame shape, or a segment with fewer
    than four floor points, gives none."""
    out = []
    for cal in cals:
        fw, fh = cal["frame_size"]
        if abs(fw / fh - size[0] / size[1]) > ASPECT_TOL * size[0] / size[1]:
            continue
        for seg in cal["segments"]:
            floor = {k: tuple(v) for k, v in seg["points"].items() if k in geometry.LANDMARKS}
            if len(floor) < geometry.MIN_POINTS:
                continue
            try:
                to_image = np.array(geometry.fit(floor).court_to_image)
            except geometry.FitError:
                continue
            theta = cam_from_hom(np.diag([size[0], size[1], 1.0]) @ to_image, size)
            if theta is not None:
                out.append(Seed(cal["match_id"], theta))
    return out


def evidence(bg, top, boxes, scores, feet) -> tuple[Evidence, np.ndarray | None, np.ndarray]:
    """A position's evidence, the court-colour region (or None) and the padded posts' blobs."""
    h, w = bg.shape[:2]
    fm = floor_mask(bg, boxes, scores)
    floor, region = fm if fm is not None else (None, None)
    blobs = post_blobs(bg)
    segs = np.r_[vertical_segments(bg), blobs[:, :4]]
    return Evidence(paint_map(bg, top), segs, (w, h), top, floor, boxes, scores, feet), region, blobs


def _screen(starts, ev: Evidence):
    """Each start refined on the floor alone, scored: [(score, theta, None, src)]."""
    out = []
    for src, th in starts:
        if th is None:
            continue
        tf = refine(th, ev, None, SCREEN_RADII, floor_only=True)
        if tf is not None and plausible_camera(tf):
            out.append((support(tf, ev, SCREEN_NET_H)[0], tf, None, src))
    return out


def calibrate_position(bg, top, boxes, scores, feet) -> list[Fit]:
    """First pass over one position's background (``top``: px above which nothing is floor): every
    hypothesis (paint line pairs, vanishing points, posts) screened on the floor, the best distinct few
    and paint.py's own pick refined from four starts each, the lead re-seated; the other splits of the
    floor's lines only for a view still asked about. The fits, best first."""
    ev, region, blobs = evidence(bg, top, boxes, scores, feet)
    size = ev.size
    extra = region_segments(region)
    cands = paint_candidates(bg, top, ev.floor, extra)
    hyps = vp_hypotheses(bg, top, ev.floor, extra)
    screened = _screen([("paint", cam_from_hom(c["hom"], size)) for c in cands[:PAINT_SCREEN]]
                       + [("vp", th) for _, th, _ in (hyps[0] if hyps else [])[:VP_SCREEN]], ev)
    from_posts = _screen([("posts", th) for th in post_starts(blobs, size)], ev)
    pick = next((c for c in cands if c["plausible"]), None)
    own = cam_from_hom(pick["hom"], size) if pick else None           # paint.py's own pick always stays
    pool = ([(np.inf, own, None, "paint pick")] if own is not None else []) + distinct(screened, size, n=KEEP) \
        + distinct(from_posts, size, n=POST_KEEP)
    fits = distinct([f for _, th0, _, src in pool for f in fit_all(th0, ev, src)], size, px=3)
    fits = reseat(fits, ev)
    if decide(fits, size, top, feet).decision != "ACCEPT" and len(hyps) > 1:
        more = distinct(_screen([("vp split", th) for split in hyps[1:] for _, th, _ in split[:VP_SCREEN]], ev), size, n=KEEP)
        fits = distinct(fits + [f for _, th0, _, src in more for f in fit_all(th0, ev, src)], size, px=3)
        fits = reseat(fits, ev)
    return fits


def reseed(first: list[Fit], ev: Evidence, bg, seeds: list[Seed], others) -> Decision:
    """Second pass over one position. ``seeds``: extra starts; ``others``: (name, court homography,
    accepted, background) of the video's other positions as the first pass left them, each carried here
    (moves.carry) as a start and as a vote (judge.agree)."""
    size = ev.size
    fits = list(first[:FIRST_KEEP])
    for s in seeds:
        fits += fit_all(s.theta, ev, f"seed {s.match_id}")
    votes = []
    for name, hom, accepted, bg_other in others:
        H = moves.carry(hom, bg_other, bg)
        th = cam_from_hom(H, size) if H is not None else None
        if th is None:
            continue
        carried = fit_all(th, ev, f"carry {name}")
        fits += carried
        if carried:                                     # the carry is off by up to ~35 px: vote where it settles here
            H = hom_of(max(carried, key=lambda f: f[0])[1], size)
        th0 = cam_from_hom(np.asarray(hom), size)
        votes.append((name, H, 1.0 if accepted else 0.5, center(th0) if th0 is not None else None))
    # this view's own decision over its own candidates, the carried ones kept apart: a carried court
    # settling on one of them must not take its place there as a duplicate
    own = decide(distinct([f for f in fits if not f[3]["src"].startswith("carry")], size, px=3), size, ev.top, ev.feet)
    fits = distinct(fits, size, px=3)
    return agree(own, decide(fits, size, ev.top, ev.feet), fits, votes, size, ev.top, ev.feet)


def _oriented(hom, size):
    """The court laid out as geometry names it, and the symmetry taking it there."""
    o = paint.oriented(hom, size)
    if o is None:
        return hom, np.eye(3)
    s = next(s for s in paint.SYMMETRIES if np.allclose(hom @ s, o[0]))
    return o[0], s


def _norm(p, size):
    return round(float(p[0]) / size[0], 4), round(float(p[1]) / size[1], 4)


def _court(hom, floor_segs, size) -> dict:
    """A court as a person is shown it: guides along the paint found on its lines, and its landmarks."""
    hom_o, _ = _oriented(hom, size)
    guides = [(_norm(a, size), _norm(b, size)) for a, b in paint.paint_in_view(hom_o, floor_segs, size)]
    return {"guides": guides, "points": paint.landmarks(hom_o, size)}


def camera_position(D: Decision, theta, floor_segs, size, share) -> CameraPosition:
    """A decided position as handed out: an accepted court or the main answer of two equally likely
    ones carries guides, points and the net's image; the rival is the other answer."""
    code = reason_code(D)
    if D.pick is None or code not in (None, "ambiguous"):
        return CameraPosition("ask", D.why, code, [], {}, None, [], [], share)
    hom = hom_of(theta, size)
    court = _court(hom, floor_segs, size)
    _, s = _oriented(hom, size)
    h = D.pick[2]
    ends = [s @ [9.0, y, 1.0] for y in (0.0, geometry.COURT_WIDTH)]          # the sidelines' net ends, as theta names them
    net = project(np.asarray(theta), np.array([[e[0] / e[2], e[1] / e[2], z] for z in (h, 0.0) for e in ends]), size)
    rival = _court(D.rival, floor_segs, size) if code == "ambiguous" and D.rival is not None else None
    return CameraPosition("accept" if code is None else "ask", D.why, code, court["guides"], court["points"], rival,
                          [_norm(p, size) for p in net], [float(x) for x in theta], share)


def _finish(D: Decision, ev: Evidence):
    """The court kept: an accepted one refit with its principal point free when that puts clearly more
    of the floor's paint under its lines."""
    if D.pick is None:
        return None
    theta = D.pick[1]
    if D.decision == "ACCEPT":
        t9, before, after = lens(theta, D.pick[2], ev)
        if t9 is not None and after >= before + PP_GAIN:
            return t9
    return theta


def _first(args):
    return calibrate_position(*args)


def calibrate(frames, records, masks, frame_size, seeds: list[Seed], more) -> AutoCourt:
    """Every camera position of a video. ``frames``: [(frame number, time s, image BGR)] sampled over
    the video; ``records``/``masks``: its tracklets and their silhouettes (tracklets.store);
    ``frame_size``: the video's (width, height); ``seeds``: courts settled in the same folder;
    ``more(times)``: the video's frames at those times, as ``frames`` (moves.settle). A position's
    share counts the sampled frames only."""
    sampled = {f for f, _, _ in frames}
    frames, labels, kept, homes = moves.settle([(f, t, scaled(im)) for f, t, im in frames],
                                               lambda times: [(f, t, scaled(im)) for f, t, im in more(times)])
    numbers = [f for f, _, _ in frames]
    times = [t for _, t, _ in frames]
    images = [im for _, _, im in frames]
    size = images[0].shape[1::-1]
    base = np.array([f in sampled for f in numbers])
    if not kept:
        moving = CameraPosition("ask", "the camera never stays still", "moving", [], {}, None, [], [], 1.0)
        return AutoCourt(tuple(frame_size), [moving], [{"start": 0.0, "position": 0}], 0)
    spans = moves.spans(homes, kept, times)
    starts = np.array([s for s, _ in moves.spans(homes, kept, numbers)])
    owner = [p for _, p in spans]
    w, h = frame_size
    fr = np.concatenate([np.asarray(r["frames"]) for r in records]) if records else np.empty(0, int)
    boxes = np.array([b for r in records for b in r["boxes"]], np.float64).reshape(-1, 4) / [w, h, w, h]
    scores = np.array([s for r in records for s in r["scores"]], np.float64)
    feet, feet_fr = ground_points(records, masks, frame_size)
    def at(f):
        return np.array([owner[i] for i in np.searchsorted(starts, f, side="right") - 1], int).reshape(-1)

    inputs = []
    for p, k in enumerate(kept):
        idx = np.flatnonzero(np.array(labels) == k)
        sub = idx[np.linspace(0, len(idx) - 1, min(BG_FRAMES, len(idx))).astype(int)]
        bg = np.median(np.stack([images[i] for i in sub]), axis=0).astype(np.uint8)
        own = at(fr) == p
        b, s = boxes[own], scores[own]
        top = (paint.floor_top(b, s) if (s > paint.FEET_SCORE).any() else 0.3) * size[1]
        inputs.append((bg, top, b, s, feet[at(feet_fr) == p], base[idx].sum() / base.sum()))
    args = [(bg, top, b, s, f) for bg, top, b, s, f, _ in inputs]
    if len(args) == 1:
        firsts = [calibrate_position(*args[0])]
    else:
        with ProcessPoolExecutor(min(len(args), WORKERS), mp_context=get_context("spawn")) as ex:
            firsts = list(ex.map(_first, args))

    decisions = [decide(fits, size, top, f) for fits, (_, top, _, _, f, _) in zip(firsts, inputs)]
    positions = []
    for p, (bg, top, b, s, f, share) in enumerate(inputs):
        ev, _, _ = evidence(bg, top, b, s, f)
        others = [(f"P{o + 1}", hom_of(decisions[o].pick[1], size), decisions[o].decision == "ACCEPT", inputs[o][0])
                  for o in range(len(inputs)) if o != p and decisions[o].pick is not None]
        D = reseed(firsts[p], ev, bg, seeds, others) if seeds or others else decisions[p]
        theta = _finish(D, ev)
        positions.append(camera_position(D, theta, paint.segments(bg, top), size, share))
    ends = [s for s, _ in spans[1:]] + [times[-1]]
    held = np.zeros(len(kept))
    for (start, p), end in zip(spans, ends):
        held[p] += end - start
    return AutoCourt(tuple(frame_size), positions, [{"start": s, "position": p} for s, p in spans], int(np.argmax(held)),
                     [PositionEvidence(bg, top, b, s, f) for bg, top, b, s, f, _ in inputs])
