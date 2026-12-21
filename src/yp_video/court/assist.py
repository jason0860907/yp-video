"""A person's court marks aligned onto the floor's paint, guarded against snapping to a neighbouring line.

A person marks a camera position's landmarks; their taps are some px off. The camera solved from the marks
starts v1's own fit (fit_all -> distinct -> reseat -> decide) on the position's evidence (court/evidence.py),
with every mark in the frame held as an anchor: one residual pair per mark, (its landmark's projection -
the mark) / SIGMA_PX. Geometry and v1's own rules only (no colours, no venue cases). Per position:

  0. No lines, no snap (first). Each mark sits on two painted lines (its own and the side line). Along
     each, within REACH_M of the mark, samples are looked at for a stripe within MOVED_PX of where the
     marks' camera puts them. A mark with neither line striped on >= PAINT_SHARE of its samples has no
     paint near it -> "marks": the person's marks as they are.
  1. "aligned" when the pick stands on the floor's paint (length-weighted floor hit >= judge.MIN_FLOOR),
     the scene does not contradict it (judge.impossible) and no mark lies past MOVED_PX of its landmark.
  2. "marks" when there is no fit or the floor's paint does not hold it.
  3. "review" when the scene contradicts the pick or a mark moved past MOVED_PX: the person's marks are
     kept and the moved ones named for them to look at again.
``marks_contradict`` says the court the marks give is itself one the scene contradicts.

Measured on 203 accepted, judged-right sideline positions with every mark moved 10 / 20 px
(court-net-model-20261220 f0_anchor.py, README 「F0 防誤吸」): aligned and right 94 / 85 %, aligned and
wrong 0.7 % (20–47 px off), the rest marks or review; plain v1 from the marks: 5.4 / 9.4 % wrong.
"""

from __future__ import annotations

from typing import Literal, NamedTuple

import cv2
import numpy as np

from yp_video.court import autocal, geometry, net, paint
from yp_video.court.annotations import OUTSIDE_FRAME, Calibration
from yp_video.court.evidence import PositionEvidence
from yp_video.court.fit import (
    Anchors,
    Evidence,
    Fit,
    feet_all,
    feet_on,
    fit_all,
    quality,
)
from yp_video.court.geometry import COURT_LENGTH, COURT_WIDTH, LANDMARKS
from yp_video.court.judge import MIN_FLOOR, decide, distinct, impossible, reseat
from yp_video.court.pinhole import cam_from_hom, depth, hom_of, normals, project
from yp_video.court.stripes import MIN_STRIPE, search

SIGMA_PX = 5.0         # px at 1920 wide: how far a mark lies from its landmark (1 sd)
MOVED_PX = 30.0        # px at 1920 wide: a mark the alignment moves past this is asked about again
REACH_M = 1.5          # rule 0 looks along a mark's lines this far from it
PAINT_SHARE = 0.25     # ... and wants a stripe on this share of a line's samples there

Mode = Literal["aligned", "marks", "review"]


class Assisted(NamedTuple):
    mode: Mode
    #: aligned: the marks where the aligned court puts their landmarks; otherwise the person's own.
    calibration: Calibration
    #: review: the floor marks the alignment moved past MOVED_PX.
    moved: list[str]
    #: The court the marks give is one the scene contradicts.
    marks_contradict: bool
    #: The pick's length-weighted floor hit (None without a pick).
    floor: float | None


def assist(calibration: Calibration, ev: PositionEvidence | None) -> Assisted:
    """The calibration's floor marks aligned on ``ev`` (None: no evidence kept) — or, when that cannot be
    trusted, the marks as they are (see the module)."""
    floor = {k: p for k, p in calibration.points.items() if k in LANDMARKS}

    def kept(mode: Mode = "marks", moved=(), contradict=False, hit=None) -> Assisted:
        return Assisted(mode, calibration, list(moved), contradict, hit)

    if ev is None or len(floor) < geometry.MIN_POINTS:
        return kept()
    # The marks are normalised: aligned at the evidence's own size (its width rounded as the court frames
    # were kept), unless the evidence is of another frame shape.
    size = w, h = ev.bg.shape[1], ev.bg.shape[0]
    fw, fh = calibration.frame_size
    if abs(fw / fh - w / h) > autocal.ASPECT_TOL * w / h:
        return kept()
    names = list(floor)
    court = np.array([LANDMARKS[k] for k in names], float)
    img = np.array([[x * w, y * h] for x, y in floor.values()])
    seen = (img[:, 0] >= 0) & (img[:, 0] < w) & (img[:, 1] >= 0) & (img[:, 1] < h)
    if seen.sum() < geometry.MIN_POINTS:
        return kept()
    # The marks' camera from the marks in the frame, their error measured in px where it arises (a
    # mark past the edge is a guess: no start, no anchor).
    H, _ = cv2.findHomography(court[seen], img[seen], 0)
    th0 = cam_from_hom(H, size) if H is not None and abs(np.linalg.det(H)) > 1e-12 else None
    if th0 is None:
        return kept()
    fe = autocal.evidence(ev.bg, ev.top, ev.boxes, ev.scores, ev.feet)[0]
    sc = w / 1920
    named = np.c_[_as_seen(th0, court, img, seen, size), np.zeros(len(names))]
    h0 = net.best_h(th0, fe.lab, size, fe.top, net.H_COARSE, fe.floor)
    marks_fit = Fit(0.0, th0, h0, {"feet_on": feet_on(th0, fe.feet, size), "feet_all": feet_all(th0, fe.feet, size)})
    contradict = impossible(marks_fit, size, fe.feet) is not None
    if any(v is False for v in _paint_near(th0, fe, named[seen][:, :2], MOVED_PX * sc)):
        return kept(contradict=contradict)
    anchors = Anchors(named[seen], img[seen], 1.0 / (SIGMA_PX * sc))
    fits = fit_all(th0, fe, "marks", anchors=anchors)
    if not fits:
        return kept(contradict=contradict)
    fits = reseat(distinct(fits, size, px=3), fe, anchors=anchors)
    pick = decide(fits, size, fe.top, fe.feet).pick
    if pick is None:
        return kept(contradict=contradict)
    hit = round(float(quality(pick.info, size)["floor"]), 3)
    if hit < MIN_FLOOR:
        return kept(contradict=contradict, hit=hit)
    moved = _moved(pick.theta, named[seen], img[seen], size)
    far = [k for k, m in zip([k for k, v in zip(names, seen) if v], moved) if m > MOVED_PX * sc]
    if far or impossible(pick, size, fe.feet) is not None:
        return kept("review", far, contradict, hit)
    # Each landmark where the aligned court puts it; one the frame's marks cannot hold (past OUTSIDE_FRAME, or
    # behind the camera) is left out rather than kept where the person had to guess it.
    xy = project(pick.theta, named, size) / (w, h)
    held = (depth(pick.theta, named) > 0) & (np.abs(xy - 0.5) <= 0.5 + OUTSIDE_FRAME).all(1)
    points = {k: p for k, p in calibration.points.items() if k not in LANDMARKS} \
        | {k: (float(x), float(y)) for k, (x, y), ok in zip(names, xy, held) if ok}
    aligned = Calibration.model_validate({**calibration.model_dump(), "points": points})
    return Assisted("aligned", aligned, [], contradict, hit)


def _as_seen(theta, court: np.ndarray, marks: np.ndarray, seen: np.ndarray, size) -> np.ndarray:
    """The marks' landmarks named as camera ``theta`` names the court (by the marks in the frame):
    cam_from_hom lays the court out as geometry does, which may be one of the court's symmetries of the
    person's own naming."""
    H = hom_of(theta, size)
    s = min(paint.SYMMETRIES, key=lambda s: np.linalg.norm(
        cv2.perspectiveTransform(court[seen].reshape(-1, 1, 2), H @ s).reshape(-1, 2) - marks[seen], axis=1).max())
    return (np.c_[court, np.ones(len(court))] @ s.T)[:, :2]


def _moved(theta, world: np.ndarray, marks: np.ndarray, size) -> np.ndarray:
    """Each mark's distance to its landmark's projection, the court taken at the symmetry closest to the
    marks (the paint cannot tell the court's symmetries apart)."""
    H = hom_of(theta, size)
    d = [np.linalg.norm(cv2.perspectiveTransform(world[:, :2].reshape(-1, 1, 2), H @ s).reshape(-1, 2) - marks, axis=1)
         for s in paint.SYMMETRIES]
    return min(d, key=lambda v: v.max())


def _lines_through(c) -> list[np.ndarray]:
    """Court points along each painted line through landmark ``c`` within REACH_M of it."""
    x, y = c
    steps = np.arange(-REACH_M, REACH_M + 1e-9, 0.25)
    return [np.c_[np.clip(x + steps, 0, COURT_LENGTH), np.full_like(steps, y)],
            np.c_[np.full_like(steps, x), np.clip(y + steps, 0, COURT_WIDTH)]]


def _paint_near(theta, ev: Evidence, court: np.ndarray, radius: float) -> list[bool | None]:
    """Per mark: whether one of its lines shows a stripe within ``radius`` px on >= PAINT_SHARE of its
    samples near it (None: too few of them in view to say)."""
    w, h = ev.size
    out = []
    for c in court:
        seen_any = found = False
        for q in _lines_through(c):
            q = np.unique(q, axis=0)
            P = np.c_[q, np.zeros(len(q))]
            dirs = np.tile(np.r_[(q[-1] - q[0]) / max(np.linalg.norm(q[-1] - q[0]), 1e-9), 0.0], (len(q), 1))
            xy = project(theta, P, ev.size)
            ok = (depth(theta, P) > 0.5) & (xy[:, 0] > 2) & (xy[:, 0] < w - 3) & (xy[:, 1] > ev.top) & (xy[:, 1] < h - 3)
            if ok.sum() < 3:
                continue
            seen_any = True
            _, s = search(ev.lab, xy[ok], normals(theta, P, dirs, ev.size)[ok], radius,
                          net.widths(theta, P, dirs, np.zeros(len(q), int), ev.size)[ok])
            found |= bool((s > MIN_STRIPE).mean() >= PAINT_SHARE)
        out.append(found if seen_any else None)
    return out
