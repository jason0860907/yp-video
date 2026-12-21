"""Deciding a camera position's court, and whether to trust it.

Each rule is a contradiction with the scene or a tie the evidence cannot break, never a
guess about the venue: courts that contradict the scene are struck; two courts apart that
score alike are asked about unless the net, one floor line or the posts tell them apart;
the video's other camera positions vote (agree).
"""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from yp_video.court import fit as F
from yp_video.court import net, paint
from yp_video.court.fit import Evidence, Fit, quality
from yp_video.court.geometry import COURT_LENGTH, COURT_WIDTH, LANDMARKS
from yp_video.court.net import NL
from yp_video.court.pinhole import center, hom_of

AMBIGUOUS = 0.85
NO_NET = 0.40          # a volleyball court has a net on its centre line ...
NET_SEEN = 0.10        # ... checked when the court puts its tape across ≥ this × width
MIN_FLOOR = 0.40       # length-weighted floor hit: below it the paint contradicts the court
MIN_FEET_ALL = 0.5     # most people standing in view stand on the court filmed
MIN_FEET_ON = 0.85     # the players near the court stand on it (fit.feet_on)
FAR_PX = 30            # two courts whose lines inside the frame lie this far apart (90th percentile) are different answers
SAME_COURT_PX = 60     # two accepted positions this close agree on the court, differing in precision
NET_DECIDES = 0.1      # two courts scoring alike: the one whose top tape runs on as one line by this much more wins ...
NET_OK = 0.5           # ... when its own tape does run on (a tape found, not just the less bad of two misses)
FEET_TOL = 0.02        # a re-seated court holds the players' feet as well as its lead, within this (one player in 50)
NET_CLEAR = 0.3        # against a court the scene already contradicts, only a tape this much more on one line settles it
SAME_PLACE_M = 0.5     # two camera positions of one video whose cameras stand this close stand on one tripod
LINE_DECIDES = 0.5     # two courts scoring alike and apart on one floor line only: the one whose line hits paint by this much more wins
MIN_CAM_H = 0.5        # m: the phone stands outside the court, off the floor
MIN_HALF, HALF_SEEN = 0.05, 0.3   # a half that is ≥ 30 % in view holds ≥ 5 % of the players' feet
ALTS = 3               # runners-up kept for the result


class Decision(NamedTuple):
    """``alts``: up to ALTS runners-up apart from the pick and each other, as
    {"fit", "struck" (why it contradicts the scene, or None), "ratio" (score against the pick's), "tag"}.
    ``rival``: for a court asked about because another one is as likely, that other court's homography
    (the strongest not contradicting the scene, or the other camera positions' court); else None."""
    decision: str
    why: str
    pick: Fit | None
    alts: list[dict]
    rival: np.ndarray | None = None


def deviation(a, b, size) -> float:
    """Mean px distance of the court's landmarks in view (per a), b at its closest symmetry."""
    court = np.array(list(LANDMARKS.values()), np.float64).reshape(-1, 1, 2)
    pa = cv2.perspectiveTransform(court, a).reshape(-1, 2)
    w, h = size
    view = (pa[:, 0] > -0.1 * w) & (pa[:, 0] < 1.1 * w) & (pa[:, 1] > -0.1 * h) & (pa[:, 1] < 1.1 * h)
    if view.sum() < 3:
        view[:] = True
    return min(float(np.linalg.norm(pa[view] - cv2.perspectiveTransform(court, b @ s).reshape(-1, 2)[view], axis=1).mean())
               for s in paint.SYMMETRIES)


def distinct(fits, size, px=15, n=None) -> list[Fit]:
    """Best first, each kept only when deviation > px from every one kept (at most n)."""
    keep = []
    for f in sorted(fits, key=lambda x: -x[0]):
        H = hom_of(f[1], size)
        if all(deviation(H, hom_of(k[1], size), size) > px for k in keep):
            keep.append(f)
        if n and len(keep) >= n:
            break
    return keep


def apart(a, b, size, top) -> float:
    """How far apart two courts' lines lie inside the frame (below the floor top, as a's lines fall):
    the 90th percentile px distance, b at its closest symmetry. Off-screen differences do not count;
    a corner off by much while the rest agrees does (a mean would dilute it)."""
    pts = net.floor_samples()[0]
    pa = cv2.perspectiveTransform(pts[:, :2].reshape(-1, 1, 2), a).reshape(-1, 2)
    w, h = size
    v = (pa[:, 0] > 0) & (pa[:, 0] < w) & (pa[:, 1] > top) & (pa[:, 1] < h)
    if v.sum() < 10:
        return deviation(a, b, size)
    return min(float(np.percentile(np.linalg.norm(pa[v] - cv2.perspectiveTransform(pts[v, :2].reshape(-1, 1, 2), b @ s).reshape(-1, 2), axis=1), 90))
               for s in paint.SYMMETRIES)


def halves(H, feet, size) -> dict:
    """How much of each half (x < 9, x > 9) the image shows, and the share of the on-court feet
    (±1 m) standing in the emptier half: both teams play."""
    w, h = size
    gx, gy = np.meshgrid(np.linspace(0.25, 17.75, 36), np.linspace(0.25, 8.75, 18))
    g = np.c_[gx.ravel(), gy.ravel()]
    p = cv2.perspectiveTransform(g.reshape(-1, 1, 2), H).reshape(-1, 2)
    inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    seen = [float(inside[g[:, 0] < 9].mean()), float(inside[g[:, 0] > 9].mean())]
    if len(feet) < 20:
        return {"seen": seen, "min_half": None}
    c = cv2.perspectiveTransform((feet * np.asarray(size, float)).reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    m = F.FEET_MARGIN
    on = (c[:, 0] > -m) & (c[:, 0] < 18 + m) & (c[:, 1] > -m) & (c[:, 1] < 9 + m)
    if on.sum() < 10:
        return {"seen": seen, "min_half": 0.0}
    left = float((c[on, 0] < 9).mean())
    return {"seen": seen, "min_half": min(left, 1 - left)}


def impossible(fit, size, feet) -> str | None:
    """Why this court cannot be the real one (None: it can). Each reason is a contradiction with the
    scene, not weak evidence: the phone stands inside the court or on the floor; most players stand off
    the court, or most of everyone in view does; one half of the court, though in view, holds (almost)
    none of the players."""
    _, th, _, inf = fit
    cx, cy, cz = center(th)
    if (0 < cx < 18 and 0 < cy < 9) or abs(cz) < MIN_CAM_H:
        return f"camera in an impossible place ({cx:.1f}, {cy:.1f}, {abs(cz):.1f} m)"
    if inf["feet_on"] is not None and inf["feet_on"] < MIN_FEET_ON:
        return f"players not on the court (feet {inf['feet_on']:.2f})"
    if inf["feet_all"] is not None and inf["feet_all"] < MIN_FEET_ALL:
        return f"most people off the court (feet {inf['feet_all']:.2f} of all)"
    hv = halves(hom_of(th, size), feet, size)
    if hv["min_half"] is not None and min(hv["seen"]) >= HALF_SEEN and hv["min_half"] < MIN_HALF:
        return f"one half empty (half {hv['min_half']:.2f}, seen {min(hv['seen']):.2f})"
    return None


def tag_of(fit, size, ratio=None) -> str:
    q = quality(fit[3], size)
    return (f"floor {q['floor']:.2f} net {q['net']:.2f} feet {q['feet_on'] if q['feet_on'] is None else round(q['feet_on'], 2)}"
            + (f" runner-up {ratio:.2f}" if ratio is not None else ""))


def grounded(inf, size) -> bool:
    """The court stands where the image puts one: its paint lies under it, or, in a venue whose inner
    lines barely show, its net does (the top tape runs on as one line and a post stands where the court
    puts it)."""
    return quality(inf, size)["floor"] >= MIN_FLOOR or ((inf["net_contig"] or 0) >= NET_OK and len(inf["posts"]) > 0)


def odd_line(f, g, size, top) -> int | None:
    """The one floor line on which courts f and g lie apart (its samples in view FAR_PX apart, 90th
    percentile), every other in view lying within FAR_PX; None when they part on none or several."""
    P, _, K = net.floor_samples()
    q = P[:, :2].reshape(-1, 1, 2).astype(float)
    a = cv2.perspectiveTransform(q, hom_of(f[1], size)).reshape(-1, 2)
    b = cv2.perspectiveTransform(q, hom_of(g[1], size)).reshape(-1, 2)
    w, h = size
    seen = (a[:, 0] >= 0) & (a[:, 0] < w) & (a[:, 1] >= top) & (a[:, 1] < h)
    gap = np.linalg.norm(a - b, axis=1)
    far = [k for k in range(NL) if (seen & (K == k)).any() and np.percentile(gap[seen & (K == k)], 90) > FAR_PX]
    return far[0] if len(far) == 1 else None


def beats(f, g, size, top, struck=False, alike=True) -> bool:
    """Court f wins over g, which scores alike: f's top tape runs on as one line by NET_DECIDES more;
    when the tapes do not tell, the two lying apart on one floor line only (odd_line), f's line lies on
    paint and g's, LINE_DECIDES less, does not; failing both, f alone stands both posts. Against a
    ``struck`` court (the scene contradicts it, yet it scores alike: a confusing scene) only a tape
    running on NET_CLEAR better settles it, or the posts. Nothing wins over a struck court scoring well
    above f (not ``alike``: beyond 1/AMBIGUOUS of it): the paint is then some other court's, not f's."""
    if struck and not alike:
        return False
    a, b = f[3]["net_contig"], g[3]["net_contig"]
    if a is not None and b is not None and abs(a - b) >= (NET_CLEAR if struck else NET_DECIDES) and max(a, b) >= NET_OK:
        return a > b
    if not struck and (k := odd_line(f, g, size, top)) is not None and f[3]["per"].get(k, 0) - g[3]["per"].get(k, 0) >= LINE_DECIDES:
        return True
    def both(x):
        return len({p[0] for p in x[3]["posts"]}) == 2
    return both(f) and not both(g)


def decide(fits, size, top, feet) -> Decision:
    """The answer and whether to trust it. Courts that contradict the scene (impossible) are struck
    first. Among the rest, a court scoring nearly as well as the best (AMBIGUOUS) and apart from it
    inside the frame takes its place when it beats it. Asked about when the answer's paint or net
    evidence is weak, when its net lies wholly out of the frame (the floor's lines seen without it fit
    more than one court), or when a court apart from it, struck or not, scores nearly as well and is not
    beaten: two courts scoring alike mean a confusing scene."""
    if not fits:
        return Decision("ASK", "no fit", None, [])
    why_not = [impossible(f, size, feet) for f in fits]
    ok = [f for f, w in zip(fits, why_not) if w is None]
    def hom(f):
        return hom_of(f[1], size)
    def far(f, g):
        return apart(hom(g), hom(f), size, top) > FAR_PX
    pick = ok[0] if ok else fits[0]
    for f in ok[1:]:
        if f[0] >= AMBIGUOUS * ok[0][0] and far(f, pick) and beats(f, pick, size, top):
            pick = f
    alts = []
    for f, w in zip(fits, why_not):
        if f is not pick and far(f, pick) and all(far(f, a[0]) for a in alts):
            alts.append((f, w))
        if len(alts) == ALTS:
            break
    base = min(pick[0], pick[3].get("lead", pick[0]))      # a court re-seated a little is weighed at its lead's score
    rivals = [f for f in fits if f is not pick and base > 0 and f[0] / base >= AMBIGUOUS and far(f, pick)]
    struck = {id(f) for f, w in zip(fits, why_not) if w is not None}
    standing = [f for f in rivals if not beats(pick, f, size, top, struck=id(f) in struck, alike=f[0] * AMBIGUOUS <= base)]
    ratio = max((f[0] / base for f in standing or rivals), default=None)
    tag = tag_of(pick, size, ratio)
    q = quality(pick[3], size)
    shown = [{"fit": f, "struck": w, "ratio": round(f[0] / pick[0], 2) if pick[0] > 0 else None, "tag": tag_of(f, size)} for f, w in alts]
    def ask(why):
        return Decision("ASK", why, pick, shown)
    if not ok:
        return ask(f"every court contradicts the scene: {why_not[0]}: " + tag)
    if not grounded(pick[3], size):
        return ask("paint missing under the court: " + tag)
    if q["net_len"] >= NET_SEEN * size[0] and q["net"] < NO_NET:
        return ask("no net where the court puts it: " + tag)
    if q["net_len"] == 0:                                  # the floor alone does not place the centre line
        return ask("net out of view: " + tag)
    if standing:
        rival = max((f for f in standing if id(f) not in struck), key=lambda f: f[0], default=None)
        return ask("ambiguous: " + tag)._replace(rival=None if rival is None else hom(rival))
    return Decision("ACCEPT", tag + (f" (best court struck: {why_not[0]})" if pick is not fits[0] and fits[0] not in ok else "")
                    + (f" (net/posts outrank {ratio:.2f})" if rivals else ""), pick, shown)


def reseat(fits, ev: Evidence, anchors: F.Anchors | None = None) -> list[Fit]:
    """The leading court (best not contradicting the scene; when every court does, the best) with each
    floor line, and the top tape, in turn re-seated on the stripe beside it (fit.alternatives). Such a
    court replaces the lead, and every court within FAR_PX of the lead with it, when it scores higher
    and neither the net nor the players side against it (its top tape runs on at least as well, no tape
    in view counting as 0; it holds the players' feet as well, within FEET_TOL). Rivals were not
    re-seated, so a re-seat lifting the lead's score by less than 1/AMBIGUOUS keeps the lead's score
    (info["lead"]) for decide to weigh rivals against; one lifting it by more found the paint the lead
    missed and stands on its own score. ``anchors``: a person's marks, held in every re-seat."""
    size, top, feet = ev.size, ev.top, ev.feet
    lead = max((f for f in fits if impossible(f, size, feet) is None), key=lambda f: f[0], default=None)
    lead = lead or max(fits, key=lambda f: f[0], default=None)
    if lead is None:
        return fits
    better = [f for th0 in F.alternatives(lead[1], lead[2], ev, anchors)
              for f in F.fit_all(th0, ev, "alt " + lead[3]["src"], anchors)
              if f[0] > lead[0] and (f[3]["net_contig"] or 0) >= (lead[3]["net_contig"] or 0) and f[3]["feet_on"] >= lead[3]["feet_on"] - FEET_TOL
              and impossible(f, size, feet) is None]
    if not better:
        return fits
    first = lead[3].get("lead", lead[0])                 # the lead's score before any re-seat
    for f in better:
        if f[0] * AMBIGUOUS < first:
            f[3]["lead"] = first
    H = hom_of(lead[1], size)
    kept = [f for f in fits if apart(H, hom_of(f[1], size), size, top) > FAR_PX]
    return distinct(kept + better, size, px=3)


def same_place(a, b) -> bool:
    """Camera centres a and b (court metres) within SAME_PLACE_M of each other, the court's half-turn
    symmetry included (it maps a court onto itself, so a camera onto where the other labelling puts it)."""
    if a is None or b is None:
        return False
    a, b = np.asarray(a, float), np.asarray(b, float)
    turned = np.array([COURT_LENGTH - b[0], COURT_WIDTH - b[1], b[2]])
    return min(np.linalg.norm(a - b), np.linalg.norm(a - turned)) <= SAME_PLACE_M


def agree(own: Decision, D: Decision, fits, votes, size, top, feet) -> Decision:
    """The video's other camera positions vote: each one's own court (pass 1) carried here, weight 1
    when that position was accepted on its own, 0.5 when not; this position votes with ``own``, the
    decision over its own candidates. ``votes``: (name, court hom here, weight, camera centre or None).
    Votes within FAR_PX of each other, or whose cameras stand in one place (same_place: a phone turned
    on its tripod keeps its place while the view moves the most), are one court; the court with more
    weight than any other wins, and this position's answer becomes the best fit, not struck, near it;
    when this position is in the winning court with an accepted one settling here more than FAR_PX
    from its own answer (one tripod, two precisions), near either of them.
    A court is accepted this way only with a position accepted on its own behind it, and when this view
    holds it too: ``D``, the decision over all candidates carried ones included, accepts it, or the fit
    is not contradicted (floor paint, or a tape that runs on and a post). Two accepted positions that
    disagree, equally backed, are both asked about, unless within SAME_COURT_PX: then they agree on the
    court and differ where neither sees a line, and this view's best fit of the two is kept."""
    if not votes:
        return own
    def hom(f):
        return hom_of(f[1], size)
    mine = [(None, hom(own.pick), 1.0 if own.decision == "ACCEPT" else 0.5, center(own.pick[1]))] if own.pick is not None else []
    def one(a, b):
        return apart(a[1], b[1], size, top) <= FAR_PX or same_place(a[3], b[3])
    groups = []
    for v in mine + votes:
        g = next((g for g in groups if one(g[0], v)), None)
        (g.append(v) if g is not None else groups.append([v]))
    def weight(g):
        return sum(v[2] for v in g)
    groups.sort(key=weight, reverse=True)
    win, rest = groups[0], groups[1:]
    def names(g):
        return ", ".join(v[0] or "own" for v in g)
    if rest and weight(rest[0]) >= weight(win):
        if own.decision == "ACCEPT" and any(v[2] == 1.0 for v in rest[0] + win if v[0]):
            other = next(g for g in (win, rest[0]) if mine[0] not in g)
            if apart(mine[0][1], other[0][1], size, top) <= SAME_COURT_PX:
                near = [f for f in fits if min(apart(v[1], hom(f), size, top) for v in (mine[0], other[0])) <= FAR_PX
                        and impossible(f, size, feet) is None]
                pick = max(near + [own.pick], key=lambda f: f[0])
                return own._replace(pick=pick, why=f"positions differ only in precision ({names(win)} | {names(rest[0])}), this view's best: " + tag_of(pick, size))
            return own._replace(decision="ASK", why=f"positions disagree ({names(win)} | {names(rest[0])}): " + own.why, rival=other[0][1])
        return own
    strong = next(v for v in win if v[2] == max(x[2] for x in win))   # the group's strongest vote
    ref = strong[1]
    # accepted positions in this one's group (one tripod) whose courts settle here apart from its own:
    # one court, so this view's best fit near any of them, not its own answer by default
    split = [v for v in win if v[0] and v[2] == 1.0 and apart(mine[0][1], v[1], size, top) > FAR_PX] \
        if mine and mine[0] in win else []
    if split and own.decision == "ACCEPT":
        near = [f for f in fits if min(apart(v[1], hom(f), size, top) for v in [mine[0], *split]) <= FAR_PX
                and impossible(f, size, feet) is None]
        pick = max([*near, own.pick], key=lambda f: f[0])
    elif mine and mine[0] in win and apart(mine[0][1], ref, size, top) <= FAR_PX:
        if own.decision == "ACCEPT":
            return own._replace(why=(f"positions agree ({names(win)}): " if len(win) > 1 else "") + own.why)
        pick = own.pick
    else:
        near = [f for f in fits if (apart(ref, hom(f), size, top) <= FAR_PX or same_place(strong[3], center(f[1])))
                and impossible(f, size, feet) is None]
        if not near:
            return own._replace(decision="ASK", why=f"positions agree ({names(win)}) on a court this view does not hold: " + own.why)
        pick = max(near, key=lambda f: f[0])
    q = quality(pick[3], size)
    held = grounded(pick[3], size)
    net_ok = not (q["net_len"] >= NET_SEEN * size[0] and q["net"] < NO_NET)
    seen = D.decision == "ACCEPT" and apart(hom(pick), hom(D.pick), size, top) <= FAR_PX
    backed = any(v[2] == 1.0 for v in win)
    alts = [a for a in D.alts if apart(hom(pick), hom_of(a["fit"][1], size), size, top) > FAR_PX]
    out = own._replace(pick=pick, alts=alts)
    if backed and (seen or (held and net_ok)):
        return out._replace(decision="ACCEPT", why=f"positions agree ({names(win)}): " + tag_of(pick, size))
    if pick is own.pick:
        return own
    return out._replace(decision="ASK", why=f"positions favour ({names(win)}) but {'none accepted' if not backed else 'too weakly'}: " + tag_of(pick, size))
