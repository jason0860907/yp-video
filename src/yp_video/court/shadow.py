"""The weekly shadow comparison of the auto fit (launch plan C1): each span of a match's ``court_auto``
against the court the match has now, wherever the two are in force together during a rally.

An accepted span is right while every court the person confirmed in force with it lies within
``WRONG_PX`` of the auto fit's (``judge.apart``: the 90th-percentile distance of the court lines in
view, at 1920 wide, as the regression measured it). Past it, it is wrong, unless that court of the
person's is in force over more than one of the auto fit's camera positions: they kept one court where
the auto fit saw the camera move, so whose court holds is split_differs, told only by looking. A span
still holding the auto fit's court (``source`` auto) is unconfirmed; one with no rally is no_play,
for courts matter only in play and two cuts may sit apart in dead time. An asked span records why, and
whether the match's folder had a court to lend and how far the nearest lies from the person's answers
in play with it.
"""

from collections import Counter
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from yp_video.court import judge
from yp_video.court.geometry import FitError, fit

WRONG_PX = 20.0
WIDTH = 1920  # distances are measured at this width, as the regression's were


class Row(NamedTuple):
    match: str
    start: float
    decision: str  # accept | ask
    reason_code: str | None
    verdict: str  # right | wrong | split_differs | cant_tell | unconfirmed | no_play | asked
    apart: float | None
    lendable: bool
    lend_apart: float | None


def _hom(points: dict, size) -> np.ndarray | None:
    """Court (m) to image px at ``size``, from normalized marks; None with too few floor marks."""
    try:
        h = np.asarray(fit({k: tuple(v) for k, v in points.items()}).court_to_image)
    except FitError:
        return None
    return np.diag([size[0], size[1], 1.0]) @ h


#: A span's verdict from those of the person's courts in force with it during rallies: the worst holds.
WORST_FIRST = ("wrong", "split_differs", "cant_tell", "right", "unconfirmed")


def _play(rallies: list[tuple[float, float]], lo: float, hi: float) -> float:
    """Seconds of rally between ``lo`` and ``hi``."""
    return sum(max(0.0, min(e, hi) - max(s, lo)) for s, e in rallies)


def _cuts(items: list[dict]) -> list[tuple[float, float, dict]]:
    """(start, end, item) for items cut in time by ``start``, the last running on."""
    items = sorted(items, key=lambda x: x["start"])
    ends = [x["start"] for x in items[1:]] + [float("inf")]
    return [(x["start"], end, x) for x, end in zip(items, ends)]


def compare(match: str, court_auto: dict, segments: list[dict], folder_courts: list[dict],
            rallies: list[tuple[float, float]]) -> list[Row]:
    """One row per span of ``court_auto``, met with each of the match's segments in force with it during
    ``rallies`` (the live ones, start and end s). ``folder_courts``: the marks of the person-confirmed
    courts of the match's folder."""
    w, h = court_auto["frame_size"]
    size = (WIDTH, WIDTH * h / w)
    spans = _cuts(court_auto["spans"])
    segs = _cuts(segments)
    meets = [[j for j, (u0, u1, _) in enumerate(segs) if _play(rallies, max(a0, u0), min(a1, u1)) > 0]
             for a0, a1, _ in spans]
    covers = [{spans[i][2]["position"] for i, js in enumerate(meets) if j in js} for j in range(len(segs))]
    lends = [x for x in (_hom(p, size) for p in folder_courts) if x is not None]
    rows = []
    for (_, _, span), js in zip(spans, meets):
        p = court_auto["positions"][span["position"]]
        row = dict(match=match, start=span["start"], decision=p["decision"], reason_code=p.get("reason_code"),
                   apart=None, lendable=bool(lends), lend_apart=None)
        confirmed = [(j, _hom(segs[j][2]["calibration"]["points"], size)) for j in js
                     if segs[j][2]["calibration"].get("source") != "auto"]
        if p["decision"] == "accept" and not js:
            row["verdict"] = "no_play"
        elif p["decision"] == "accept":
            theirs = _hom(p["points"], size)
            verdicts, aparts = ["unconfirmed"] * (len(js) - len(confirmed)), []
            for j, mine in confirmed:
                if mine is None or theirs is None:
                    verdicts.append("cant_tell")
                    continue
                aparts.append(judge.apart(mine, theirs, size, 0))
                verdicts.append("right" if aparts[-1] <= WRONG_PX else "split_differs" if len(covers[j]) > 1 else "wrong")
            row["verdict"] = min(verdicts, key=WORST_FIRST.index)
            row["apart"] = max(aparts, default=None)
        else:
            row["verdict"] = "asked"
            mines = [mine for _, mine in confirmed if mine is not None]
            if mines and lends:
                row["lend_apart"] = max(min(judge.apart(mine, lend, size, 0) for lend in lends) for mine in mines)
        rows.append(Row(**row))
    return rows


def rows_for(listing: list[dict], read_reid: Callable[[str], dict],
             rallies_of: Callable[[dict], list[tuple[float, float]]]) -> tuple[list[Row], int]:
    """Every listed match (admin ``/court-shadow``) whose reid blob carries a ``court_auto``, compared
    during its live rallies (``rallies_of`` the listed match); with how many reid blobs predate it. A
    folder lends the person-confirmed courts of its owner's other matches."""
    rows, skipped = [], 0
    for m in listing:
        if not m["reid_r2_key"]:
            continue
        court_auto = read_reid(m["reid_r2_key"]).get("court_auto")
        if not court_auto:
            skipped += 1
            continue
        lends = [s["calibration"]["points"] for o in listing
                 if m["folder_id"] and o["id"] != m["id"] and (o["user_id"], o["folder_id"]) == (m["user_id"], m["folder_id"])
                 for s in o["court_segments"] if s["calibration"].get("source") != "auto"]
        rows += compare(m["id"], court_auto, m["court_segments"], lends, rallies_of(m))
    return rows, skipped


def table(rows: list[Row]) -> str:
    """The report: the accepted spans' verdicts, the asked ones by reason, and every wrong or
    split_differs one to look at."""
    v = Counter(r.verdict for r in rows)
    asked = [r for r in rows if r.verdict == "asked"]
    lent = [r.lend_apart for r in asked if r.lend_apart is not None]
    lines = [
        f"自動採用 → 使用者確認後：對 {v['right']}／錯 {v['wrong']}／切段不同 {v['split_differs']}"
        f"／分不出對錯 {v['cant_tell']}／未經確認 {v['unconfirmed']}／沒有回合 {v['no_play']}",
        f"交給人 {len(asked)}：" + "、".join(f"{k} {n}" for k, n in Counter(r.reason_code for r in asked).most_common()),
        f"交給人且同資料夾有確認版可借 {sum(r.lendable for r in asked)}"
        + (f"；互借起點與使用者答案相差中位數 {np.median(lent):.1f} px、≤ {WRONG_PX:.0f} px 者 "
           f"{sum(d <= WRONG_PX for d in lent)}/{len(lent)}" if lent else ""),
    ]
    lines += [f"{name}：{r.match} 自 {r.start:g} 秒起，相差 {r.apart:.1f} px"
              for verdict, name in (("wrong", "錯"), ("split_differs", "切段不同")) for r in rows if r.verdict == verdict]
    return "\n".join(lines)
