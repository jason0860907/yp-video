"""The weekly shadow comparison of the auto fit (launch plan C1): each span of a match's ``court_auto``
against the court the match has now.

An accepted span the person confirmed is right while their court lies within ``WRONG_PX`` of the auto
fit's (``judge.apart``: the 90th-percentile distance of the court lines in view, at 1920 wide, as the
regression measured it), wrong past it. A span still holding the auto fit's court (``source`` auto) is
unconfirmed. An asked span records why, and whether the match's folder had a court to lend and how far
the nearest lies from the person's answer.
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
    verdict: str  # right | wrong | cant_tell | unconfirmed | asked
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


def _in_force(segments: list[dict], t: float) -> dict:
    return [s for s in segments if s["start"] <= t + 1e-6][-1]


def compare(match: str, court_auto: dict, segments: list[dict], folder_courts: list[dict]) -> list[Row]:
    """One row per span of ``court_auto``, met with the match's segment in force at the span's start.
    ``folder_courts``: the marks of the person-confirmed courts of the match's folder."""
    w, h = court_auto["frame_size"]
    size = (WIDTH, WIDTH * h / w)
    segments = sorted(segments, key=lambda s: s["start"])
    lends = [x for x in (_hom(p, size) for p in folder_courts) if x is not None]
    rows = []
    for span in court_auto["spans"]:
        p = court_auto["positions"][span["position"]]
        cal = _in_force(segments, span["start"])["calibration"]
        mine = _hom(cal["points"], size)
        row = dict(match=match, start=span["start"], decision=p["decision"], reason_code=p.get("reason_code"),
                   apart=None, lendable=bool(lends), lend_apart=None)
        if p["decision"] == "accept":
            theirs = _hom(p["points"], size)
            if cal.get("source") == "auto":
                row["verdict"] = "unconfirmed"
            elif mine is None or theirs is None:
                row["verdict"] = "cant_tell"
            else:
                row["apart"] = judge.apart(mine, theirs, size, 0)
                row["verdict"] = "wrong" if row["apart"] > WRONG_PX else "right"
        else:
            row["verdict"] = "asked"
            if mine is not None and lends:
                row["lend_apart"] = min(judge.apart(mine, lend, size, 0) for lend in lends)
        rows.append(Row(**row))
    return rows


def rows_for(listing: list[dict], read_reid: Callable[[str], dict]) -> tuple[list[Row], int]:
    """Every listed match (admin ``/court-shadow``) whose reid blob carries a ``court_auto``, compared;
    with how many reid blobs predate it. A folder lends the person-confirmed courts of its owner's other
    matches."""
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
        rows += compare(m["id"], court_auto, m["court_segments"], lends)
    return rows, skipped


def table(rows: list[Row]) -> str:
    """The report: the accepted spans' verdicts, the asked ones by reason, and every wrong one to look at."""
    v = Counter(r.verdict for r in rows)
    asked = [r for r in rows if r.verdict == "asked"]
    lent = [r.lend_apart for r in asked if r.lend_apart is not None]
    lines = [
        f"自動採用 → 使用者確認後：對 {v['right']}／錯 {v['wrong']}／分不出對錯 {v['cant_tell']}"
        f"／未經確認 {v['unconfirmed']}",
        f"交給人 {len(asked)}：" + "、".join(f"{k} {n}" for k, n in Counter(r.reason_code for r in asked).most_common()),
        f"交給人且同資料夾有確認版可借 {sum(r.lendable for r in asked)}"
        + (f"；互借起點與使用者答案相差中位數 {np.median(lent):.1f} px、≤ {WRONG_PX:.0f} px 者 "
           f"{sum(d <= WRONG_PX for d in lent)}/{len(lent)}" if lent else ""),
    ]
    lines += [f"錯：{r.match} 自 {r.start:g} 秒起，相差 {r.apart:.1f} px" for r in rows if r.verdict == "wrong"]
    return "\n".join(lines)
