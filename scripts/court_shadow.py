"""Weekly shadow comparison of the auto court (launch plan C1).

  uv run python scripts/court_shadow.py [--out rows.json]

Read-only: lists every App match with a court through the Worker's admin API
(``/admin/court-shadow``), reads each one's reid blob from the customer bucket
and its live rallies from its owner's library, and compares the auto fit's
court of every span with the courts the match has now in force with it during
those rallies (``yp_video.court.shadow``). Prints the report; ``--out`` keeps
the rows.

Any wrong or split_differs one is looked at frame by frame; two wrong for one
cause switch the auto court off (upload-service ``AUTO_COURT_ENABLED``) until
it is fixed.
"""

from __future__ import annotations

import argparse
import json
from functools import cache
from pathlib import Path

from yp_video.court import shadow
from yp_video.web.app_review.sources import admin_get, customer, library


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write the compared rows here as JSON")
    args = parser.parse_args()

    listing = admin_get("/court-shadow")["matches"]
    rallies = cache(lambda user: library(user)["rallies"])

    def rallies_of(m: dict) -> list[tuple[float, float]]:
        return [(r["start"], r["end"]) for r in rallies(m["user_id"]) if r["match_id"] == m["id"] and r["deleted_at"] is None]

    rows, skipped = shadow.rows_for(listing, customer.read_json, rallies_of)
    compared = len({r.match for r in rows})
    print(f"有球場的比賽 {len(listing)} 部：比對 {compared} 部；{skipped} 部的進階分析早於逐機位建議")
    print(shadow.table(rows))
    if args.out:
        args.out.write_text(json.dumps([r._asdict() for r in rows], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
