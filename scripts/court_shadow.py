"""Weekly shadow comparison of the auto court (launch plan C1).

  uv run python scripts/court_shadow.py [--out rows.json]

Read-only: lists every App match with a court through the Worker's admin API
(``/admin/court-shadow``), reads each one's reid blob from the customer bucket,
and compares the auto fit's court of every span with the court the match has
now (``yp_video.court.shadow``). Prints the report; ``--out`` keeps the rows.

Any wrong one is looked at frame by frame; two wrong for one cause switch the
auto court off (upload-service ``AUTO_COURT_ENABLED``) until it is fixed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from yp_video.court import shadow
from yp_video.web.app_review.sources import admin_get, customer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write the compared rows here as JSON")
    args = parser.parse_args()

    listing = admin_get("/court-shadow")["matches"]
    rows, skipped = shadow.rows_for(listing, customer.read_json)
    compared = len({r.match for r in rows})
    print(f"有球場的比賽 {len(listing)} 部：比對 {compared} 部；{skipped} 部的進階分析早於逐機位建議")
    print(shadow.table(rows))
    if args.out:
        args.out.write_text(json.dumps([r._asdict() for r in rows], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
