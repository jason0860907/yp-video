"""One-shot: rewrite every R2 corrections blob from schema 7.0 to 8.0.

8.0 roster entries are people — ``{id, jersey, name, position, hue}`` — where
7.0 keyed them by jersey ``number``. Every pairing in the blob points at that
number, so it becomes both the id and the jersey: the same people stay paired.

App Review's stored records (``videos/app-feedback/*.json``) that snapshot a
7.0 bundle are backed up and removed (see ``stale_review``).

Each object is backed up (with its sha256) under
``work/data-rewrite-20261202/corrections-backup/<key>`` before it is
overwritten. Already-8.0 blobs are skipped, so a rerun after a crash is safe.
Delete this script once it has run (2026-12 cutover, layer 2a).

  cd yp-video && .venv/bin/python scripts/rewrite_corrections_v8.py
"""

import hashlib
import json
from pathlib import Path

BACKUP = Path(__file__).resolve().parents[2] / "work/data-rewrite-20261202/corrections-backup"
REVIEWS_BACKUP = BACKUP.parent / "app-feedback-backup"


def upgrade(blob: dict) -> dict | None:
    """The 8.0 blob, or None when ``blob`` already is one."""
    version = blob.get("schema_version")
    if version == "8.0":
        return None
    if version != "7.0":
        raise ValueError(f"Unexpected corrections schema {version!r}")
    return {**blob, "schema_version": "8.0", "roster": _people(blob["roster"])}


def _people(roster: list[dict]) -> list[dict]:
    """7.0 jersey-keyed entries as 8.0 people: the number is id and jersey."""
    return [
        {"id": p["number"], "jersey": p["number"], "name": p["name"],
         "position": p["position"], "hue": p["hue"]}
        for p in roster
    ]


def stale_review(record: dict) -> bool:
    """A stored App Review record snapshotting a 7.0 bundle. Records are
    keyed by the hash of their bundle (``feedback.snapshot_id``), so one
    can't be rewritten in place: an undecided one is removed — reviewing the
    match again snapshots the 8.0 state — and a decided one is refused."""
    bundle = record["bundle"]
    corrections = bundle.get("corrections")
    folder = bundle.get("folder_roster") or []
    stale = bool(corrections and corrections.get("schema_version") != "8.0") or any("number" in p for p in folder)
    if stale and record.get("decisions"):
        raise ValueError(f"Review {record['id']} has decisions on a 7.0 bundle")
    return stale


def remove_stale_reviews() -> None:
    from yp_video.web.app_review.feedback import REVIEW_DIR

    removed = 0
    for path in sorted(REVIEW_DIR.glob("*.json")):
        raw = path.read_bytes()
        if not stale_review(json.loads(raw)):
            continue
        REVIEWS_BACKUP.mkdir(parents=True, exist_ok=True)
        (REVIEWS_BACKUP / path.name).write_bytes(raw)
        path.unlink()
        removed += 1
    print(f"app-feedback: {removed} undecided 7.0 reviews removed")


def main() -> None:
    from yp_video.web.app_review.sources import customer

    client, bucket = customer._get_client(), customer.bucket
    keys = [
        o["Key"]
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="corrections/")
        for o in page.get("Contents", [])
        if o["Key"].endswith(".json")
    ]
    converted = skipped = 0
    BACKUP.parent.mkdir(parents=True, exist_ok=True)
    with (BACKUP.parent / "corrections-original.sha256").open("a") as sums:
        for key in keys:
            raw = client.get_object(Bucket=bucket, Key=key)["Body"].read()
            upgraded = upgrade(json.loads(raw))
            if upgraded is None:
                skipped += 1
                continue
            backup = BACKUP / key
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(raw)
            sums.write(f"{hashlib.sha256(raw).hexdigest()}  {key}\n")
            body = json.dumps(upgraded, ensure_ascii=False, separators=(",", ":")).encode()
            client.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json")
            converted += 1
    print(f"{len(keys)} objects: {converted} converted, {skipped} already 8.0")
    remove_stale_reviews()


if __name__ == "__main__":
    main()
