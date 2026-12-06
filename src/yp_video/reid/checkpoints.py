"""yp-reid checkpoint package discovery and resolution (Contract B, consumer side).

Packages live under ``REID_CHECKPOINTS_DIR/<run>/`` and are self-describing
via their manifest (see contracts/reid.py). This module only reads: packages
are written exclusively by yp-reid (training and import_weights), which is
what keeps one writer per format.

Same surface as action/prelabel.py's checkpoint handling: ``list_checkpoints``
for the UI, ``default_checkpoint`` for unconfigured callers,
``resolve_checkpoint`` with containment checks for anything user-supplied.
The shared path grammar (refs, containment) lives in core/checkpoints.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, TypedDict

from yp_video.config import REID_CHECKPOINTS_DIR, REID_PYTHON
from yp_video.contracts.reid import (
    CHECKPOINT_MANIFEST_NAME,
    CHECKPOINT_TYPE,
    REID_CONTRACT_VERSION,
)
from yp_video.core.checkpoints import checkpoint_ref, is_under, resolve_ref

# The production package, promoted by hand: training runs are candidates
# whose metrics may come from different datasets/splits, not comparable
# enough to choose production weights automatically. 2026-12-06: the paper
# release fine-tuned on 359 sideline videos' tracklet pairs
# (Worktrees_TingGa/work/reid-res-20261203) — grouping F0.5 .667 → .743.
# Every distance cut (EMBEDDER_THRESHOLDS, PLAYER_GROUP_PARAMS, the App's
# grouping and quiz caps) is calibrated to this package; change them with it.
DEFAULT_CHECKPOINT_PACKAGE = "reid-tracklet-ss-20261206"


def read_manifest(package: Path) -> dict:
    """Load and validate a package manifest; raise on anything off."""
    path = package / CHECKPOINT_MANIFEST_NAME
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("type") != CHECKPOINT_TYPE:
        raise ValueError(f"{path}: type {manifest.get('type')!r} != {CHECKPOINT_TYPE!r}")
    if manifest.get("contract_version") != REID_CONTRACT_VERSION:
        raise ValueError(
            f"{path}: contract_version {manifest.get('contract_version')!r} != {REID_CONTRACT_VERSION!r}"
        )
    if not (package / manifest["checkpoint"]).exists():
        raise FileNotFoundError(f"{package}: manifest names missing checkpoint {manifest['checkpoint']!r}")
    return manifest


class ReidRun(TypedDict):
    """One yp-reid checkpoint package (reid/checkpoints/<run>/), from its manifest."""

    #: The package ref (``reid/checkpoints/<run>``) resolve_checkpoint accepts.
    path: str
    run_name: str
    #: True only for the fixed production default, never inferred from metrics.
    active: bool
    source: Literal["trained", "imported"] | None
    architecture: str | None
    embedding_dim: int | None
    best_metric: str | None
    #: Display-only — never chooses the active package.
    best_value: float | None
    #: The manifest's test metrics (m_ap / rank1 / rank5 …) — an open dict in
    #: the contract (contracts/reid.CheckpointManifest.metrics).
    metrics: dict[str, Any] | None
    created_at: str | None
    note: str | None
    mtime: float


def list_checkpoints() -> list[ReidRun]:
    """Every readable package, stable default first then newest candidates.

    ``best_value`` is display-only here. It must not control activation:
    train loss and mAP have opposite directions, and values from different
    datasets or splits do not form a fair cross-run comparison.
    """
    rows: list[ReidRun] = []
    if not REID_CHECKPOINTS_DIR.exists():
        return rows
    for manifest_path in REID_CHECKPOINTS_DIR.glob(f"*/{CHECKPOINT_MANIFEST_NAME}"):
        package = manifest_path.parent
        try:
            manifest = read_manifest(package)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue  # half-written or foreign directory; not a package
        best = manifest.get("best") or {}
        rows.append({
            "path": checkpoint_ref(package),
            "run_name": manifest.get("run_name", package.name),
            "active": package.name == DEFAULT_CHECKPOINT_PACKAGE,
            "source": manifest.get("source"),
            "architecture": manifest.get("model", {}).get("architecture"),
            "embedding_dim": manifest.get("model", {}).get("embedding_dim"),
            "best_metric": best.get("metric"),
            "best_value": best.get("value"),
            "metrics": manifest.get("metrics"),
            "created_at": manifest.get("created_at"),
            "note": manifest.get("note"),
            "mtime": manifest_path.stat().st_mtime,
        })
    rows.sort(
        key=lambda r: (r["active"], r["mtime"]),
        reverse=True,
    )
    return rows


def default_checkpoint() -> Path | None:
    """The fixed official package; training never changes this implicitly."""
    package = REID_CHECKPOINTS_DIR / DEFAULT_CHECKPOINT_PACKAGE
    try:
        read_manifest(package)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
    return package.resolve()


def resolve_checkpoint(value: str | Path | None) -> Path:
    """Resolve a package reference to its validated directory.

    Accepts an absolute path, a ``reid/checkpoints/<run>`` ref (relative to
    VIDEOS_DIR), or a bare run name. Anything resolving outside
    REID_CHECKPOINTS_DIR or without a valid manifest raises.
    """
    if value is None:
        package = default_checkpoint()
        if package is None:
            raise FileNotFoundError(f"No ReID checkpoint package under {REID_CHECKPOINTS_DIR}")
        return package
    resolved = resolve_ref(value, REID_CHECKPOINTS_DIR).resolve()
    if not is_under(resolved, REID_CHECKPOINTS_DIR):
        raise ValueError(f"ReID checkpoint must live under {REID_CHECKPOINTS_DIR}")
    read_manifest(resolved)
    return resolved


def reid_engine_available() -> bool:
    """Whether the default clip-reident embedder can run."""
    return REID_PYTHON.exists() and default_checkpoint() is not None
