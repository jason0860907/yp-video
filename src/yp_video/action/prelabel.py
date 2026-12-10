"""Integration helpers for the local yp-spot action spotting model."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

from yp_video.config import (
    SPOT_CHECKPOINTS_DIR,
    SPOT_DIR,
    SPOT_INFERENCE_MODULE,
    SPOT_PACKAGE_DIR,
    SPOT_PYTHON,
)
from yp_video.contracts.action import (
    ACTION_CONTRACT_VERSION,
    ACTION_LABELS,
    SPOT_PACKAGE_TYPE,
    SpotTask,
)
from yp_video.core.checkpoints import checkpoint_ref, is_under, resolve_ref

_BEST_CHECKPOINT = "checkpoint_best.pt"


def spot_available() -> bool:
    return (
        SPOT_DIR.exists()
        and SPOT_PYTHON.exists()
        and (SPOT_PACKAGE_DIR / "inference.py").exists()
    )


class SpotCheckpoint(TypedDict):
    """One SPOT checkpoint package, as a picker lists it."""

    #: Checkpoint ref (core/checkpoints.py) — what a request names.
    path: str
    name: str
    #: The package (run) directory's name.
    experiment: str
    epoch: int
    is_best: bool
    best_metric: str | None
    best_value: float | None
    mtime: float
    size_mb: float
    #: Name of the checkpoints root the package lives under.
    source: str
    #: Heads the package carries (manifest.tasks).
    tasks: list[SpotTask]
    #: The recipe id that trained it (manifest.recipe).
    recipe: str | None


def list_checkpoints(
    root: Path = SPOT_CHECKPOINTS_DIR,
    *,
    task: str | None = None,
) -> list[SpotCheckpoint]:
    """SPOT checkpoint packages under ``root``, one row per package.

    ``task`` keeps only packages whose manifest serves it, and points the row
    at that task's own best-epoch weights (``best_per_task[task].file``) —
    a fusion run's action-best and rally-best epochs rarely coincide, and
    serving a task its selection-criterion epoch quietly hands it a
    compromised head.
    """
    checkpoints = []
    for run_dir in _iter_package_dirs(root):
        manifest = package_manifest(run_dir)
        if manifest is None:
            continue
        tasks = list(manifest["tasks"])
        if task is not None and task not in tasks:
            continue
        pick = ((manifest.get("best_per_task") or {}).get(task) or {}) if task else {}
        path = run_dir / (pick.get("file") or _BEST_CHECKPOINT)
        if not path.is_file():
            continue
        best = manifest.get("best") if isinstance(manifest.get("best"), dict) else {}
        stat = path.stat()
        checkpoints.append({
            "path": checkpoint_ref(path),
            "name": f"{run_dir.name}/{path.name}",
            "experiment": run_dir.name,
            "epoch": int(pick.get("epoch", best.get("epoch", -1))),
            "is_best": True,
            "best_metric": pick.get("metric", best.get("metric")),
            "best_value": pick.get("value", best.get("value")),
            "mtime": stat.st_mtime,
            "size_mb": stat.st_size / (1024 * 1024),
            "source": root.name,
            "tasks": tasks,
            "recipe": manifest.get("recipe"),
        })
    checkpoints.sort(key=lambda c: (c["mtime"], c["epoch"]), reverse=True)
    return checkpoints


def default_checkpoint(
    root: Path = SPOT_CHECKPOINTS_DIR, *, task: str | None = None
) -> Path | None:
    checkpoints = list_checkpoints(root, task=task)
    if not checkpoints:
        return None
    return resolve_checkpoint(checkpoints[0]["path"], root=root)


def resolve_checkpoint(
    value: str | Path | None, root: Path = SPOT_CHECKPOINTS_DIR, *, task: str | None = None
) -> Path:
    if value:
        path = resolve_checkpoint_path(value, root=root)
    else:
        path = default_checkpoint(root, task=task)
        if path is None:
            raise FileNotFoundError(f"No SPOT checkpoint found under {root}")

    resolved = path.resolve()
    if not is_under(resolved, root):
        raise ValueError(f"SPOT checkpoint must live under {root}")
    if not resolved.exists():
        raise FileNotFoundError(f"SPOT checkpoint not found: {resolved}")
    if resolved.suffix != ".pt":
        raise ValueError("SPOT checkpoint must be a .pt file")
    return resolved


def package_manifest(package_dir: Path) -> dict | None:
    """The package's manifest.json when it is a SPOT package of the current
    label contract, else None: a package of another contract was trained on
    labels this code no longer writes and is not offered anywhere."""
    manifest = _load_json(package_dir / "manifest.json")
    if (
        manifest.get("type") != SPOT_PACKAGE_TYPE
        or manifest.get("contract_version") != ACTION_CONTRACT_VERSION
    ):
        return None
    return manifest


def _iter_package_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(d for d in root.iterdir() if d.is_dir() and (d / "manifest.json").is_file())


def _load_json(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def resolve_checkpoint_path(
    value: str | Path, root: Path = SPOT_CHECKPOINTS_DIR
) -> Path:
    """``core.checkpoints.resolve_ref`` with this package's default root."""
    return resolve_ref(value, root)


def build_command(
    *,
    video_source: str | Sequence[str],
    checkpoint_path: Path,
    tasks: Sequence[str],
    save_dir: Path | list[Path],
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None = None,
    use_amp: bool = True,
    segments: Sequence[tuple[float, float]] | None = None,
    emit_partial: bool = False,
) -> list[str]:
    """The yp-spot inference command line.

    ``tasks`` are the spotting heads to run in one decode pass; each writes
    ``<save_dir>/<task>/predictions.json``. ``video_source`` is what yp-spot
    decodes: a local file path or a presigned R2 URL
    (``r2_client.cut_media_source``) — cv2 and ffmpeg read both, so a cut
    whose bytes live only in R2 predicts without a local copy.
    """
    if not tasks:
        raise ValueError("tasks must name at least one spotting head")
    video_sources = [video_source] if isinstance(video_source, str) else list(video_source)
    save_dirs = [save_dir] if isinstance(save_dir, Path) else list(save_dir)
    if len(save_dirs) not in (1, len(video_sources)):
        raise ValueError("save_dir must contain one path or one path per video")
    if segments is not None and len(video_sources) != 1:
        raise ValueError("segments requires exactly one video_source")

    cmd = [
        str(SPOT_PYTHON),
        "-m", SPOT_INFERENCE_MODULE,
        "--video_path", *video_sources,
        "--checkpoint_path", str(checkpoint_path),
        "--tasks", ",".join(tasks),
        "--save_dir", *(str(path) for path in save_dirs),
        "--batch_size", str(batch_size),
        "--num_workers", str(num_workers),
    ]
    if prefetch_factor is not None:
        cmd.extend(["--prefetch_factor", str(prefetch_factor)])
    cmd.append("--amp" if use_amp else "--no-amp")
    if emit_partial:
        cmd.append("--emit_partial")
    if segments is not None:
        cmd.extend([
            "--segments",
            json.dumps([
                [round(float(start), 3), round(float(end), 3)]
                for start, end in segments
            ]),
        ])
    return cmd


def load_predictions(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("SPOT prediction output must contain a list")
    return data


def parse_spot_progress(payload: str) -> dict | None:
    """Parse the JSON body of a ``SPOT_PROGRESS`` line (prefix already stripped).

    Returns the record only for inference-phase ticks; ``None`` for malformed
    lines or other phases. The field schema is the SPOT progress protocol in
    ``yp_video.contracts.action``.
    """
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("phase") != "inference":
        return None
    return data


def spot_progress_fraction(data: dict) -> float:
    """Inference progress in [0, 1] from a parsed SPOT progress record.

    Prefers ``clips_done/clips_total`` and falls back to frame counts.
    """
    clips_total = int(data.get("clips_total") or 0)
    if clips_total > 0:
        ratio = int(data.get("clips_done") or 0) / clips_total
    else:
        total_frames = max(1, int(data.get("total_frames") or 1))
        ratio = int(data.get("end_frame") or 0) / total_frames
    return max(0.0, min(1.0, ratio))


def normalize_event(event: dict, *, num_frames: int) -> dict | None:
    """Validate + normalize one raw SPOT event into the annotation shape.

    Returns ``None`` when the event fails the label whitelist. Every event
    yp-spot emits is kept with its ``score``: yp-spot already gates on its own
    foreground threshold and NMS, and a second cut here would only hide the
    confidence that downstream selection and training need.
    Shared by ``predictions_to_annotation`` (final path) and the progressive
    partial-event path so both normalize identically.
    """
    label = str(event.get("label", "")).lower()
    if label not in ACTION_LABELS:
        return None
    frame = int(round(_finite_float(event.get("frame"), default=0)))
    if num_frames > 0:
        frame = max(0, min(frame, num_frames - 1))
    xy = [float(v) for v in event["xy"]]
    if len(xy) != 2 or not all(math.isfinite(v) for v in xy):
        raise ValueError(f"Invalid action xy at frame {event.get('frame')}: {event['xy']}")
    x = _clamp(xy[0], 0.0, 1.0)
    y = _clamp(xy[1], 0.0, 1.0)
    # The side / jump heads' predictions stay out: a saved annotation keeps
    # every field it loaded, so a model guess would land in the human store
    # as a hand-set value and override the touch-order rules in training.
    out = {
        "frame": frame,
        "label": label,
        "xy": [round(x, 4), round(y, 4)],
        "visible": bool(event["visible"]),
    }
    # An event the volleyball grammar filled (``rule``) never passed the
    # head's cut and so has no score; every model event must.
    if "score" in event or "rule" not in event:
        score = float(event["score"])
        if not math.isfinite(score):
            raise ValueError(f"Non-finite action score at frame {event.get('frame')}: {score}")
        out["score"] = round(score, 4)
    return out


def predictions_to_annotation(
    predictions: list[dict],
    *,
    video_path: Path,
    metadata: dict,
    checkpoint_path: Path,
) -> dict:
    record = predictions[0] if predictions else {}
    raw_events = record.get("events") or []
    num_frames = int(metadata.get("num_frames") or 0)
    fps = float(metadata.get("fps") or 0)

    events = []
    for event in raw_events:
        normalized = normalize_event(event, num_frames=num_frames)
        if normalized is not None:
            events.append(normalized)

    events.sort(key=lambda e: (e["frame"], e["label"]))
    return {
        "video": video_path.stem,
        "num_frames": num_frames,
        "fps": fps,
        "num_events": len(events),
        "source": {
            "type": "spot",
            "checkpoint": checkpoint_ref(checkpoint_path),
            "prediction_video": record.get("video"),
        },
        "events": events,
    }


def _finite_float(value, *, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))
