"""ReID Train router — dataset export + embedder evaluation.

Two halves, both grounded in the same labeled crops:

- ``/performance`` scores every registered embedder on the labels we already
  have, per recording session (see reid/evaluate.py). This is the baseline a
  future fine-tune has to beat, and it also calibrates the clustering
  threshold the Label page's slider uses.
- ``/export`` + ``/start`` turn those labels into a yp-reid training dataset
  (Contract A, see reid/dataset.py), which is what yp-reid training consumes.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import TypedDict

from fastapi import APIRouter, HTTPException, Response

from yp_video.config import (
    REID_CHECKPOINTS_DIR,
    REID_DATASETS_DIR,
    REID_PKG_DIR,
    REID_PYTHON,
    REID_TRAIN_MODULE,
)
from yp_video.contracts.reid import (
    REID_CONTRACT_VERSION,
    REID_CONTRACT_VERSION_ENV,
    REID_PROGRESS_PREFIX,
)
from yp_video.core import gpu_run
from yp_video.core.cache import StatCache
from yp_video.extraction import store as extraction_store
from yp_video.extraction.links import track_keys
from yp_video.reid import (
    checkpoints,
    dataset,
    evaluate,
    sessions,
    store,
)
from yp_video.reid.checkpoints import ReidRun, reid_engine_available
from yp_video.reid.dataset import ReidDatasetInfo, SplitMode
from yp_video.reid.embedder import ReidSlider, build_embedders, threshold_calibration
from yp_video.reid.evaluate import ReidModelEval
from yp_video.web.job_helpers import (
    ProgressParser,
    fail_job_from_exc,
    stream_subprocess,
    subprocess_failure,
)
from yp_video.web.jobs import JobStatus, JobSummary, JobType, job_manager
from yp_video.web.train_requests import ReidExportRequest, ReidTrainRequest

log = logging.getLogger(__name__)
router = APIRouter()


# Evaluation is a few numpy ops over matrices that are already on disk, so it
# stays a plain request — but it re-runs on every page load and tab switch,
# so it caches on the files it derives from.
_eval_cache: StatCache = StatCache()


class ReidSession(TypedDict):
    """One recording session: the videos sharing a player name-space
    (reid/sessions.py infers this from shared assigned names)."""

    id: str
    stems: list[str]
    players: list[str]
    #: player name -> assigned event count across the whole group
    counts: dict[str, int]
    #: Merge evidence: player name -> the stems carrying it.
    shared: dict[str, list[str]]
    n_assigned: int
    #: No name links this video to any other — usually inconsistent labeling.
    is_isolated: bool
    #: stem -> embedders with a matrix for it.
    models: dict[str, list[str]]


class ReidModelCoverage(TypedDict):
    name: str
    #: Finished videos this embedder has a matrix for.
    labeled_videos: int
    threshold: ReidSlider


class ReidTrainTotals(TypedDict):
    ready_videos: int
    #: Labeled-but-unfinished cuts, excluded from training.
    pending_videos: int
    assigned_events: int
    identities: int
    sessions: int


class ReidTrainStatus(TypedDict):
    sessions: list[ReidSession]
    models: list[ReidModelCoverage]
    totals: ReidTrainTotals
    datasets: list[ReidDatasetInfo]
    split_modes: list[SplitMode]
    reid_engine_available: bool
    runs: list[ReidRun]
    active_job: JobSummary | None


class ReidRuns(TypedDict):
    runs: list[ReidRun]


class ReidPerfData(TypedDict):
    models: list[ReidModelEval]
    evaluated_at: float


def _session_payload(group: sessions.SessionGroup) -> ReidSession:
    return {
        "id": group.id,
        "stems": list(group.stems),
        "players": list(group.players),
        "counts": group.counts,
        "shared": group.shared,
        "n_assigned": group.n_assigned,
        "is_isolated": group.is_isolated,
        "models": {stem: store.embedded_models(stem) for stem in group.stems},
    }


@router.get("/status")
def status() -> ReidTrainStatus:
    """Session grouping, per-model coverage, existing exports, active job.

    Everything here is scoped to *finished* videos — the ones the Done button
    marked — because those are the only cuts that train. Videos still being
    labeled are surfaced only as ``pending_videos`` so the page can nudge the
    user to finish them, never as training material.
    """
    groups = sessions.build_sessions(done_only=True)
    ready = [stem for g in groups for stem in g.stems]
    pending = len(sessions.labeled_stems()) - len(ready)
    registry = build_embedders()
    return {
        "sessions": [_session_payload(g) for g in groups],
        "models": [
            {
                "name": name,
                "labeled_videos": sum(1 for s in ready if name in store.embedded_models(s)),
                "threshold": threshold_calibration(name),
            }
            for name in registry
        ],
        "totals": {
            "ready_videos": len(ready),
            "pending_videos": pending,
            "assigned_events": sum(g.n_assigned for g in groups),
            "identities": sum(len(g.players) for g in groups),
            "sessions": len(groups),
        },
        "datasets": dataset.list_datasets(),
        "split_modes": list(dataset.SPLIT_MODES),
        "reid_engine_available": reid_engine_available(),
        "runs": checkpoints.list_checkpoints(),
        "active_job": active.to_dict() if (active := job_manager.active_job(JobType.REID_DATASET_EXPORT, JobType.REID_TRAIN)) else None,
    }


@router.get("/runs")
def runs() -> ReidRuns:
    """Stable official default followed by unpromoted training candidates."""
    return {"runs": checkpoints.list_checkpoints()}


def _eval_sources(groups) -> list[Path]:
    """Every file the evaluation derives from — the cache's invalidation key."""
    paths: list[Path] = []
    for g in groups:
        for stem in g.stems:
            paths.append(store.players_path(stem))
            paths.append(extraction_store.records_path(stem))
            for model in store.embedded_models(stem):
                paths.append(store.embedding_path(stem, model))
    return paths


@router.get("/performance")
async def performance(model: str | None = None) -> ReidPerfData:
    """Per-model, per-session separability plus threshold suggestions.

    Note this takes ``model=`` rather than the other train routers' ``run=``:
    there are no training runs here yet, there are embedders.
    """
    groups = sessions.build_sessions(done_only=True)
    if not groups:
        return {"models": [], "evaluated_at": time.time()}
    registry = list(build_embedders())
    if model is not None:
        if model not in registry:
            raise HTTPException(400, f"Unknown embedder: {model} (have: {', '.join(registry)})")
        registry = [model]

    def compute() -> ReidPerfData:
        return {**evaluate.evaluate_models(groups, registry), "evaluated_at": time.time()}

    try:
        # Off the event loop: numpy holds the GIL for the matmuls.
        return await asyncio.to_thread(
            _eval_cache.get, (tuple(g.id for g in groups), tuple(registry)), _eval_sources(groups), compute
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


def _plan(split_mode: str, test_ratio: float, seed: int, masked: bool):
    groups = sessions.build_sessions(done_only=True)
    if not groups:
        pending = len(sessions.labeled_stems())
        if pending:
            raise HTTPException(
                400,
                f"No finished videos — {pending} labeled video(s) are still in progress. "
                "Mark labeling done on the ReID Label page to include them.",
            )
        raise HTTPException(400, "No labeled videos — assign players on the ReID Label page first")
    try:
        return dataset.plan_export(
            groups,
            split_mode=split_mode,
            test_ratio=test_ratio,
            seed=seed,
            masked=masked,
            links_for=track_keys,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/export", response_class=Response)
def export_plan(
    split_mode: str = "auto",
    test_ratio: float = 0.25,
    seed: int = 42,
    masked: bool = False,
) -> Response:
    """The export plan as ndjson — inspect it before writing anything."""
    plan = _plan(split_mode, test_ratio, seed, masked)
    return Response(
        dataset.export_manifest_jsonl(plan),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="reid_dataset_plan.jsonl"'},
    )


@router.post("/export", response_model=JobSummary)
async def start_export(req: ReidExportRequest) -> dict:
    """Write the dataset to REID_DATASETS_DIR as a cancellable job."""
    plan = _plan(req.split_mode, req.test_ratio, req.seed, req.masked)
    if not plan.samples:
        raise HTTPException(400, "Nothing to export — every labeled event was dropped (see the plan)")

    name = req.name or f"reid_{plan.config['split_mode']}_{time.strftime('%Y%m%d-%H%M%S')}"
    if "/" in name or name.startswith("."):
        raise HTTPException(400, f"Invalid dataset name: {name}")
    root = REID_DATASETS_DIR / name
    if root.exists() and not req.overwrite:
        raise HTTPException(409, f"Dataset {name} already exists (enable overwrite)")

    job = job_manager.create_job(
        JobType.REID_DATASET_EXPORT,
        {"name": name, "counts": plan.counts, "config": plan.config, "dropped": plan.dropped},
        name=f"ReID dataset ({plan.counts['n_samples']} crops)",
    )

    async def run_job() -> None:
        try:
            await job_manager.update_job(job.id, status=JobStatus.RUNNING, message="Writing dataset...")
            # Two small files; still off the event loop for the fs round trips.
            result = await asyncio.to_thread(dataset.write_export, plan, root)
            await job_manager.update_job(
                job.id,
                status=JobStatus.COMPLETED,
                progress=1.0,
                message=f"{result['n_samples']} samples -> {name}",
                params={**job.params, **result},
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — surfaced onto the job
            log.exception("ReID dataset export failed")
            await fail_job_from_exc(job.id, exc)

    job_manager.attach_task(job, asyncio.create_task(run_job()))
    return job.to_dict()


# ── training ─────────────────────────────────────────────────────────────


def _train_parsers() -> list[ProgressParser]:
    """REID_PROGRESS JSON lines → job progress/params (Contract C).

    One parser, defensive body handling — unlike SPOT there is no zoo of
    print formats to regex over.
    """
    import json as _json

    def handle(match) -> dict | None:
        try:
            data = _json.loads(match.group(1))
        except ValueError:
            return None
        phase = data.get("phase")
        if phase == "train":
            epoch, epochs = data.get("epoch", 1), max(1, data.get("epochs", 1))
            step, steps = data.get("step", 0), max(1, data.get("steps", 1))
            return {
                "progress": min(1.0, ((epoch - 1) + step / steps) / epochs),
                "message": f"epoch {epoch}/{epochs} · step {step}/{steps} · loss {data.get('loss')}",
            }
        if phase == "eval":
            return {
                "message": f"epoch {data.get('epoch')} · mAP {data.get('m_ap')} · rank1 {data.get('rank1')}",
                "params": {"last_eval": data},
            }
        if phase == "best":
            return {
                "message": f"new best · epoch {data.get('epoch')} · {data.get('value')}",
                "params": {"best": data},
            }
        return None

    return [ProgressParser(rf"{REID_PROGRESS_PREFIX}(\{{.*\}})", handle)]


@router.post("/train", response_model=JobSummary)
async def train(req: ReidTrainRequest) -> dict:
    """Fine-tune yp-reid on an exported dataset, as a GPU-locked job.

    The subprocess writes the checkpoint package itself on every new best
    (Contract B), so a kill mid-run still leaves the best-so-far candidate
    usable. Candidates never replace the fixed official default implicitly.
    """
    dataset_root = REID_DATASETS_DIR / req.dataset
    if "/" in req.dataset or req.dataset.startswith(".") or not dataset_root.is_dir():
        raise HTTPException(404, f"Unknown dataset: {req.dataset}")
    run_name = req.run_name or f"reid_{time.strftime('%Y%m%d-%H%M%S')}"
    if "/" in run_name or run_name.startswith("."):
        raise HTTPException(400, f"Invalid run name: {run_name}")
    if run_name == checkpoints.DEFAULT_CHECKPOINT_PACKAGE:
        raise HTTPException(
            400,
            f"{run_name} is the reserved official baseline and cannot be overwritten by training",
        )
    export_dir = REID_CHECKPOINTS_DIR / run_name
    if export_dir.exists() and not req.overwrite:
        raise HTTPException(409, f"Checkpoint package {run_name} already exists (enable overwrite)")
    init_package: Path | None = None
    if req.init_checkpoint:
        try:
            init_package = checkpoints.resolve_checkpoint(req.init_checkpoint)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            raise HTTPException(400, f"Bad init_checkpoint: {exc}") from exc
    if not REID_PYTHON.exists():
        raise HTTPException(503, f"yp-reid venv missing: {REID_PYTHON} (run `uv sync` in yp-reid)")

    cmd = [
        str(REID_PYTHON), "-m", REID_TRAIN_MODULE,
        "--dataset", str(dataset_root),
        "--run-name", run_name,
        "--export-dir", str(export_dir),
        "--epochs", str(req.epochs),
        "--batch-size", str(req.batch_size),
        "--lr", str(req.lr),
    ]
    if init_package is not None:
        cmd += ["--init-checkpoint", str(init_package)]

    job = job_manager.create_job(
        JobType.REID_TRAIN,
        {"dataset": req.dataset, "run_name": run_name, "epochs": req.epochs,
         "batch_size": req.batch_size, "lr": req.lr, "init_checkpoint": req.init_checkpoint},
        name=f"ReID train ({req.dataset} → {run_name})",
    )

    async def run_job() -> None:
        try:
            await job_manager.update_job(job.id, status=JobStatus.RUNNING, message="Waiting for GPU...")
            async with job_manager.gpu_lock:
                rc, last_line = await stream_subprocess(
                    job.id,
                    gpu_run.wrapped(cmd),
                    cwd=REID_PKG_DIR,
                    env={**os.environ, "PYTHONUNBUFFERED": "1",
                         REID_CONTRACT_VERSION_ENV: REID_CONTRACT_VERSION},
                    parsers=_train_parsers(),
                    is_key_line=lambda t: '"phase":"eval"' in t or '"phase":"best"' in t,
                    tee_to_terminal=True,
                    log_path=REID_PKG_DIR / "exp" / run_name / "terminal.log",
                )
            if rc != 0:
                raise RuntimeError(subprocess_failure("yp-reid training", rc, last_line))
            manifest = checkpoints.read_manifest(export_dir)  # proves the package landed
            await job_manager.update_job(
                job.id,
                status=JobStatus.COMPLETED,
                progress=1.0,
                message=f"Training complete: {run_name} (best {manifest.get('best')})",
                params={**job.params, "package": checkpoints.checkpoint_ref(export_dir),
                        "best": manifest.get("best"), "metrics": manifest.get("metrics")},
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — surfaced onto the job
            log.exception("ReID training failed")
            await fail_job_from_exc(job.id, exc)

    job_manager.attach_task(job, asyncio.create_task(run_job()))
    return job.to_dict()
