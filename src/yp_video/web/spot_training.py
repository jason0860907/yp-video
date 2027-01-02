"""The one SPOT training launcher behind Fusion Train.

Every recipe — rally, rally + winner, action, action + rally + winner
(+ actor) — is the same trainer with a different task list. This module owns the run naming,
the command builder and ``start_training_job`` once; which labels a recipe
draws from is ``label_sources``, and what the recipe trains is the contract
registry (``RECIPES`` / ``TASKS``). The router stays HTTP-thin.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import NamedTuple

from fastapi import HTTPException

from yp_video.action import training
from yp_video.action.prelabel import resolve_checkpoint_path
from yp_video.action.training_labels import TRAINED_AS
from yp_video.config import (
    ACTION_AUDIO_DIR,
    CUTS_DIRS,
    SPOT_AUDIO_PRECOMPUTE_MODULE,
    SPOT_CHECKPOINTS_DIR,
    SPOT_DIR,
    SPOT_PYTHON,
    SPOT_TRAIN_MODULE,
)
from yp_video.contracts.action import (
    ACTION_CONTRACT_VERSION,
    ACTION_CONTRACT_VERSION_ENV,
    RECIPES,
    TASKS,
    Recipe,
    spotting_task,
    spotting_tasks,
)
from yp_video.core import gpu_run
from yp_video.web.job_helpers import (
    fail_job_from_exc,
    stream_subprocess,
    subprocess_failure,
    terminal_prefix,
)
from yp_video.web.jobs import JobType, job_manager
from yp_video.web.label_sources import (
    PreparedLabels,
    check_task_supervision,
    label_stem,
    source_for,
)
from yp_video.web.r2_client import materialized_cut, resolve_cut
from yp_video.web.spot_runs import (
    PackageExporter,
    TrainProgress,
    dedupe_run_name,
    export_checkpoint_package,
    make_train_parsers,
    spot_run_name,
    validate_checkpoint_dir,
)
from yp_video.web.train_requests import FusionTrainRequest

log = logging.getLogger(__name__)

PROGRESS_KEY = "spot_train_progress"

#: The per-epoch headline line ``make_train_parsers`` reads, per spotting task.
HEADLINE_PATTERNS = {
    "rally": r"Segment mAP \(mean over tIoU\):\s*([0-9.]+)%",
    "action": r"Harmonic mean \(temporal and spatial mAPs\):\s*([0-9.]+)%",
}

class TaskOption(NamedTuple):
    """One recipe-tuning request field and the yp-spot flag it becomes."""

    field: str
    flag: str
    #: ``key=value`` prefix of the flag's argument; None passes the bare value.
    key: str | None
    #: The value that means "trainer default": the flag is left out.
    omit: object = None


#: Every recipe-specific request field that reaches the trainer, in command
#: order. Emitted only when the field is in the recipe's ``fields``.
TASK_OPTIONS: tuple[TaskOption, ...] = (
    TaskOption("action_sample_fps", "--task_sample_fps", "action"),
    TaskOption("rally_sample_fps", "--task_sample_fps", "rally"),
    TaskOption("winner_sample_fps", "--task_sample_fps", "winner"),
    TaskOption("rally_clip_len", "--task_clip_len", "rally"),
    TaskOption("winner_clip_len", "--task_clip_len", "winner"),
    TaskOption("action_learning_rate", "--task_learning_rate", "action"),
    TaskOption("rally_learning_rate", "--task_learning_rate", "rally"),
    TaskOption("winner_learning_rate", "--task_learning_rate", "winner"),
    TaskOption("audio_learning_rate", "--audio_learning_rate", None),
    TaskOption("action_stream_weight", "--task_stream_weight", "action", omit=1),
    TaskOption("rally_stream_weight", "--task_stream_weight", "rally", omit=1),
    TaskOption("winner_stream_weight", "--task_stream_weight", "winner", omit=1),
    TaskOption("actor_stream_weight", "--task_stream_weight", "actor", omit=1),
    TaskOption("action_fg_upsample", "--task_fg_upsample", "action"),
    TaskOption("action_dilate_len", "--task_dilate_len", "action", omit=0),
    TaskOption("action_block_upsample", "--action_class_upsample", "block"),
)

_RUN_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")


def recipe_token(recipe: Recipe) -> str:
    """Compact task token used in immutable run names."""
    tasks = recipe.tasks
    if "action" in tasks and "rally" in tasks:
        token = "act_ral_win" if "winner" in tasks else "act_ral"
        return f"{token}_actor" if "actor" in tasks else token
    if "action" in tasks:
        return "act_actor" if "actor" in tasks else "act"
    return "ral_win" if "winner" in tasks else "ral"


def resolve_run_name(req: FusionTrainRequest, recipe: Recipe) -> str:
    name = req.run_name or dedupe_run_name(
        spot_run_name(
            views=req.camera_views, task=recipe_token(recipe), feature_arch=req.feature_arch
        ),
        SPOT_DIR / "exp",
    )
    if not _RUN_NAME_RE.fullmatch(name) or name.startswith("."):
        raise HTTPException(
            400, "Run name may contain only letters, numbers, dot, underscore and dash"
        )
    return name


def _resolve_init_checkpoint(req: FusionTrainRequest) -> Path | None:
    if not req.init_checkpoint:
        return None
    path = resolve_checkpoint_path(req.init_checkpoint, root=SPOT_CHECKPOINTS_DIR)
    if not path.exists():
        raise HTTPException(400, f"Init checkpoint not found: {path}")
    return path


def _audio_backend(req: FusionTrainRequest, recipe: Recipe) -> str:
    """Audio belongs to the Action stream; Rally-only products stay visual."""
    return req.audio_backend if "action" in recipe.tasks else "none"


def _audio_precompute_command(
    backend: str, *, label_files: list[Path], audio_dir: Path
) -> list[str]:
    """``yp_spot.audio.precompute`` over run-local labels. Features are keyed
    by video and reused across runs (already-cached videos are skipped); a
    video with no local cut is skipped too (see _precompute_audio). Its model
    runs on the GPU, so it steps aside like the training."""
    return gpu_run.wrapped([
        str(SPOT_PYTHON),
        "-m",
        SPOT_AUDIO_PRECOMPUTE_MODULE,
        "--label-file",
        *(str(p) for p in label_files),
        "--video-root",
        *(str(d) for d in CUTS_DIRS),
        "--out",
        str(audio_dir),
        "--backend",
        backend,
    ])


def build_command(
    req: FusionTrainRequest,
    recipe: Recipe,
    prepared: PreparedLabels,
    *,
    save_dir: Path,
    init_checkpoint: Path | None,
    audio_dir: Path | None,
) -> list[str]:
    spotting = spotting_tasks(recipe.tasks)
    cmd = [
        str(SPOT_PYTHON),
        "-m",
        SPOT_TRAIN_MODULE,
        prepared.dataset,
        str(prepared.frame_dir),
        # Second -m is yp_spot.train's own feature-arch flag, not python's.
        "-m",
        req.feature_arch,
        "-t",
        req.temporal_arch,
        "--tasks",
        ",".join(recipe.tasks),
        "--clip_len",
        str(req.clip_len),
        "--batch_size",
        str(req.batch_size),
        "--acc_grad_iter",
        str(req.acc_grad_iter),
        "--num_epochs",
        str(req.num_epochs),
        "--warm_up_epochs",
        str(req.warm_up_epochs),
        "--learning_rate",
        str(req.learning_rate),
        "--num_workers",
        str(req.num_workers),
        "--criterion",
        req.criterion,
        "--start_val_epoch",
        str(req.start_val_epoch),
        "-s",
        str(save_dir),
        *prepared.extra_args,
    ]
    # Every label stream the recipe trains names its own audio backend.
    for task in ("action", "rally", "winner"):
        if task in recipe.tasks:
            backend = _audio_backend(req, recipe) if task == "action" else "none"
            cmd.extend(["--task_audio_backend", f"{task}={backend}"])
    # The request rejects a field the recipe does not show, so a field outside
    # recipe.fields holds its default and is never sent.
    for option in TASK_OPTIONS:
        value = getattr(req, option.field)
        if option.field in recipe.fields and value is not None and value != option.omit:
            arg = f"{option.key}={value}" if option.key else str(value)
            cmd.extend([option.flag, arg])
    if audio_dir is not None:
        cmd.extend(["--audio_dir", str(audio_dir)])
    if init_checkpoint is not None:
        cmd.extend(["--init_checkpoint", str(init_checkpoint)])
    if req.epoch_num_frames is not None:
        cmd.extend(["--epoch_num_frames", str(req.epoch_num_frames)])
    if req.activation_checkpointing:
        cmd.append("--activation_checkpointing")
    if req.location_stride is not None:
        cmd.extend(["--location_stride", str(req.location_stride)])
    if req.separate_ball_labels:
        # Nine classes train; the headline scores the shipped folding (one
        # source: the training snapshot's own TRAINED_AS).
        for label, scored_as in TRAINED_AS.items():
            cmd.extend(["--eval_label_as", f"{label}={scored_as}"])
    if req.freeze_backbone:
        cmd.append("--freeze_backbone")

    if req.validation == "ratio":
        for task in spotting:
            cmd.extend(["--task_label_dir", f"{task}={prepared.label_dirs[task]}"])
        cmd.extend(["--val_ratio", str(req.val_ratio), "--split_seed", str(req.split_seed)])
    elif req.validation == "manual":
        for task in spotting:
            split_dir = save_dir / "label-splits" / task
            cmd.extend(["--task_train_labels", f"{task}={split_dir / 'train'}"])
            cmd.extend(["--task_val_labels", f"{task}={split_dir / 'val'}"])
    else:
        # The same labels for train and validation: yp-spot reads that as a
        # final fit, not a leak.
        for task in spotting:
            label_dir = prepared.label_dirs[task]
            cmd.extend(["--task_train_labels", f"{task}={label_dir}"])
            cmd.extend(["--task_val_labels", f"{task}={label_dir}"])
    return cmd


@asynccontextmanager
async def _fetched(cut: Path) -> AsyncIterator[None]:
    """``materialized_cut`` off the event loop. A cancel waits for a download
    in progress, so the cut never stays behind."""
    materialized = materialized_cut(cut)
    fetch = asyncio.ensure_future(asyncio.to_thread(materialized.__enter__))
    try:
        await asyncio.shield(fetch)
        yield
    finally:
        await asyncio.wait([fetch])
        if fetch.exception() is None:
            await asyncio.to_thread(materialized.__exit__, None, None, None)


async def _precompute_audio(job_id: str, backend: str, label_files: list[Path], audio_dir: Path) -> int:
    """Audio features for every labelled video. One whose cut lives only in R2
    is fetched into the layout, precomputed and removed again, one at a time so
    the disk never holds more than one extra cut. Returns how many of those ran."""
    async def precompute(files: list[Path]) -> None:
        rc, last_line = await stream_subprocess(
            job_id, _audio_precompute_command(backend, label_files=files, audio_dir=audio_dir), cwd=SPOT_DIR,
        )
        if rc != 0:
            raise RuntimeError(subprocess_failure("Audio precompute", rc, last_line))

    await precompute(label_files)
    done = 0
    for label_file in label_files:
        video = label_stem(label_file.name)
        if (audio_dir / f"{video}.npy").exists():
            continue
        cut = await asyncio.to_thread(resolve_cut, f"{video}.mp4")
        if cut is None:
            raise RuntimeError(f"No cut for {video}: its audio features cannot be computed")
        async with _fetched(cut):
            await precompute([label_file])
        done += 1
    return done


def _export_package(
    *,
    run_dir: Path,
    package_dir: Path,
    req: FusionTrainRequest,
    recipe: Recipe,
    prepared: PreparedLabels,
    cmd: list[str],
) -> dict:
    return export_checkpoint_package(
        run_dir=run_dir,
        package_dir=package_dir,
        checkpoints_root=SPOT_CHECKPOINTS_DIR,
        recipe=recipe.id,
        tasks=recipe.tasks,
        label_subdirs=prepared.label_subdirs,
        training={
            "recipe": recipe.id,
            "validation": req.validation,
            "dataset": prepared.dataset,
            "frame_dir": str(prepared.frame_dir),
            "camera_views": req.camera_views,
            "init_checkpoint": req.init_checkpoint or "",
            "label_summary": prepared.summary,
        },
        cmd=cmd,
        # Mixed-FPS training selects one macro-best epoch for the shared
        # backbone. Every predict surface therefore loads the same weights;
        # per-task metrics remain descriptive, not alternate checkpoints.
        serveable_tasks=(
            []
            if len(spotting_tasks(recipe.tasks)) > 1
            else [t for t in recipe.tasks if TASKS[t].serveable]
        ),
    )


async def start_training_job(req: FusionTrainRequest) -> dict:
    if not SPOT_DIR.exists() or not SPOT_PYTHON.exists():
        raise HTTPException(503, f"SPOT is not available at {SPOT_DIR}")
    recipe = RECIPES[req.recipe]
    init_checkpoint = _resolve_init_checkpoint(req)
    name = resolve_run_name(req, recipe)
    save_dir = SPOT_DIR / "exp" / name
    checkpoint_dir = validate_checkpoint_dir(
        SPOT_CHECKPOINTS_DIR / name, root=SPOT_CHECKPOINTS_DIR
    )
    if save_dir.exists() or checkpoint_dir.exists():
        raise HTTPException(409, f"Run {name} already exists; run names are immutable")
    source = source_for(recipe)

    job = job_manager.create_job(
        JobType.SPOT_TRAIN,
        {
            "recipe": recipe.id,
            "tasks": list(recipe.tasks),
            "save_dir": str(save_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "init_checkpoint": str(init_checkpoint) if init_checkpoint else "",
            "gpu": req.gpu,
            "epochs": req.num_epochs,
            "feature_arch": req.feature_arch,
            "criterion": req.criterion,
            "validation": req.validation,
            "camera_views": req.camera_views,
        },
        name=f"Fusion Train · {recipe.name} ({name})",
    )

    async def run_job() -> None:
        exporter: PackageExporter | None = None
        try:
            await job_manager.update_job(
                job.id, status="running", message=f"Preparing {recipe.name} labels..."
            )
            loop = asyncio.get_running_loop()

            def frame_progress(done: int, total: int, message: str) -> None:
                progress = 0.02 + (0.16 * done / total if total else 0.0)
                loop.call_soon_threadsafe(
                    lambda progress=progress, message=message: asyncio.ensure_future(
                        job_manager.update_job(job.id, progress=progress, message=message)
                    )
                )

            save_dir.mkdir(parents=True, exist_ok=True)
            prepared = await asyncio.to_thread(
                source.prepare, req, recipe, save_dir=save_dir, progress=frame_progress
            )
            check_task_supervision(recipe, prepared)
            label_summary = dict(prepared.summary)
            if prepared.prediction_stems:
                label_summary["prediction_label_videos"] = sorted(prepared.prediction_stems)
            if req.validation == "manual":
                wanted = {label_stem(entry) for entry in req.validation_videos}
                leaked = prepared.prediction_stems & wanted
                if leaked:
                    raise RuntimeError(
                        "Validation video(s) carry prediction labels only — "
                        "they cannot validate: " + ", ".join(sorted(leaked))
                    )
                splits = {}
                for task_name, label_dir in prepared.label_dirs.items():
                    splits[task_name] = await asyncio.to_thread(
                        training.materialize_holdout_split,
                        label_dir,
                        wanted,
                        split_dir=save_dir / "label-splits" / task_name,
                        known_stems=prepared.all_stems,
                    )
                label_summary["splits"] = splits
            prepared.summary = label_summary
            await job_manager.update_job(
                job.id,
                progress=0.2,
                message="Training labels ready.",
                params={**job.params, "training_labels": label_summary},
            )

            audio_dir = None
            backend = _audio_backend(req, recipe)
            if backend != "none":
                audio_dir = ACTION_AUDIO_DIR / backend
                audio_dir.mkdir(parents=True, exist_ok=True)
                label_files = sorted(prepared.label_dirs["action"].glob(TASKS["action"].label_glob))
                if not label_files:
                    raise RuntimeError("No action labels to precompute audio from")
                await job_manager.update_job(
                    job.id, message=f"Precomputing {backend} audio features..."
                )
                fetched = await _precompute_audio(job.id, backend, label_files, audio_dir)
                if fetched:
                    print(f"{terminal_prefix(job)}Audio features of {fetched} R2-only cut(s) precomputed", flush=True)

            cmd = build_command(
                req, recipe, prepared,
                save_dir=save_dir, init_checkpoint=init_checkpoint, audio_dir=audio_dir,
            )
            await job_manager.update_job(
                job.id,
                params={**job.params, "command": cmd, "frame_dir": str(prepared.frame_dir)},
                message="Waiting for GPU...",
            )
            async with job_manager.gpu_lock:
                await job_manager.update_job(
                    job.id, message=f"Starting SPOT {recipe.name} training..."
                )
                ctx = TrainProgress(epochs=req.num_epochs)
                exporter = PackageExporter(
                    job.id,
                    save_dir,
                    lambda: _export_package(
                        run_dir=save_dir,
                        package_dir=checkpoint_dir,
                        req=req,
                        recipe=recipe,
                        prepared=prepared,
                        cmd=cmd,
                    ),
                )
                parsers, is_key_line = make_train_parsers(
                    ctx,
                    params_key=PROGRESS_KEY,
                    criterion=req.criterion,
                    headline_pattern=(
                        r"Mean spotting mAP:\s*([0-9.]+)%"
                        if len(spotting_tasks(recipe.tasks)) > 1
                        else HEADLINE_PATTERNS[spotting_task(recipe.tasks)]
                    ),
                    on_new_best=lambda: exporter.schedule(ctx.best_epoch, "new_best"),
                )
                env = {
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONPATH": (
                        f"{SPOT_DIR}{os.pathsep}{os.environ['PYTHONPATH']}"
                        if os.environ.get("PYTHONPATH")
                        else str(SPOT_DIR)
                    ),
                    "CUDA_VISIBLE_DEVICES": str(req.gpu),
                    # Variable per-batch allocations fragment the caching
                    # allocator (a 2026-09-02 run died at epoch 24 with
                    # 12 GiB reserved-but-unallocated).
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                    ACTION_CONTRACT_VERSION_ENV: ACTION_CONTRACT_VERSION,
                }
                rc, last_line = await stream_subprocess(
                    job.id,
                    gpu_run.wrapped(cmd),
                    cwd=SPOT_DIR,
                    env=env,
                    parsers=parsers,
                    is_key_line=is_key_line,
                    tee_to_terminal=True,
                    log_path=save_dir / "terminal.log",
                )
            if rc != 0:
                raise RuntimeError(subprocess_failure("SPOT training", rc, last_line))
            checkpoint_summary = await exporter.export_once(
                expected_epoch=None, reason="completed", update_job=False
            )
            if checkpoint_summary is None:
                raise RuntimeError(
                    f"Training finished but no checkpoint package was exported to {checkpoint_dir}"
                )
            await job_manager.update_job(
                job.id,
                status="completed",
                progress=1.0,
                message=f"{recipe.name} training complete: {checkpoint_dir}",
                params={**job.params, "checkpoint_package": checkpoint_summary},
            )
        except asyncio.CancelledError:
            await _export_after_stop(job.id, exporter, "cancelled")
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"{terminal_prefix(job)}Failed: {type(exc).__name__}: {exc}", flush=True)
            log.exception("SPOT training failed")
            await _export_after_stop(job.id, exporter, "failed")
            await fail_job_from_exc(job.id, exc)

    task = asyncio.create_task(run_job())
    job_manager.attach_task(job, task)
    return job.to_dict()


async def _export_after_stop(
    job_id: str, exporter: PackageExporter | None, reason: str
) -> None:
    """Keep whatever best epoch a stopped run reached."""
    if exporter is None:
        return
    try:
        summary = await exporter.export_once(
            expected_epoch=None, reason=reason, update_job=False
        )
    except Exception:  # noqa: BLE001
        log.exception("Failed to export checkpoint package after %s", reason)
        return
    if summary:
        job_obj = job_manager.get_job(job_id)
        await job_manager.update_job(
            job_id,
            params={**(job_obj.params if job_obj else {}), "checkpoint_package": summary},
        )
