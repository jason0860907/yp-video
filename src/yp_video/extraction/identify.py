"""One video in, anonymous player-pairing suggestions out.

Every stage already exists and answers one question (tracking: who is on
court over time; extraction: who is on each action frame; association: who
acted; embedding + clustering: who looks like whom). What did not exist is a
caller that runs them in order without a person clicking through the Film
Room — this module is that caller, plus the one genuinely new piece: an
exporter that groups unit-level appearances at the model's calibrated cutoff
and picks representative full frames so a UI can confirm who each person is.

Runs against the VIDEOS_DIR layout like everything else. A caller that wants
an isolated run (the selfhost worker) stages a minimal layout in a scratch
directory and points ``YP_VIDEOS_DIR`` at it in a subprocess — the same
process-boundary pattern yp-spot and yp-reid already use — with
``YP_REID_CHECKPOINTS_DIR`` kept on the real checkpoint store.

This orchestration belongs in the extraction roof because it is the only layer
allowed to combine tracking, actor association, extraction and ReID. The
``__main__`` CLI is the subprocess entry point. It reports progress as
``PROGRESS <percent> 100 <message>`` lines on stdout, one phase-weighted
number so the caller needs no knowledge of the stages.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from yp_video.core.frames import video_geometry
from yp_video.core.progress import ProgressFn

#: Overall-percent band per phase, tuned to measured cost: dense tracking is
#: the GPU bill (~14.5 ms/frame over every rally frame); everything after it
#: is seconds to a few minutes.
_BANDS = {
    "tracking": (0, 58),
    "ball": (58, 62),
    "detecting": (62, 68),
    "associating": (68, 76),
    "cropping": (76, 80),
    "embedding": (80, 94),
    "clustering": (94, 99),
}


#: Tracking detects every 2nd frame: tracking F1 held (0.44 vs 0.39 at
#: stride 1, measured with McByte++) while the dense pass costs 2.5× less.
TRACKING_STRIDE = 2


@dataclass(frozen=True)
class UnitImage:
    """One complete source-video frame with this appearance boxed."""

    path: Path
    #: The person's box within this image, as [x0, y0, x1, y1] in 0–1.
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class _UnitFrames:
    key: str
    event_ids: tuple[str, ...]
    images: tuple[UnitImage, ...]


@dataclass(frozen=True)
class IdentifyUnit:
    """One person's appearances within the video, as far as tracking can tell — a
    tracklet, or a lone action when tracking lost them.

    THE thing a player gets attached to. The App groups units into players
    from ``IdentifyResult.vectors``; correcting one member never changes any
    other unit.
    """

    key: str
    #: Action events this unit performed — the join back to the analysis result.
    event_ids: tuple[str, ...]
    #: Representative photos, best-first (nearest this unit's own centroid).
    images: tuple[UnitImage, ...]


@dataclass(frozen=True)
class IdentifyResult:
    embedder: str
    units: tuple[IdentifyUnit, ...]
    #: (n_units, dim) float32 L2-normalized unit centroids, rows in ``units``
    #: order — what the app groups players from. (0, 0) without units.
    vectors: np.ndarray
    #: Event id → the actor's feet in the frame, or why there are none
    #: (extraction/feet.py) — what a court calibration later places on the
    #: floor, after this run's records are gone.
    feet: dict[str, list[float] | str]
    #: Event id → the actor's box at the contact, normalized [x1, y1, x2, y2]
    #: (extraction/feet.py) — what an exported clip frames its camera around.
    actors: dict[str, list[float]]
    #: The ball track over the flights between touches (ball/track.py) — what
    #: the court fits 3D trajectories to. None when the video has no events.
    ball: dict | None
    #: Lines along the court paint of the main camera position
    #: (extraction/court_prefill.main_fields), normalized — what the app
    #: pre-draws on the first court calibration.
    court_guides: list
    #: Floor landmark → normalized point of the main position, when its court
    #: was accepted — what the app places on the first court calibration.
    court_points: dict
    #: Every camera position's court (court/autocal.to_json), or None when
    #: there is none (no kept frames, or the fit failed or timed out).
    court_auto: dict | None


def identify_players(
    video_path: Path,
    *,
    fusion_checkpoint: Path,
    reps_per_unit: int = 3,
    court_calibrations: list[dict] = (),
    court_evidence: Path | None = None,
    on_progress: ProgressFn | None = None,
) -> IdentifyResult:
    """Track → detect → associate → embed → group one video, end to end.

    Prerequisites on disk (the same ones the Film Room stages require): rally
    spans (core/rallies.py) and an action annotation file
    (extraction/store.action_annotation_path). Raises when either is missing.

    ``fusion_checkpoint`` pins one package: the fusion model with its actor
    head.

    Perception is dense RF-DETR Seg + ByteTrack + GTA at stride 2: tracklets
    hold one person far longer (pairwise F1 .477 → .633 over plain ByteTrack
    on six labeled sideline videos). Those tracklets carry the identity
    vectors — extraction/windows.py embeds masked crops averaged over ±1 s of
    the actor's tracklet — and they are the actor candidates: the
    person/action head picks among each event's tracklets within ±3 frames
    (actor hit 82.6% on the model's 7-video validation split).
    """
    # Deferred imports: this module is also imported for its dataclasses by
    # code that must not pull the GPU stack in.

    from yp_video.actor.candidates import track_paths
    from yp_video.actor.person_action import build_policy
    from yp_video.ball.track import track_video as track_ball
    from yp_video.extraction import links
    from yp_video.extraction.court_prefill import CourtRun, court_job, main_fields
    from yp_video.extraction.feet import actor_boxes, actor_feet
    from yp_video.extraction.pipeline import detect_video, load_events
    from yp_video.extraction.reassociate import reassociate_video
    from yp_video.extraction.windows import WINDOWED_EMBEDDER, embed_tracklet_windows
    from yp_video.reid import identity
    from yp_video.tracklets.tracking import track_video

    embedder = WINDOWED_EMBEDDER
    stem = video_path.stem
    events = load_events(stem)
    if not events:
        return IdentifyResult(
            embedder=embedder, units=(),
            vectors=np.empty((0, 0), np.float32), feet={}, actors={},
            ball=None, court_guides=[], court_points={}, court_auto=None,
        )

    track_video(
        video_path, stride=TRACKING_STRIDE,
        event_frames={e["frame"] for e in events}, on_progress=_banded(on_progress, "tracking"),
    )
    # The court needs only what tracking kept; it runs beside the GPU stages below.
    court_run = CourtRun(court_job, stem, str(video_path), list(court_calibrations),
                         None if court_evidence is None else str(court_evidence))
    try:
        ball = track_ball(video_path, _touch_frames(stem), on_progress=_banded(on_progress, "ball"))
        detect_video(video_path, on_progress=_banded(on_progress, "detecting"))
        geometry = video_geometry(video_path)
        width, height = geometry.width, geometry.height
        policy = build_policy(video_path, fusion_checkpoint, events, width=width, height=height,
                              tracks=track_paths(stem), on_progress=_banded(on_progress, "associating"))
        reassociate_video(video_path, policy, on_progress=_banded(on_progress, "cropping"))
        embed_tracklet_windows(stem, video_path, on_progress=_banded(on_progress, "embedding"))

        feet = actor_feet(stem, events)
        actors = actor_boxes(stem, events)
        if on_progress:
            on_progress(_BANDS["clustering"][0], 100, "creating pairing suggestions...")
        unit_links = links.track_keys(stem)
        records, matrix = identity.load_embeddings(stem, model=embedder)
        tracked = identity.build_units(records, unit_links)

        # Photos first, suggestions second. Units with nothing on disk are dropped
        # before grouping so the fixed suggestion ids describe only shipped units.
        exported, kept = _with_images(stem, video_path, records, matrix, tracked, reps_per_unit)
        unit_matrix = identity.unit_centroids(kept, matrix)
        identified = tuple(
            IdentifyUnit(
                key=unit.key,
                event_ids=unit.event_ids,
                images=unit.images,
            )
            for unit in exported
        )
    except BaseException:
        court_run.cancel()
        raise
    court_auto = court_run.result()
    court_guides, court_points = main_fields(court_auto)
    if on_progress:
        on_progress(100, 100, f"{len(identified)} appearances suggested")
    return IdentifyResult(
        embedder=embedder,
        units=identified,
        vectors=unit_matrix.astype(np.float32),
        feet=feet,
        actors=actors,
        ball=ball,
        court_guides=court_guides,
        court_points=court_points,
        court_auto=court_auto,
    )


def _touch_frames(stem: str) -> list[int]:
    """Every touch's frame, score included — unlike load_events, which drops
    what names nobody: a score is where a flight came down."""
    from yp_video.core.jsonl import read_jsonl_cached
    from yp_video.extraction.store import action_annotation_path

    _meta, rows = read_jsonl_cached(action_annotation_path(stem))
    return [int(r["frame"]) for r in rows if r.get("frame") is not None]


def _banded(on_progress: ProgressFn | None, phase: str) -> ProgressFn | None:
    """A stage's (done, total, msg) mapped into the overall percent band."""
    if on_progress is None:
        return None
    lo, hi = _BANDS[phase]

    def cb(done: int, total: int, msg: str) -> None:
        fraction = done / total if total else 1.0
        on_progress(int(round(lo + (hi - lo) * fraction)), 100, f"{phase} · {msg}")

    return cb


#: Full frames stay cheap to upload while preserving their exact source ratio.
_FRAME_LONG_EDGE = 448


def _with_images(
    stem: str,
    video_path: Path,
    records: list[dict],
    matrix,
    units,
    reps_per_unit: int,
) -> tuple[list[_UnitFrames], list]:
    """Attach representative photos to each unit; drop the ones with none.

    Photos are scored against the UNIT's own centroid, so each independently
    correctable appearance gets its own best evidence. Several photos of one
    unit is exactly what "I can't tell who this is" expands to.

    Each photo is the complete source-video frame, downscaled proportionally,
    and carries the person's box normalized against that complete frame.

    Returns the exported units and matching `Unit` objects in the same order,
    so vector rows stay aligned with the shipped appearances.
    """
    import cv2
    import numpy as np

    # Pick first, decode second: one ordered pass over the frames we settled
    # on beats seeking per unit.
    picks: dict[str, list[dict]] = {}
    wanted: set[int] = set()
    for unit in units:
        centroid = matrix[list(unit.rows)].mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-12
        scored = [
            (float(matrix[row] @ centroid), records[row])
            for row in unit.rows
            if records[row].get("box") and records[row].get("frame") is not None
        ]
        if not scored:
            continue
        scored.sort(key=lambda c: -c[0])
        chosen = [record for _sim, record in scored[:reps_per_unit]]
        picks[unit.key] = chosen
        wanted.update(int(record["frame"]) for record in chosen)

    images = _decode_frames(video_path, wanted)

    out_dir = _image_dir(stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: list[_UnitFrames] = []
    kept: list = []
    for unit in units:
        chosen = picks.get(unit.key)
        if not chosen:
            continue
        images_for_unit: list[UnitImage] = []
        for record in chosen:
            frame = images.get(int(record["frame"]))
            if frame is None:
                continue
            rendered = _full_frame(frame, record["box"])
            if rendered is None:
                continue
            image, box = rendered
            path = out_dir / f"{unit.key.replace(':', '_')}_{record['frame']}.jpg"
            if cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 82]):
                images_for_unit.append(UnitImage(path=path, box=box))
        if not images_for_unit:
            continue
        exported.append(
            _UnitFrames(
                key=unit.key,
                event_ids=tuple(unit.event_ids),
                images=tuple(images_for_unit),
            )
        )
        kept.append(unit)
    return exported, kept


def _image_dir(stem: str) -> Path:
    """Where identify's complete human-review frames live."""
    from yp_video.config import EXTRACTION_DIR

    return EXTRACTION_DIR / "identify-frames" / stem


def _decode_frames(video_path: Path, wanted: set[int]) -> dict:
    """The requested frames that decode, by index."""
    from yp_video.core.frames import read_frames

    return {index: image for index, image in read_frames(video_path, wanted) if image is not None}


def _full_frame(frame, box):
    """Downscale a complete frame and normalize a valid, clamped person box."""
    import cv2

    height, width = frame.shape[:2]
    if width <= 0 or height <= 0:
        return None
    try:
        values = tuple(float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        return None
    x0, y0, x1, y1 = values
    x0, x1 = max(0.0, x0), min(float(width), x1)
    y0, y1 = max(0.0, y0), min(float(height), y1)
    if x1 <= x0 or y1 <= y0:
        return None
    normalized = (
        x0 / width,
        y0 / height,
        x1 / width,
        y1 / height,
    )
    image = frame
    longest = max(height, width)
    if longest > _FRAME_LONG_EDGE:
        scale = _FRAME_LONG_EDGE / longest
        image = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return image, normalized


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    #: Raw little-endian float16 rows, (n_units, vector_dim), no header.
    parser.add_argument("--vectors-out", type=Path, required=True)
    parser.add_argument("--fusion-checkpoint", type=Path, required=True)
    parser.add_argument("--reps-per-unit", type=int, default=3)
    #: JSON [{match_id, frame_size, segments: [{start, points}]}]: courts settled in the same folder.
    parser.add_argument("--court-seeds", type=Path)
    #: Where each camera position's evidence (court/evidence.py) is written.
    parser.add_argument("--court-evidence", type=Path)
    args = parser.parse_args()

    def report(done: int, total: int, msg: str) -> None:
        print(f"PROGRESS {done} {total} {msg}", flush=True)

    result = identify_players(
        args.video,
        fusion_checkpoint=args.fusion_checkpoint,
        reps_per_unit=args.reps_per_unit,
        court_calibrations=json.loads(args.court_seeds.read_text(encoding="utf-8")) if args.court_seeds else [],
        court_evidence=args.court_evidence,
        on_progress=report,
    )
    payload = {
        "version": 8,
        "video": args.video.stem,
        "embedder": result.embedder,
        "vector_dim": int(result.vectors.shape[1]),
        "units": [
            {
                "key": u.key,
                "events": list(u.event_ids),
                "images": [
                    {"path": str(image.path), "box": list(image.box)}
                    for image in u.images
                ],
            }
            for u in result.units
        ],
        "feet": {
            eid: foot if isinstance(foot, str) else [round(v, 4) for v in foot]
            for eid, foot in result.feet.items()
        },
        "actors": result.actors,
        "ball": result.ball,
        "court_guides": [[list(a), list(b)] for a, b in result.court_guides],
        "court_points": {name: list(point) for name, point in result.court_points.items()},
        "court_auto": result.court_auto,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    args.vectors_out.parent.mkdir(parents=True, exist_ok=True)
    args.vectors_out.write_bytes(result.vectors.astype("<f2").tobytes())


if __name__ == "__main__":
    _main()
