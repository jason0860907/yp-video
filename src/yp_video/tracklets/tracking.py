"""Per-rally tracklets over dense RF-DETR Seg detections.

The extraction pipeline is tracking-free on purpose — one frame per event.
This module adds the dense complement: within each annotated rally span,
every frame is detected and linked into tracklets — by supervision's
ByteTrack (motion-only, inline), then repaired by GTA (appearance, run after
the pass; see tracklets/gta.py) — so events whose actor boxes land on the
same tracklet are the same player.

The seg model gives every tracked detection an instance mask for free; the
masks persist beside the tracklets (box-crop space, packed bits — see
store.save_track_masks), rows aligned with each tracklet's frames.

One tracker per rally: between rallies players reshuffle and broadcasts cut
away, so cross-rally tracks would be fiction. Only rally spans are scanned,
each grown by RALLY_PAD_S on both sides (the same slack action inference
uses) so the tracker is warm by the serve and the point's tail stays tracked;
everything else is replays and crowd. Neighbouring padded spans may share
frames — each rally keeps its own tracker over them.

Rally spans come straight from the rally annotation (core/rallies.py), NOT
from the action file's copy of them: tracking needs to know where the rallies
are, not what happened inside them, and reading the action file made this
stage wait for one it does not depend on.

The dense pass overlaps decode and inference: a producer thread decodes and
preprocesses frames (~9 ms/frame) while the GPU runs fixed-size fp16 batches.
Measured 2026-08 on the 4090: the seg model's forward is ~14.5 ms/frame, so
the pass is GPU-bound — a faster decoder would not speed it up; only a faster
or smaller detector would.

Storage lives in tracklets/store.py. Resolving a box back to the tracklet it
belongs to lives in tracklets/geometry.py; joining tracklets to extracted
events needs both files and therefore happens a layer up, in
extraction/links.py.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from yp_video.core.frames import open_video
from yp_video.core.jsonl import write_jsonl
from yp_video.core.progress import ProgressFn
from yp_video.core.rallies import RALLY_PAD_S, load_rallies, rally_fingerprint
from yp_video.person.detector import DETECTOR_NAME
from yp_video.person.seg import SEG_WEIGHTS
from yp_video.person.seg_batch import BatchSegDetector, SpanFrame, span_frames
from yp_video.tracklets import gta
from yp_video.tracklets.store import (
    court_frames_path,
    save_court_frames,
    save_span_detections,
    save_track_masks,
    tracks_path,
)

# Detection floor for the dense pass — even lower than extraction's 0.1:
# ByteTrack's second association stage recovers these low-score detections
# along confident tracks (above its own fixed 0.1), and heavily occluded
# players (the ones remote picking exists for) live down here.
TRACK_SCORE_THRESHOLD = 0.05

# Tracklets shorter than this many detections are detector flicker, not a player.
MIN_TRACK_FRAMES = 5

# The traced fp16 graph bakes the batch dimension in, so every call must be
# exactly this size — partial final batches are padded and sliced.
BATCH_SIZE = 16

# Stored mask resolution (box-crop space, tall like people). Sized for the
# Pick Actor silhouettes — 48×96 upscales to a clean outline on 1080p while
# packing to 576 bytes per detection; ~100k boxes/video stays trivial after
# the npz deflate.
MASK_W, MASK_H = 48, 96


def _pack_mask(mask: np.ndarray, box) -> np.ndarray:
    """One res-space instance mask → its box crop as packed MASK_H×MASK_W
    bits; degenerate boxes pack to all-zero."""
    import cv2

    h, w = mask.shape
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(round(box[2])), w), min(int(round(box[3])), h)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(MASK_H * MASK_W // 8, dtype=np.uint8)
    crop = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), (MASK_W, MASK_H), interpolation=cv2.INTER_NEAREST)
    return np.packbits(crop.astype(bool))

_detector = BatchSegDetector("RFDETRSegMedium", BATCH_SIZE)


#: Frames kept for the court fit (court/autocal.py), spread over the rallies.
COURT_FRAMES = 48


log = logging.getLogger(__name__)


def keep_court_frames(stem: str, frames: list[tuple[int, float, np.ndarray]]) -> None:
    """save_court_frames; a failure costs the court only (no frames, not an earlier tracking's),
    never the tracking."""
    try:
        save_court_frames(stem, frames)
    except Exception as exc:  # noqa: BLE001 — the court is auxiliary to tracking
        log.error("court frames of %s not kept: %s", stem, exc)
        court_frames_path(stem).unlink(missing_ok=True)


def court_frame_picks(spans: list[tuple[int, int, int]], stride: int, n: int = COURT_FRAMES) -> list[int]:
    """``n`` of the frames span_frames decodes for ``spans`` at ``stride``,
    evenly spread over them in decode order (all of them when there are fewer)."""
    decoded = [f for _, f0, f1 in spans for f in range(f0, f1 + 1, stride)]
    if len(decoded) <= n:
        return decoded
    return [decoded[i] for i in np.round(np.linspace(0, len(decoded) - 1, n)).astype(int)]


def track_video(
    video_path: Path,
    *,
    stride: int = 1,
    event_frames: set[int] | None = None,
    on_progress: ProgressFn | None = None,
) -> dict:
    """Detect + track every rally span of one video, padded by RALLY_PAD_S.

    ``stride`` detects every Nth frame (skipped frames are grabbed but not
    decoded); ByteTrack, run inline frame by frame, sees the effective frame
    rate. GTA then repairs each rally's tracklets by appearance
    (tracklets/gta.py). Returns the summary counts also written to the jsonl
    header. Synchronous and GPU-bound — callers run it in an executor.

    ``event_frames`` (native indices, supplied by the caller so this stage
    keeps not reading the action file) marks frames whose raw detections are
    also persisted as a sidecar: the sparse detect stage
    (extraction/pipeline.detect_video) reads them instead of re-decoding and
    re-detecting frames this dense pass already paid for.
    """
    import cv2
    import supervision as sv

    stem = video_path.stem
    rallies = load_rallies(stem)
    if not rallies:
        raise ValueError(
            f"No rally spans for {stem} — label rallies or run Inference; "
            "tracking scans rallies only"
        )

    cap, geometry = open_video(video_path)
    fps, frame_w, frame_h = geometry.fps, geometry.width, geometry.height

    last_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
    spans = [
        (
            r["rally_id"],
            max(0, int(round((r["start"] - RALLY_PAD_S) * fps))),
            min(last_frame, int(round((r["end"] + RALLY_PAD_S) * fps))),
        )
        for r in rallies
    ]
    total = sum((f1 - f0) // stride + 1 for _, f0, f1 in spans)
    # GTA runs after detection; give each pass half the bar.
    scale = 2

    if on_progress:
        # ensure() below loads + fp16-compiles the model on first use.
        on_progress(0, total * scale, "loading detector weights...")
    _detector.ensure()
    res = _detector.resolution
    box_scale = np.array([frame_w / res, frame_h / res, frame_w / res, frame_h / res])

    keep = frozenset(court_frame_picks(spans, stride))
    court_frames: list[tuple[int, float, np.ndarray]] = []
    records: list[dict] = []
    masks_store: dict[str, np.ndarray] = {}
    span_detections: dict[int, np.ndarray] = {}
    detected = 0
    current_rally: int | None = None
    bytetrack = None
    tracks: dict[int, dict] = {}

    def flush_rally() -> None:
        for tid in sorted(tracks):
            t = tracks[tid]
            masks = t.pop("masks")
            if len(t["frames"]) >= MIN_TRACK_FRAMES:
                records.append({"rally_id": current_rally, "track_id": tid, **t})
                masks_store[f"{current_rally}:{tid}"] = np.stack(masks)
        tracks.clear()

    try:
        with span_frames(cap, spans, stride=stride, resolution=res, name=f"track-decode-{stem}", keep=keep) as frames:
            pending: list[SpanFrame] = []
            exhausted = False
            while not exhausted or pending:
                while not exhausted and len(pending) < BATCH_SIZE:
                    item = next(frames, None)
                    if item is None:
                        exhausted = True
                        break
                    pending.append(item)
                if not pending:
                    break
                detections = _detector.predict_batch([p.tensor for p in pending], TRACK_SCORE_THRESHOLD)
                for item, det in zip(pending, detections):
                    rally_id, frame_idx = item.rally_id, item.frame
                    if item.image is not None:
                        court_frames.append((frame_idx, item.time, item.image))
                    if rally_id != current_rally:
                        # Rally boundary: batches may span it (detection is
                        # stateless) but the tracker must not.
                        flush_rally()
                        current_rally = rally_id
                        bytetrack = sv.ByteTrack(
                            frame_rate=max(1, round(fps / stride)),
                            # Two consecutive hits before a track exists — kills the
                            # one-frame ghosts a 0.1 detection floor produces in a crowd.
                            minimum_consecutive_frames=2,
                        )
                    det.xyxy = det.xyxy * box_scale
                    if event_frames and frame_idx in event_frames:
                        # Full frame-pixel candidate set, pre-tracker: the sparse
                        # detect stage wants flicker too.
                        span_detections[frame_idx] = np.concatenate(
                            (det.xyxy, det.confidence[:, None]), axis=1
                        ).astype(np.float32)
                    det = bytetrack.update_with_detections(det)  # masks ride along, aligned
                    for i, (xyxy, score, tid) in enumerate(zip(det.xyxy, det.confidence, det.tracker_id)):
                        t = tracks.setdefault(int(tid), {"frames": [], "boxes": [], "scores": [], "masks": []})
                        t["frames"].append(frame_idx)
                        # Whole pixels: every consumer (overlay, containment) is
                        # pixel-grained, and the file holds ~100k boxes.
                        t["boxes"].append([round(float(v)) for v in xyxy])
                        t["scores"].append(round(float(score), 2))
                        # Crop the res-space mask by the res-space box.
                        t["masks"].append(_pack_mask(det.mask[i], xyxy / box_scale))
                    detected += 1
                    if on_progress:
                        on_progress(detected, total * scale, f"frame {detected}/{total} · rally {rally_id}")
                pending = []
            flush_rally()
    finally:
        cap.release()

    # GTA runs OSNet in its own process; holding the detector meanwhile would
    # put both models on the GPU at once.
    _detector.release()
    records, masks_store = gta.refine(
        video_path, records, masks_store,
        on_progress=(lambda done, n, msg: on_progress(total + done * total // max(n, 1), total * scale, msg))
        if on_progress else None,
    )

    counts = {
        "rallies": len(spans),
        "frames": detected,
        "tracklets": len(records),
    }
    header = {
        "video": stem,
        "source": {
            "detector": f"{SEG_WEIGHTS} (fp16 batch)",
            "tracker": f"supervision.ByteTrack {sv.__version__}{gta.SOURCE_SUFFIX}",
        },
        "fps": fps,
        "frame_size": [frame_w, frame_h],
        "stride": stride,
        "mask_res": [MASK_H, MASK_W],
        # Which rallies these tracklets were cut from. A track key is
        # "{rally_id}:{track_id}" and rally_id is positional, so if the spans
        # move every key silently means something else — this is how a reader
        # finds out instead of mis-resolving a stored tracklet reference.
        "rallies": {"count": len(spans), "fingerprint": rally_fingerprint(stem)},
        "created_at": time.time(),
        "counts": counts,
    }
    if event_frames:
        save_span_detections(stem, DETECTOR_NAME, span_detections)
    # Masks land first: the jsonl's mtime is what downstream caches key on,
    # so a reader never sees new tracks with the old masks.
    save_track_masks(stem, (MASK_H, MASK_W), masks_store)
    keep_court_frames(stem, court_frames)
    write_jsonl(tracks_path(stem), header, records)
    return counts
