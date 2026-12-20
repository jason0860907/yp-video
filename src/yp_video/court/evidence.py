"""What a camera position was calibrated on, kept so a person's marks can later be aligned on the
same evidence (court/autocal.py): its empty-court background, where the floor starts, the players'
boxes and scores, and their ground points.

    <dir>/<position>.jpg    the background, JPEG at the calibration height (1080)
    <dir>/<position>.json   {"top": px, "boxes": [[x1, y1, x2, y2]], "scores": [], "feet": [[x, y]]},
                            boxes and feet normalised to the frame
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

JPEG_QUALITY = 95


class PositionEvidence(NamedTuple):
    bg: np.ndarray          # BGR, at the calibration height
    top: float              # px: where the floor starts
    boxes: np.ndarray       # (n, 4) normalised xyxy
    scores: np.ndarray      # (n,)
    feet: np.ndarray        # (m, 2) normalised ground points


def save(directory: Path | str, items: list[PositionEvidence]) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for i, ev in enumerate(items):
        if not cv2.imwrite(str(directory / f"{i}.jpg"), ev.bg, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise OSError(f"could not write {directory / f'{i}.jpg'}")
        (directory / f"{i}.json").write_text(json.dumps({
            "top": round(float(ev.top), 2),
            "boxes": np.round(ev.boxes, 5).tolist(),
            "scores": np.round(ev.scores, 3).tolist(),
            "feet": np.round(ev.feet, 5).tolist(),
        }))


def load(directory: Path | str, position: int) -> PositionEvidence:
    directory = Path(directory)
    bg = cv2.imread(str(directory / f"{position}.jpg"), cv2.IMREAD_COLOR)
    if bg is None:
        raise FileNotFoundError(directory / f"{position}.jpg")
    d = json.loads((directory / f"{position}.json").read_text())
    return PositionEvidence(bg, float(d["top"]), np.array(d["boxes"], np.float64).reshape(-1, 4),
                            np.array(d["scores"], np.float64), np.array(d["feet"], np.float64).reshape(-1, 2))
