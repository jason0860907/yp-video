"""Where a calibration came from: the auto fit or a person; one that does not say is a person's."""

import pytest
from pydantic import ValidationError

from yp_video.court.annotations import Calibration


def test_calibration_source_roundtrip():
    auto = Calibration(frame_size=(1920, 1080), source="auto")
    assert Calibration.model_validate_json(auto.model_dump_json()).source == "auto"
    assert Calibration.model_validate({"frame_size": [1920, 1080], "net_height_m": 2.24, "points": {}, "guides": []}).source == "user"
    with pytest.raises(ValidationError):
        Calibration(frame_size=(1920, 1080), source="robot")
