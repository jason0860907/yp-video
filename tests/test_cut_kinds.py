from yp_video import config


def test_every_kind_registered():
    assert config.CUT_KIND_NAMES == ("broadcast", "sideline", *config.CAMERA_ANGLES)
    assert tuple(config.CUT_KINDS) == config.CUT_KIND_NAMES
    for kind in config.CUT_KIND_NAMES:
        info = config.CUT_KINDS[kind]
        assert info.r2_category == f"cuts-{kind}"
        assert info.local_dir == config.VIDEOS_DIR / f"cuts-{kind}"
        assert info.r2_category in config.R2_CATEGORIES
        assert info.local_dir in config.CUTS_DIRS
        assert config.cut_kind_of(info.local_dir / "x.mp4") == kind


def test_annotation_stats_counts_angle_kinds(tmp_path, monkeypatch):
    from yp_video.action import training

    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "m1_actions.jsonl").write_text(
        '{"_meta": true, "video": "m1", "num_frames": 10}\n'
        '{"frame": 1, "label": "serve"}\n'
    )
    monkeypatch.setattr(training, "ACTION_ANNOTATIONS_DIR", labels)
    monkeypatch.setattr(training, "read_val_set_file", lambda: [])
    video = config.CUT_KINDS["corner"].local_dir / "m1.mp4"
    stats = training.annotation_stats(lambda name: video)
    assert set(stats["by_view"]) == set(config.CUT_KINDS)
    assert stats["by_view"]["corner"]["videos"] == 1


def test_detector_contract_angles_are_the_camera_angles():
    from yp_video.contracts.detector import CameraAngle

    assert tuple(a.value for a in CameraAngle) == config.CAMERA_ANGLES


def test_camera_views_are_canonical_and_name_the_run():
    from yp_video.action.spot_runs import spot_run_name
    from yp_video.web.train_requests import FusionTrainRequest

    req = FusionTrainRequest(camera_views=["center", "sideline", "center", "baseline"], validation="none")
    assert req.camera_views == ["sideline", "baseline", "center"]
    assert FusionTrainRequest(validation="none").camera_views == list(config.CUT_KIND_NAMES)
    name = spot_run_name(views=req.camera_views, task="act", feature_arch="convnextt_tsm")
    assert name.split("_", 1)[1] == "sideline-baseline-center_act_convnextt"
    assert "_all_view_" in spot_run_name(views=config.CUT_KIND_NAMES, task="act", feature_arch="convnextt")
