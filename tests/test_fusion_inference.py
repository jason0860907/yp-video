"""The Inference page's stage logic: which package can serve every stage,
which stages a run performs, and the one-line summary per video."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from yp_video.action.spot_pass import RallyOptions, SpotOptions, SpotPassResult
from yp_video.contracts.action import ACTION_CONTRACT_VERSION, SPOT_PACKAGE_TYPE
from yp_video.extraction.identify import TRACKING_STRIDE
from yp_video.tracklets import store as tracks_store
from yp_video.web import fusion_inference as fi


def _make_package(root: Path, name: str, tasks: list[str]) -> Path:
    package = root / name
    package.mkdir()
    (package / "checkpoint_best.pt").write_bytes(b"")
    (package / "manifest.json").write_text(
        json.dumps({"type": SPOT_PACKAGE_TYPE, "contract_version": ACTION_CONTRACT_VERSION,
                    "tasks": tasks, "best": {"epoch": 1}}),
        encoding="utf-8",
    )
    return package / "checkpoint_best.pt"


class CheckpointTests(unittest.TestCase):
    def test_only_packages_with_every_required_head_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_package(root, "fusion", ["action", "location", "actor", "rally", "winner"])
            _make_package(root, "rally_only", ["rally", "winner"])
            _make_package(root, "action_only", ["action", "location"])
            _make_package(root, "no_actor", ["action", "rally", "winner"])
            rows = fi.list_checkpoints(root)
            self.assertEqual([row["experiment"] for row in rows], ["fusion"])
            self.assertTrue(fi.default_checkpoint(root).endswith("fusion/checkpoint_best.pt"))

    def test_package_tasks_come_from_the_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = _make_package(Path(tmp), "fusion", ["rally", "action", "actor"])
            self.assertEqual(fi.package_tasks(checkpoint), ["rally", "action", "actor"])
            with self.assertRaises(ValueError):
                fi.package_tasks(Path(tmp) / "nowhere" / "x.pt")

    def test_resolve_rejects_a_package_missing_a_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = _make_package(Path(tmp), "rally_only", ["rally", "winner"])
            with (
                patch.object(fi.prelabel, "resolve_checkpoint", return_value=checkpoint),
                self.assertRaises(ValueError) as ctx,
            ):
                fi.resolve_checkpoint("rally_only/checkpoint_best.pt")
            self.assertIn("action", str(ctx.exception))
            self.assertIn("actor", str(ctx.exception))

    def test_resolve_rejects_a_package_without_an_actor_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = _make_package(Path(tmp), "fusion", ["rally", "action"])
            with (
                patch.object(fi.prelabel, "resolve_checkpoint", return_value=checkpoint),
                self.assertRaises(ValueError) as ctx,
            ):
                fi.resolve_checkpoint("fusion/checkpoint_best.pt")
            self.assertIn("actor", str(ctx.exception))

    def test_resolve_without_any_fusion_package_is_not_found(self):
        with (
            patch.object(fi, "default_checkpoint", return_value=""),
            self.assertRaises(FileNotFoundError),
        ):
            fi.resolve_checkpoint("")


class StagePlanTests(unittest.TestCase):
    def _paths(self, *, rally_exists, action_exists):
        present = Path(tempfile.mkdtemp()) / "present"
        present.touch()
        absent = present.parent / "absent"
        return (
            patch.object(fi, "rally_spot_pre_annotation_path", return_value=present if rally_exists else absent),
            patch.object(fi, "pre_annotation_path", return_value=present if action_exists else absent),
        )

    def test_fresh_video_runs_both_spot_heads(self):
        a, b = self._paths(rally_exists=False, action_exists=False)
        with a, b:
            plan = fi.plan_spot_stages("match", overwrite=False)
        self.assertEqual(plan, {"rally": None, "action": None})

    def test_existing_spot_outputs_are_kept_unless_overwriting(self):
        a, b = self._paths(rally_exists=True, action_exists=True)
        with a, b:
            kept = fi.plan_spot_stages("match", overwrite=False)
            redo = fi.plan_spot_stages("match", overwrite=True)
        self.assertEqual(kept, {"rally": "kept existing rallies", "action": "kept existing actions"})
        self.assertEqual(redo, {"rally": None, "action": None})

    def test_action_beside_kept_rallies_needs_saved_rallies(self):
        a, b = self._paths(rally_exists=True, action_exists=False)
        with a, b, patch.object(fi, "load_rallies", return_value=[]):
            empty = fi.plan_spot_stages("match", overwrite=False)
        with a, b, patch.object(fi, "load_rallies", return_value=[{"start": 0, "end": 3}]):
            saved = fi.plan_spot_stages("match", overwrite=False)
        self.assertEqual(empty, {"rally": "kept existing rallies", "action": "no rallies"})
        self.assertEqual(saved, {"rally": "kept existing rallies", "action": None})

    def test_dotted_stem_finds_its_action_pre_annotation(self):
        # "vs. #Team" must not be read as a file suffix.
        stem = "G103 #A vs. #B_set2"
        with patch.object(fi, "pre_annotation_path", wraps=fi.pre_annotation_path) as path:
            fi.plan_spot_stages(stem, overwrite=False)
        self.assertEqual(path.call_args.args[0], f"{stem}.mp4")
        self.assertEqual(fi.pre_annotation_path(f"{stem}.mp4").name, f"{stem}_actions.jsonl")


class PerceptionPlanTests(unittest.TestCase):
    """Tracking only survives when it provably matches today's rallies;
    detection follows the action output; association runs whenever both
    inputs exist."""

    def test_tracking_needs_rallies_and_keeps_only_matching_tracks(self):
        skip = lambda **kw: fi.tracking_skip("m", **kw)  # noqa: E731
        self.assertEqual(skip(overwrite=False, rallies=False), "no rallies")
        with patch.object(fi, "tracks_current", return_value=True):
            with patch.object(fi, "tracks_refined", return_value=True):
                self.assertEqual(skip(overwrite=False, rallies=True), "kept existing tracks")
                self.assertIsNone(skip(overwrite=True, rallies=True))
            with patch.object(fi, "tracks_refined", return_value=False):
                self.assertIsNone(skip(overwrite=False, rallies=True))
        with patch.object(fi, "tracks_current", return_value=False):
            self.assertIsNone(skip(overwrite=False, rallies=True))

    def test_current_tracks_match_the_rallies_and_carry_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracks = Path(tmp) / "m.jsonl"
            masks = Path(tmp) / "m_masks.npz"
            masks.touch()

            def check(header: dict, *, fingerprint: str, masks_path=masks) -> bool:
                tracks.write_text(json.dumps({"video": "m", **header}) + "\n", encoding="utf-8")
                with (
                    patch.object(tracks_store, "tracks_path", return_value=tracks),
                    patch.object(tracks_store, "tracks_masks_path", return_value=masks_path),
                    patch.object(tracks_store, "rally_fingerprint", return_value=fingerprint),
                ):
                    return tracks_store.tracks_current("m")

            self.assertFalse(check({"rallies": {"count": 3}}, fingerprint="abc"))
            self.assertTrue(check({"rallies": {"fingerprint": "abc"}}, fingerprint="abc"))
            self.assertFalse(check({"rallies": {"fingerprint": "abc"}}, fingerprint="moved"))
            self.assertFalse(
                check({"rallies": {"fingerprint": "abc"}}, fingerprint="abc", masks_path=Path(tmp) / "none.npz")
            )

    def test_detection_refreshes_after_a_new_action_output(self):
        self.assertEqual(fi.detection_skip("m", overwrite=False, events=False, action_ran=True), "no action events")
        with patch.object(fi, "detections_current", return_value=True):
            self.assertEqual(
                fi.detection_skip("m", overwrite=False, events=True, action_ran=False),
                "kept existing detections",
            )
            self.assertIsNone(fi.detection_skip("m", overwrite=False, events=True, action_ran=True))
            self.assertIsNone(fi.detection_skip("m", overwrite=True, events=True, action_ran=False))
        with patch.object(fi, "detections_current", return_value=False):
            self.assertIsNone(fi.detection_skip("m", overwrite=False, events=True, action_ran=False))

    def test_association_names_the_missing_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            present = Path(tmp) / "present"
            present.touch()
            absent = Path(tmp) / "absent"
            self.assertEqual(fi.association_skip("m", events=False), "no action events")
            with (
                patch.object(fi, "tracks_path", return_value=absent),
                patch.object(fi, "records_path", return_value=present),
            ):
                self.assertEqual(fi.association_skip("m", events=True), "no tracks")
            with (
                patch.object(fi, "tracks_path", return_value=present),
                patch.object(fi, "records_path", return_value=absent),
            ):
                self.assertEqual(fi.association_skip("m", events=True), "no detections")
            with (
                patch.object(fi, "tracks_path", return_value=present),
                patch.object(fi, "records_path", return_value=present),
            ):
                self.assertIsNone(fi.association_skip("m", events=True))


class AssociationStageTests(unittest.TestCase):
    def test_person_action_head_scores_the_event_tracklets(self):
        video = Path("/videos/cuts-sideline/match.mp4")
        checkpoint = Path("/ckpt/fusion/checkpoint_best.pt")
        events = [{"id": "e1", "frame": 20, "label": "spike"}]
        tracks = {"1:3": {20: [0, 0, 10, 10]}}
        policy = object()
        with (
            patch.object(fi, "frame_size", return_value=(1920, 1080)),
            patch.object(fi, "track_paths", return_value=tracks),
            patch.object(fi.person_action, "build_policy", return_value=policy) as build,
            patch.object(fi.reassociate, "reassociate_video", return_value={"changed": 1}) as apply,
        ):
            counts = fi.run_association_stage(
                video=video, checkpoint=checkpoint, events=events, on_progress=lambda *a: None
            )
        self.assertEqual(counts, {"changed": 1})
        args, kwargs = build.call_args
        self.assertEqual(args, (video, checkpoint, events))
        self.assertEqual((kwargs["width"], kwargs["height"], kwargs["tracks"]), (1920, 1080, tracks))
        self.assertIs(apply.call_args.args[1], policy)

    def test_missing_frame_size_fails_before_scoring(self):
        with (
            patch.object(fi, "frame_size", return_value=None),
            patch.object(fi.person_action, "build_policy") as build,
            self.assertRaises(ValueError),
        ):
            fi.run_association_stage(
                video=Path("m.mp4"), checkpoint=Path("c.pt"), events=[], on_progress=lambda *a: None
            )
        build.assert_not_called()


class RunVideoTests(unittest.TestCase):
    def test_kept_spot_outputs_skip_the_pass_and_perception_runs_identify_tracking(self):
        video = Path("/videos/cuts-sideline/match.mp4")
        checkpoint = Path("/ckpt/fusion/checkpoint_best.pt")
        events = [{"id": "e1", "frame": 20, "label": "spike"}]
        with (
            patch.object(fi, "materialized_cut", return_value=nullcontext()),
            patch.object(fi, "plan_spot_stages", return_value={
                "rally": "kept existing rallies", "action": "kept existing actions"}),
            patch.object(fi, "run_spot_pass") as spot,
            patch.object(fi, "load_rallies", return_value=[{"rally_id": 1, "start": 0, "end": 3}]),
            patch.object(fi, "load_events", return_value=events),
            patch.object(fi, "tracks_current", return_value=False),
            patch.object(fi, "track_video", return_value={"tracklets": 4}) as track,
            patch.object(fi, "detect_video", return_value={"detections": 9}) as detect,
            patch.object(fi, "association_skip", return_value=None),
            patch.object(fi, "run_association_stage", return_value={"changed": 1}),
        ):
            result = fi.run_video(
                video=video, checkpoint=checkpoint, rally=RallyOptions(0.5, 2, 4),
                spot=SpotOptions(1, 0), overwrite=False, on_progress=lambda *a: None,
            )
        spot.assert_not_called()
        self.assertEqual(track.call_args.kwargs["stride"], TRACKING_STRIDE)
        self.assertEqual(track.call_args.kwargs["event_frames"], {20})
        # Fresh tracks re-detect: detection reads their event-frame sidecar.
        detect.assert_called_once()
        self.assertEqual((result.tracklets, result.detections), (4, 9))
        self.assertEqual(result.association, {"changed": 1})


class SpotStageTests(unittest.TestCase):
    """The pass runs only the heads asked for; an action-only pass decodes
    the saved rallies instead of the whole video."""

    def _run(self, tasks):
        result = SpotPassResult(
            fps=30.0, num_frames=300, duration_s=10.0, checkpoint=Path("c.pt"),
            rallies=[{"start": 0.0, "end": 3.0}] if "rally" in tasks else None,
            actions=[{"events": []}],
            action_candidates=[{"events": []}],
            action_dropped=None,
        )
        saved = [{"rally_id": 1, "start": 1.0, "end": 4.0, "label": "rally", "winner": None}]
        with (
            patch.object(fi, "run_spot_pass", return_value=result) as spot,
            patch.object(fi, "load_rallies", return_value=saved),
            patch.object(fi, "save_rally_pre_annotation", return_value=(Path("r.jsonl"), 1)),
            patch.object(fi, "save_spot_pre_annotation", return_value={"num_events": 0}),
        ):
            out = fi.run_spot_stages(
                video=Path("/videos/cuts-sideline/match.mp4"), source="match.mp4",
                checkpoint=Path("c.pt"), tasks=tasks, rally=RallyOptions(0.5, 2, 4),
                spot=SpotOptions(1, 0), on_progress=lambda *a: None,
            )
        return spot.call_args.kwargs, saved, out

    def test_action_only_pass_is_seeded_with_the_saved_rallies(self):
        kwargs, saved, out = self._run(("action",))
        self.assertEqual(kwargs["tasks"], ("action",))
        self.assertIs(kwargs["rallies"], saved)
        self.assertNotIn("rallies", out)
        self.assertEqual(out["events"], 0)

    def test_joint_pass_cuts_actions_to_its_own_rallies(self):
        kwargs, _saved, out = self._run(("rally", "action"))
        self.assertEqual(kwargs["tasks"], ("rally", "action"))
        self.assertIsNone(kwargs["rallies"])
        # Pre-annotations stay raw model output: no grammar (D6).
        self.assertIs(kwargs["grammar"], False)
        self.assertEqual(out["rallies"], 1)

    def test_the_rally_pre_annotation_names_its_cut_by_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(fi, "RALLY_SPOT_PRE_ANNOTATIONS_DIR", Path(tmp)),
                patch.object(fi.prelabel, "checkpoint_ref", return_value="c.pt"),
            ):
                path, count = fi.save_rally_pre_annotation(
                    video=Path("/videos/cuts-sideline/match.mp4"), duration_s=10.0,
                    segments=[{"start": 0.0, "end": 3.0}], checkpoint=Path("c.pt"),
                    options=RallyOptions(0.5, 2, 4),
                )
            header = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual((header["video"], count), ("match.mp4", 1))


class SummaryTests(unittest.TestCase):
    def test_counts_and_skip_reasons_read_as_one_line(self):
        result = fi.VideoResult(
            rallies=12, events=340, tracklets=800, detections=2100,
            association={"changed": 3, "unchanged": 300, "labeled": 7},
        )
        self.assertEqual(
            fi.summarize(result),
            "12 rallies · 340 actions · 800 tracklets · 2100 people detected · "
            "association: 3 moved · 300 unchanged · 7 labeled kept",
        )
        skipped = fi.VideoResult(skipped={
            "rally": "kept existing rallies",
            "action": "kept existing actions",
            "tracking": "kept existing tracks",
            "detection": "no action events",
            "association": "no action events",
        })
        self.assertEqual(
            fi.summarize(skipped),
            "rally: kept existing rallies · action: kept existing actions · "
            "tracking: kept existing tracks · detection: no action events · "
            "association: no action events",
        )


if __name__ == "__main__":
    unittest.main()
