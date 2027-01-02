from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from yp_video.action import training_labels
from yp_video.config import CUT_KINDS
from yp_video.contracts.action import RECIPES
from yp_video.core.jsonl import write_jsonl
from yp_video.web import spot_training
from yp_video.web.label_sources import PreparedLabels, check_task_supervision, in_view
from yp_video.web.routers import fusion_model
from yp_video.web.train_requests import FusionTrainDefaults, FusionTrainRequest


class FusionModelStatusTests(unittest.TestCase):
    def test_status_serves_the_registry_and_per_recipe_init_options(self) -> None:
        with (
            patch.object(
                fusion_model.training,
                "annotation_stats",
                return_value={
                    "videos": 2,
                    "events": 20,
                    "per_video": [
                        {"video": "joint", "events": 10},
                        {"video": "action_only", "events": 10},
                    ],
                },
            ),
            patch.object(
                fusion_model, "checkpoint_package_options",
                side_effect=lambda _dir, tasks: [{"label": ",".join(tasks), "value": "x"}],
            ),
            patch.object(fusion_model.rally_spot, "select_training_items", return_value=([], [])),
            patch.object(fusion_model.rally_spot, "rally_stats", return_value={"videos": 0}),
        ):
            payload = fusion_model.status()

        recipes = {row["id"]: row for row in payload["recipes"]}
        self.assertEqual(set(recipes), set(RECIPES))
        self.assertEqual(recipes["rally_winner"]["tasks"], ["rally", "winner"])
        self.assertEqual(
            recipes["rally_winner"]["fields"],
            ["rally_sample_fps", "winner_sample_fps", "acc_grad_iter", "video_limit"],
        )
        self.assertEqual(recipes["rally"]["defaults"]["rally_sample_fps"], 5.0)
        self.assertEqual(recipes["rally_winner"]["defaults"]["winner_sample_fps"], 5.0)
        self.assertEqual(recipes["action"]["defaults"]["action_sample_fps"], 30.0)
        self.assertEqual(
            recipes["action_rally_winner"]["tasks"],
            ["action", "location", "side", "jump", "rally", "winner"],
        )
        self.assertEqual(
            recipes["action_rally_winner"]["defaults"]["action_sample_fps"],
            30.0,
        )
        self.assertEqual(
            recipes["action_rally_winner"]["defaults"]["rally_sample_fps"],
            5.0,
        )
        self.assertEqual(payload["init_checkpoints"]["rally"], [{"label": "rally", "value": "x"}])
        self.assertEqual(payload["task_labels"]["winner"], "Winner")


class BuildCommandTests(unittest.TestCase):
    def _prepared(self, dataset: str, extra=()) -> PreparedLabels:
        task = "rally" if dataset == "yp_rally" else "action"
        return PreparedLabels(
            label_dirs={task: Path("/run/labels/x")},
            label_subdirs=("x",),
            frame_dir=Path("/frames"),
            dataset=dataset,
            extra_args=list(extra),
        )

    def test_rally_winner_command(self) -> None:
        req = FusionTrainRequest(recipe="rally_winner", validation="ratio", rally_sample_fps=5,
                                 winner_sample_fps=4, acc_grad_iter=4, batch_size=8)
        cmd = spot_training.build_command(
            req, RECIPES["rally_winner"], self._prepared("yp_rally"),
            save_dir=Path("/run"), init_checkpoint=None, audio_dir=None,
        )
        self.assertEqual(cmd[3:], [
            "yp_rally", "/frames", "-m", "rny008_tv_gsm", "-t", "gru",
            "--tasks", "rally,winner", "--clip_len", "64", "--batch_size", "8",
            "--acc_grad_iter", "4", "--num_epochs", "50", "--warm_up_epochs", "3",
            "--learning_rate", "3e-05", "--num_workers", "8", "--criterion", "map",
            "--start_val_epoch", "0", "-s", "/run",
            # Rally is visual-only; each label stream takes its own rate.
            "--task_audio_backend", "rally=none", "--task_audio_backend", "winner=none",
            "--task_sample_fps", "rally=5.0", "--task_sample_fps", "winner=4.0",
            "--task_label_dir", "rally=/run/labels/x", "--val_ratio", "0.1", "--split_seed", "42",
        ])

    def test_a_field_the_recipe_does_not_show_is_rejected(self) -> None:
        # A hidden mixed-recipe knob must not silently ride along.
        for stray in ({"audio_backend": "logmel"}, {"rally_learning_rate": 1e-3},
                      {"action_sample_fps": 30.0}):
            with self.assertRaisesRegex(ValueError, "not used by the rally_winner recipe"):
                FusionTrainRequest(recipe="rally_winner", validation="ratio", **stray)
        # Common fields apply to every recipe.
        FusionTrainRequest(recipe="rally", validation="ratio", clip_len=32, freeze_backbone=True)

    def test_every_recipe_default_is_a_field_it_accepts(self) -> None:
        for recipe in RECIPES.values():
            FusionTrainRequest(recipe=recipe.id, validation="ratio", **recipe.defaults)

    def test_recipe_defaults_are_served_as_typed_request_fields(self) -> None:
        defaults = TypeAdapter(FusionTrainDefaults)
        for recipe in RECIPES.values():
            defaults.validate_python(dict(recipe.defaults))
        with self.assertRaises(ValidationError):
            defaults.validate_python({"sample_fps": 5.0})

    def test_location_stride_reaches_the_trainer_only_when_set(self) -> None:
        recipe = RECIPES["action_actor"]
        prepared = PreparedLabels(
            label_dirs={"action": Path("/a")},
            label_subdirs=(), frame_dir=Path("/frames"), dataset="yp_action",
        )
        def command(**fields):
            req = FusionTrainRequest(recipe=recipe.id, validation="ratio", **fields)
            return spot_training.build_command(
                req, recipe, prepared, save_dir=Path("/run"), init_checkpoint=None, audio_dir=None,
            )
        cmd = command(location_stride=16)
        self.assertEqual(cmd[cmd.index("--location_stride") + 1], "16")
        self.assertNotIn("--location_stride", command())
        # A recipe without a location head rejects the field.
        with self.assertRaises(ValidationError):
            FusionTrainRequest(recipe="rally_winner", validation="ratio", location_stride=16)

    def test_tuning_fields_become_their_task_flags(self) -> None:
        recipe = RECIPES["action_rally_winner_actor"]
        req = FusionTrainRequest(
            recipe=recipe.id, validation="ratio", rally_clip_len=128, winner_clip_len=96,
            action_learning_rate=1e-4, rally_learning_rate=2e-5, winner_learning_rate=3e-6,
            audio_learning_rate=1e-3, action_stream_weight=2, rally_stream_weight=3,
            actor_stream_weight=4, action_fg_upsample=0.5, action_dilate_len=2,
            action_block_upsample=0.2, audio_backend="atst_logmel",
        )
        prepared = PreparedLabels(
            label_dirs={"action": Path("/a"), "rally": Path("/r")},
            label_subdirs=(), frame_dir=Path("/frames"), dataset="yp_action_rally",
        )
        cmd = spot_training.build_command(
            req, recipe, prepared, save_dir=Path("/run"), init_checkpoint=None, audio_dir=None,
        )
        start = cmd.index("--task_audio_backend")
        self.assertEqual(cmd[start:cmd.index("--task_label_dir")], [
            "--task_audio_backend", "action=atst_logmel",
            "--task_audio_backend", "rally=none", "--task_audio_backend", "winner=none",
            "--task_sample_fps", "action=30.0", "--task_sample_fps", "rally=5.0",
            "--task_sample_fps", "winner=5.0",
            "--task_clip_len", "rally=128", "--task_clip_len", "winner=96",
            "--task_learning_rate", "action=0.0001", "--task_learning_rate", "rally=2e-05",
            "--task_learning_rate", "winner=3e-06", "--audio_learning_rate", "0.001",
            # A weight of 1 is the trainer's even split and is left out.
            "--task_stream_weight", "action=2", "--task_stream_weight", "rally=3",
            "--task_stream_weight", "actor=4",
            "--task_fg_upsample", "action=0.5", "--task_dilate_len", "action=2",
            "--action_class_upsample", "block=0.2",
        ])

    def test_multi_fps_command_has_independent_streams(self) -> None:
        req = FusionTrainRequest(
            recipe="action_rally_winner",
            validation="ratio",
            action_learning_rate=3e-4,
            rally_learning_rate=3e-5,
            winner_learning_rate=3e-5,
            action_fg_upsample=0.5,
            action_dilate_len=1,
        )
        self.assertEqual(req.val_ratio, 0.1)
        self.assertEqual(req.start_val_epoch, 0)
        prepared = PreparedLabels(
            label_dirs={
                "action": Path("/run/labels/action-annotations"),
                "rally": Path("/run/labels/rally-annotations"),
            },
            label_subdirs=("action-annotations", "rally-annotations"),
            frame_dir=Path("/frames"),
            dataset="yp_action_rally",
        )
        cmd = spot_training.build_command(
            req,
            RECIPES["action_rally_winner"],
            prepared,
            save_dir=Path("/run"),
            init_checkpoint=None,
            audio_dir=None,
        )
        joined = " ".join(cmd)
        self.assertIn("--tasks action,location,side,jump,rally,winner", joined)
        self.assertIn("--task_sample_fps action=30.0", joined)
        self.assertIn("--task_sample_fps rally=5.0", joined)
        self.assertIn("--task_sample_fps winner=5.0", joined)
        self.assertIn("--task_learning_rate action=0.0003", joined)
        self.assertIn("--task_learning_rate rally=3e-05", joined)
        self.assertIn("--task_learning_rate winner=3e-05", joined)
        self.assertIn("--task_audio_backend action=logmel", joined)
        self.assertIn("--task_audio_backend rally=none", joined)
        self.assertIn("--task_fg_upsample action=0.5", joined)
        self.assertIn("--task_dilate_len action=1", joined)
        self.assertNotIn("--dilate_len", joined)
        self.assertIn(
            "--task_label_dir action=/run/labels/action-annotations", joined
        )
        self.assertIn(
            "--task_label_dir rally=/run/labels/rally-annotations", joined
        )
        self.assertNotIn("--sample_fps ", joined)
        self.assertNotIn("--audio_backend ", joined)

    def test_actor_recipe_command_carries_its_sidecar_and_fine_tune_knobs(self) -> None:
        recipe = RECIPES["action_rally_winner_actor"]
        req = FusionTrainRequest(
            recipe=recipe.id, validation="ratio",
            **{k: v for k, v in recipe.defaults.items() if k != "feature_arch"},
        )
        prepared = PreparedLabels(
            label_dirs={"action": Path("/run/labels/action-annotations"),
                        "rally": Path("/run/labels/rally-annotations")},
            label_subdirs=("action-annotations", "rally-annotations", "actor-events"),
            frame_dir=Path("/frames"),
            dataset="yp_action_rally",
            extra_args=["--actor_dir", "/run/labels/actor-events"],
        )
        cmd = spot_training.build_command(
            req, recipe, prepared, save_dir=Path("/run"), init_checkpoint=None, audio_dir=None,
        )
        joined = " ".join(cmd)
        self.assertIn("--tasks action,location,rally,winner,actor", joined)
        self.assertIn("--actor_dir /run/labels/actor-events", joined)
        self.assertIn("--action_class_upsample block=0.1", joined)
        # Two shares of each epoch go to the actor's event clips.
        self.assertIn("--task_stream_weight actor=2", joined)

    def test_fine_tune_knobs_stay_off_by_default(self) -> None:
        req = FusionTrainRequest(recipe="action_rally_winner", validation="ratio")
        prepared = PreparedLabels(
            label_dirs={"action": Path("/a"), "rally": Path("/r")},
            label_subdirs=(), frame_dir=Path("/frames"), dataset="yp_action_rally",
        )
        joined = " ".join(spot_training.build_command(
            req, RECIPES["action_rally_winner"], prepared,
            save_dir=Path("/run"), init_checkpoint=None, audio_dir=None,
        ))
        self.assertNotIn("--action_class_upsample", joined)
        self.assertNotIn("--task_stream_weight", joined)
        self.assertNotIn("--activation_checkpointing", joined)
        self.assertNotIn("--freeze_backbone", joined)

    def test_activation_checkpointing_reaches_the_trainer(self) -> None:
        req = FusionTrainRequest(recipe="action_rally_winner", validation="ratio",
                                 clip_len=128, activation_checkpointing=True)
        prepared = PreparedLabels(
            label_dirs={"action": Path("/a"), "rally": Path("/r")},
            label_subdirs=(), frame_dir=Path("/frames"), dataset="yp_action_rally",
        )
        cmd = spot_training.build_command(
            req, RECIPES["action_rally_winner"], prepared,
            save_dir=Path("/run"), init_checkpoint=None, audio_dir=None,
        )
        self.assertIn("--activation_checkpointing", cmd)
        self.assertIn("--clip_len 128", " ".join(cmd))

    def test_freeze_backbone_reaches_the_trainer(self) -> None:
        req = FusionTrainRequest(recipe="action_rally_winner", validation="ratio",
                                 freeze_backbone=True)
        prepared = PreparedLabels(
            label_dirs={"action": Path("/a"), "rally": Path("/r")},
            label_subdirs=(), frame_dir=Path("/frames"), dataset="yp_action_rally",
        )
        cmd = spot_training.build_command(
            req, RECIPES["action_rally_winner"], prepared,
            save_dir=Path("/run"), init_checkpoint=Path("/init.pt"), audio_dir=None,
        )
        self.assertIn("--freeze_backbone", cmd)

    def _precompute_audio(self, root: Path, stream) -> int:
        """Action labels of a cached and an R2-only cut; fetching creates the file."""
        self.labels, self.cut = root / "labels", root / "remote.mp4"
        self.labels.mkdir()
        (root / "atst_logmel").mkdir()
        for stem in ("cached", "remote"):
            (self.labels / f"{stem}_actions.jsonl").write_text("{}\n")
        (root / "atst_logmel" / "cached.npy").write_bytes(b"")

        @contextmanager
        def materialized(path):
            path.touch()
            try:
                yield path
            finally:
                path.unlink()

        with (
            patch.object(spot_training, "resolve_cut", lambda name: root / name),
            patch.object(spot_training, "materialized_cut", materialized),
            patch.object(spot_training, "stream_subprocess", stream),
        ):
            return asyncio.run(spot_training._precompute_audio(
                "job", "atst_logmel", sorted(self.labels.glob("*_actions.jsonl")), root / "atst_logmel"))

    def test_audio_of_an_r2_only_cut_is_precomputed_one_cut_at_a_time(self) -> None:
        calls = []

        async def stream(_job, cmd, **_kw):
            calls.append((cmd, self.cut.exists()))
            return 0, ""

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._precompute_audio(Path(tmp), stream), 1)
            self.assertFalse(self.cut.exists())
        (local, before), (remote, during) = calls
        self.assertEqual((before, during), (False, True))
        self.assertIn(str(self.labels / "cached_actions.jsonl"), local)
        self.assertIn(str(self.labels / "remote_actions.jsonl"), remote)
        self.assertNotIn(str(self.labels / "cached_actions.jsonl"), remote)
        # It loads a model on the GPU: both step aside for users.
        for cmd in (local, remote):
            self.assertEqual(cmd[:4], spot_training.gpu_run.wrapped([])[:4])

    def test_cancelling_the_audio_of_an_r2_only_cut_removes_the_cut(self) -> None:
        calls = []

        async def stream(_job, cmd, **_kw):
            calls.append(cmd)
            if len(calls) == 2:
                raise asyncio.CancelledError
            return 0, ""

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(asyncio.CancelledError):
                self._precompute_audio(Path(tmp), stream)
            self.assertFalse(self.cut.exists())

    def test_cancelling_while_a_cut_is_fetched_removes_it_too(self) -> None:
        fetching, release, here = threading.Event(), threading.Event(), []

        @contextmanager
        def materialized(path):
            fetching.set()
            release.wait(5)
            here.append(path)
            try:
                yield path
            finally:
                here.remove(path)

        async def main() -> None:
            async def body():
                async with spot_training._fetched(Path("x.mp4")):
                    self.fail("cancelled before it was there")

            task = asyncio.create_task(body())
            await asyncio.to_thread(fetching.wait, 5)
            task.cancel()
            await asyncio.sleep(0.05)
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(here, [])

        with patch.object(spot_training, "materialized_cut", materialized):
            asyncio.run(main())

    def test_a_failed_audio_precompute_ends_the_training(self) -> None:
        async def stream(_job, _cmd, **_kw):
            return 1, "boom"

        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "boom"):
            self._precompute_audio(Path(tmp), stream)

    def test_rally_and_winner_take_their_own_clip_length(self) -> None:
        recipe = RECIPES["action_rally_winner_actor"]
        req = FusionTrainRequest(
            recipe=recipe.id, validation="ratio",
            **{**{k: v for k, v in recipe.defaults.items() if k != "feature_arch"},
               "clip_len": 64, "rally_clip_len": 128, "winner_clip_len": 128},
        )
        prepared = PreparedLabels(
            label_dirs={"action": Path("/a"), "rally": Path("/r")},
            label_subdirs=(), frame_dir=Path("/frames"), dataset="yp_action_rally",
            extra_args=["--actor_dir", "/actors", "--person_dir", "/persons"],
        )
        joined = " ".join(spot_training.build_command(
            req, recipe, prepared, save_dir=Path("/run"), init_checkpoint=None, audio_dir=None,
        ))
        self.assertIn("--clip_len 64", joined)
        self.assertIn("--task_clip_len rally=128", joined)
        self.assertIn("--task_clip_len winner=128", joined)
        self.assertNotIn("--task_clip_len action", joined)

    def test_audio_encoder_learning_rate_reaches_the_trainer(self) -> None:
        recipe = RECIPES["action_rally_winner_actor"]
        prepared = PreparedLabels(
            label_dirs={"action": Path("/a"), "rally": Path("/r")},
            label_subdirs=(), frame_dir=Path("/frames"), dataset="yp_action_rally",
            extra_args=["--actor_dir", "/actors", "--person_dir", "/persons"],
        )
        defaults = {k: v for k, v in recipe.defaults.items() if k != "feature_arch"}
        for rate, expected in ((1e-4, "--audio_learning_rate 0.0001"), (None, None)):
            req = FusionTrainRequest(recipe=recipe.id, validation="ratio",
                                     **{**defaults, "audio_learning_rate": rate})
            joined = " ".join(spot_training.build_command(
                req, recipe, prepared, save_dir=Path("/run"), init_checkpoint=None, audio_dir=None,
            ))
            if expected:
                self.assertIn(expected, joined)
            else:
                self.assertNotIn("--audio_learning_rate", joined)

    def test_a_view_keeps_only_its_own_cuts_before_any_cache_is_built(self) -> None:
        side = (Path("a.jsonl"), CUT_KINDS["sideline"].local_dir / "a.mp4")
        broadcast = (Path("b.jsonl"), CUT_KINDS["broadcast"].local_dir / "b.mp4")
        self.assertEqual(in_view([side, broadcast], ["sideline"]), [side])
        self.assertEqual(in_view([side, broadcast], ["broadcast"]), [broadcast])
        self.assertEqual(in_view([side, broadcast], ["sideline", "broadcast"]), [side, broadcast])

    def test_run_name_token_per_recipe(self) -> None:
        self.assertEqual(spot_training.recipe_token(RECIPES["rally_winner"]), "ral_win")
        self.assertEqual(spot_training.recipe_token(RECIPES["action"]), "act")
        self.assertEqual(
            spot_training.recipe_token(RECIPES["action_rally_winner"]),
            "act_ral_win",
        )
        self.assertEqual(
            spot_training.recipe_token(RECIPES["action_rally_winner_actor"]),
            "act_ral_win_actor",
        )

    def test_bad_run_name_is_refused(self) -> None:
        with self.assertRaises(HTTPException) as caught:
            spot_training.resolve_run_name(
                FusionTrainRequest(run_name="../escape", validation="ratio"), RECIPES["action"]
            )
        self.assertEqual(caught.exception.status_code, 400)


class SupervisionGateTests(unittest.TestCase):
    def _prepared(self, summary: dict) -> PreparedLabels:
        return PreparedLabels(
            {"rally": Path("/x")},
            ("x",),
            Path("/f"),
            "yp_rally",
            summary=summary,
        )

    def test_winner_head_needs_winner_labels(self) -> None:
        with self.assertRaises(RuntimeError) as caught:
            check_task_supervision(RECIPES["rally_winner"], self._prepared({"rallies_with_winner": 0}))
        self.assertIn("winner", str(caught.exception))
        check_task_supervision(RECIPES["rally_winner"], self._prepared({"rallies_with_winner": 3}))
        check_task_supervision(RECIPES["rally"], self._prepared({"rallies_with_winner": 0}))

    def test_actor_head_needs_actor_rows(self) -> None:
        def summary(actor_events: int) -> dict:
            return {"rallies_with_winner": 3, "action": {"actor": {"events": actor_events}}}
        with self.assertRaises(RuntimeError) as caught:
            check_task_supervision(RECIPES["action_rally_winner_actor"], self._prepared(summary(0)))
        self.assertIn("actor", str(caught.exception))
        check_task_supervision(RECIPES["action_rally_winner_actor"], self._prepared(summary(5)))
        check_task_supervision(RECIPES["action_rally_winner"], self._prepared(summary(0)))

class FusionLabelScopeTests(unittest.TestCase):
    def test_snapshot_carries_rally_spans_for_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            root = Path(raw_dir)
            label = root / "match_actions.jsonl"
            video = root / "match.mp4"
            video.touch()
            write_jsonl(
                label,
                {"video": "match", "num_frames": 300, "fps": 30},
                [{"id": "event", "frame": 40, "label": "spike"}],
            )
            rallies = [{"rally_id": 1, "start": 1.0, "end": 2.5}, {"rally_id": 2, "start": 4.0, "end": 6.0}]
            with (
                patch.object(training_labels, "inspect_action_frame_cache", return_value={"frame_count": 300}),
                patch.object(training_labels, "cut_kind_of", return_value="sideline"),
                patch.object(training_labels, "load_rallies", return_value=rallies),
                patch.object(training_labels, "rally_match_span", return_value=(0, 240)),
            ):
                training_labels.prepare_action_training_labels(
                    items=[(label, video)],
                    frame_dir=root / "frames",
                    save_dir=root / "run",
                )
            written = next((root / "run" / "labels").rglob("match_actions.jsonl"))
            meta = json.loads(written.read_text().splitlines()[0])
            self.assertEqual(meta["rally_spans"], [[1.0, 2.5], [4.0, 6.0]])


if __name__ == "__main__":
    unittest.main()
