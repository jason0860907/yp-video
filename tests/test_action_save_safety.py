"""The rules that keep hand-made action labels safe and single-source on disk.

1. Prelabel writes machine output only: the human store neither gates a
   re-run nor is ever deleted by one (an overwrite run once deleted it).
2. The annotation file persists only the human's facts. Rally spans and the
   fields derived from them (rally_id / relative_frame / time) are joined
   from the live rally store on every read — a stored copy is exactly the
   stale data that once left the Association board navigating by old spans.
3. A machine pre-annotation additionally keeps each event's model ``score``;
   the human store never does.
"""

from __future__ import annotations

import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from yp_video.web import action_annotations
from yp_video.web.routers import action_annotate


@contextlib.contextmanager
def scratch_stores():
    """Route both annotation stores and the cut lookup into a temp dir."""
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        ann_dir = root / "annotations"
        pre_dir = root / "pre-annotations"
        video = root / "cuts" / "match.mp4"
        video.parent.mkdir(parents=True)
        video.touch()
        with (
            patch.object(action_annotate, "resolve_cut", return_value=video),
            patch.object(action_annotate, "ACTION_ANNOTATIONS_DIR", ann_dir),
            patch.object(action_annotations, "ACTION_ANNOTATIONS_DIR", ann_dir),
            patch.object(action_annotations, "ACTION_PRE_ANNOTATIONS_DIR", pre_dir),
            patch.object(action_annotate, "_load_rallies", return_value=[]),
            patch.object(action_annotate, "sync_to_r2", lambda *a, **k: None),
        ):
            yield ann_dir, pre_dir


class PersistedShapeTests(unittest.IsolatedAsyncioTestCase):
    async def test_save_persists_facts_only_never_rally_copies(self) -> None:
        with scratch_stores() as (ann_dir, _):
            req = action_annotate.SaveActionAnnotationsRequest(
                video="match.mp4",
                fps=30.0,
                num_frames=100,
                events=[
                    action_annotate.ActionEvent(
                        frame=10,
                        label="spike",
                        xy=(0.5, 0.5),
                        # UI state the frontend sends along — must not persist.
                        rally_id=3,
                        time=0.3333,
                        relative_frame=4,
                    )
                ],
            )
            await action_annotate.save_annotations(req)

            lines = (ann_dir / "match_actions.jsonl").read_text().splitlines()
            meta, event = json.loads(lines[0]), json.loads(lines[1])
            self.assertNotIn("rallies", meta)
            self.assertEqual(
                set(event), {"id", "frame", "label", "xy", "visible"}
            )
            self.assertEqual(event["frame"], 10)
            self.assertEqual(event["label"], "spike")


class PreAnnotationScoreTests(unittest.TestCase):
    def test_pre_annotation_keeps_every_event_with_its_score(self) -> None:
        with scratch_stores() as (_, pre_dir):
            data = action_annotations.save_spot_pre_annotation(
                video=Path("match.mp4"),
                meta={"fps": 30.0, "num_frames": 100},
                predictions=[{"video": "match", "events": [
                    {"frame": 10, "label": "spike", "score": 0.91234, "xy": [0.2, 0.3], "visible": True},
                    {"frame": 40, "label": "block", "score": 0.02, "xy": [0.5, 0.5], "visible": False},
                ]}],
                checkpoint=Path("ckpt.pt"),
            )
            lines = (pre_dir / "match_actions.jsonl").read_text().splitlines()
            meta = json.loads(lines[0])
            events = [json.loads(line) for line in lines[1:]]

            self.assertNotIn("min_score", meta["source"])
            self.assertEqual(data["num_events"], 2)
            self.assertEqual([e["score"] for e in events], [0.9123, 0.02])
            self.assertEqual(
                set(events[0]), {"id", "frame", "label", "xy", "visible", "score"}
            )

    def test_pre_annotation_keeps_a_grammar_fill_without_a_score(self) -> None:
        """A serve the volleyball grammar filled carries rule / rule_score and
        no score (spot_pass); it is saved as the five facts, beside scored
        events."""
        with scratch_stores() as (_, pre_dir):
            data = action_annotations.save_spot_pre_annotation(
                video=Path("match.mp4"),
                meta={"fps": 30.0, "num_frames": 100},
                predictions=[{"video": "match", "events": [
                    {"frame": 5, "label": "serve", "rule": "serve_fill", "rule_score": 0.09,
                     "xy": [0.4, 0.6], "visible": True},
                    {"frame": 30, "label": "receive", "score": 0.8, "xy": [0.5, 0.5], "visible": True},
                ]}],
                checkpoint=Path("ckpt.pt"),
            )
            lines = (pre_dir / "match_actions.jsonl").read_text().splitlines()
            events = [json.loads(line) for line in lines[1:]]

            self.assertEqual(data["num_events"], 2)
            self.assertEqual(set(events[0]), {"id", "frame", "label", "xy", "visible"})
            self.assertEqual(events[0]["label"], "serve")
            self.assertEqual(events[1]["score"], 0.8)

    def test_editor_load_serves_the_declared_shape(self) -> None:
        """The GET's response model keeps what the editor reads — the score,
        the file's provenance, the derived fields — for both a stored file and
        an empty store."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        app = FastAPI()
        app.include_router(action_annotate.router)
        meta = {"fps": 30.0, "duration": 3.4, "num_frames": 100, "start_time": 0.0}
        with (
            scratch_stores(),
            patch.object(action_annotate, "video_metadata", return_value=meta),
        ):
            action_annotations.save_spot_pre_annotation(
                video=Path("match.mp4"),
                meta={"fps": 30.0, "num_frames": 100},
                predictions=[{"video": "match", "events": [
                    {"frame": 10, "label": "spike", "score": 0.9, "xy": [0.2, 0.3], "visible": True},
                ]}],
                checkpoint=Path("ckpt.pt"),
            )
            client = TestClient(app)
            loaded = client.get("/annotations/match.mp4", params={"source": "pre-annotation"})
            empty = client.get("/annotations/match.mp4", params={"source": "annotation"})

        self.assertEqual(loaded.status_code, 200, loaded.text)
        data = loaded.json()
        self.assertEqual(data["loaded_source"], "pre-annotation")
        self.assertEqual(data["source"]["type"], "spot")
        (event,) = data["events"]
        self.assertEqual(event["score"], 0.9)
        self.assertEqual((event["rally_id"], event["relative_frame"]), (None, None))
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertIsNone(empty.json()["loaded_source"])
        self.assertNotIn("source", empty.json())


if __name__ == "__main__":
    unittest.main()
