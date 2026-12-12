"""Projection parity with iOS TouchContextTests, and feedback write safety."""

import pytest
from pydantic import ValidationError

from yp_video.action import rules
from yp_video.core.jsonl import read_jsonl, write_jsonl
from yp_video.web.app_review import feedback
from yp_video.web.app_review.models import Bundle, ClipCorrection
from yp_video.web.app_review.projection import project
from yp_video.web.app_review.stats import half_up


def correction(key, **values):
    return {"key": key, "removed": False, "tag_ids": [], **values}


def bundle(events=(), rallies=((1, 9, 20),), **changes):
    corr = {
        "schema_version": "8.0",
        "match_id": "match",
        "updated_at": "now",
        "roster": [],
        "actions": [],
        "scores": [],
        "deleted_rally_indices": [],
        "rally_winner_overrides": {},
        **changes.pop("corrections", {}),
    }
    action_events = [
        {"id": f"f{round(t * 30)}", "label": label, "time": t, "frame": round(t * 30), "visible": True}
        for label, t in events
    ]
    result_rallies = [
        {"index": i, "set": 1, "start": lo, "end": hi} for i, lo, hi in rallies
    ]
    return Bundle.model_validate(
        {
            "result": {
                "job_id": "job",
                "user_id": "user",
                "match_id": "match",
                "video_r2_key": "videos/user/source.mp4",
                "total_duration": 100,
                "action_events": action_events,
                "rallies": result_rallies,
                # What the worker ships: the rules run on the result itself.
                "attacks": rules.attacks(result_rallies, action_events),
                "rally_outcomes": rules.rally_outcomes(result_rallies, action_events),
            },
            "corrections": corr,
            **changes,
        }
    )


@pytest.mark.parametrize(
    "mode,bounds,kinds",
    [
        # Every event the clip plays, the answer after the spike too.
        ("full_play", (9.7, 15), ["serve", "receive", "set", "spike", "receive"]),
        ("to_next", (12, 15), ["set", "spike", "receive"]),
        ("whole_rally", (9, 20), ["serve", "receive", "set", "spike", "receive"]),
    ],
)
def test_spike_build_up_three_windows(mode, bounds, kinds):
    b = bundle(
        [("serve", 10), ("receive", 11), ("set", 12), ("spike", 13), ("receive", 14)]
    )
    c = project(b, mode=mode)["actions"][3]
    assert (c["start"], c["end"]) == bounds
    assert [t["kind"] for t in c["touches"]] == kinds


def test_receive_opening_the_rally_plays_from_its_start():
    b = bundle([("receive", 11), ("set", 12), ("spike", 13), ("receive", 14)])
    spike = project(b)["actions"][2]
    assert (spike["start"], spike["end"]) == (9, 15)
    assert [t["kind"] for t in spike["touches"]] == ["receive", "set", "spike", "receive"]
    assert project(b, mode="to_next")["actions"][0]["start"] == 10


def test_exact_containment_and_outside_window():
    b = bundle([("receive", 36.92), ("set", 36.94), ("spike", 37)], [(1, 36.93, 40)])
    r = project(b)
    assert r["actions"][0]["rally_index"] is None
    # Outside the rally, so out of the attack; the lead-in still plays it.
    assert [t["kind"] for t in r["actions"][2]["touches"]] == ["receive", "set", "spike"]
    assert project(b, mode="whole_rally")["actions"][0]["start"] == pytest.approx(35.92)


def test_score_last_whistle_and_spike_not_defensive_receive():
    b = bundle(
        [
            ("receive", 11),
            ("set", 12),
            ("spike", 13),
            ("receive", 14),
            ("score", 15),
            ("score", 16),
        ]
    )
    for mode in ("full_play", "to_next", "whole_rally"):
        clips = project(b, mode=mode)["scores"]
        assert len(clips) == 1
        c = clips[0]
        assert c["key"] == "16.000"
        assert c["event_id"] == "f390"
        assert (c["start"], c["end"]) == (10.7, 17)


def test_empty_rally_and_standalone_score():
    r = project(bundle([("score", 25)]))
    assert [(c["start"], c["end"]) for c in r["scores"]] == [(9, 20), (24.7, 26)]
    assert r["scores"][0]["key"] == "unmapped-rally-1"


def test_non_spike_deciding_touch():
    c = project(bundle([("receive", 11), ("set", 12), ("score", 14)]))["scores"][0]
    assert [t["kind"] for t in c["touches"]] == ["set", "score"]
    assert (c["start"], c["end"]) == (11.7, 15)


def test_trim_soft_delete_and_outcomes():
    b = bundle(
        [("set", 12), ("spike", 13), ("score", 15)],
        corrections={
            "actions": [
                correction("12.000", removed=True),
                correction("13.000", trim_start=12.5, trim_end=14),
            ],
            "scores": [correction("15.000", loss_reason="blocked")],
            "deleted_rally_indices": [1],
        },
    )
    raw, changed = project(b, corrected=False), project(b)
    assert len(raw["actions"]) == 2
    assert len(changed["actions"]) == 1
    assert (changed["actions"][0]["start"], changed["actions"][0]["end"]) == (12.5, 14)
    assert changed["actions"][0]["rally_index"] is None
    assert changed["actions"][0]["loss_reason"] is None
    assert changed["scores"][0]["loss_reason"] == "blocked"


def test_player_run_scope_override_and_removed_units():
    b = bundle(
        [("set", 12), ("spike", 13), ("receive", 14)],
        corrections={
            "roster": [
                {"id": n, "jersey": n, "name": str(n), "position": "", "hue": 0} for n in (7, 8)
            ],
            "player_identification": {
                "result_id": "identify",
                "unit_roster": {"a": 7, "b": 7},
                "removed_units": ["b"],
                "event_overrides": {"f390": 8},
            },
        },
        identification={
            "version": 7,
            "job_id": "identify",
            "user_id": "user",
            "match_id": "match",
            "units": [
                {"key": "a", "events": ["f360", "f390"]},
                {"key": "b", "events": ["f420"]},
            ],
        },
    )

    def numbers():
        return [
            a["player"]["id"] if a["player"] else None
            for a in project(b)["actions"]
        ]

    assert numbers() == [7, 8, None]
    # A null override is the user's "nobody" mark and outranks the unit.
    b.corrections.player_identification.event_overrides["f360"] = None
    assert numbers() == [None, 8, None]
    b.identification.job_id = "new"
    assert numbers() == [None, 8, None]
    assert any("result_id" in w for w in project(b)["warnings"])



def test_rallies_carry_attacks_score_and_per_kind_numbers():
    b = bundle(
        [("serve", 10), ("receive", 11), ("set", 12), ("spike", 13), ("set", 14), ("spike", 15)],
        corrections={"rally_winner_overrides": {1: "left"}},
    )
    out = project(b)
    [rally] = out["rallies"]
    assert [(a["start"], a["end"]) for a in rally["attacks"]] == [(11, 13), (14, 15)]
    assert rally["court_score"] == {"set": 1, "points": {"left": 1, "right": 0}, "unknown": 0}
    assert [t["visible"] for t in rally["touches"]] == [True] * 6
    assert [(c["kind"], c["kind_index"]) for c in out["actions"]] == [
        ("serve", 1), ("receive", 1), ("set", 1), ("spike", 1), ("set", 2), ("spike", 2),
    ]
    # A removed spike is no longer an attack, and numbering closes the gap.
    b.corrections.actions.append(ClipCorrection(**correction("13.000", removed=True)))
    out = project(b)
    assert [(a["start"], a["end"]) for a in out["rallies"][0]["attacks"]] == [(14, 15)]
    assert [c["kind_index"] for c in out["actions"] if c["kind"] == "spike"] == [1]


def test_player_candidates_show_the_group_number_they_replace():
    b = bundle(
        [("set", 12), ("spike", 13), ("receive", 14)],
        corrections={
            "player_identification": {
                "result_id": "identify",
                "unit_roster": {"a": 7, "b": 9},
                "removed_units": ["b"],
                "event_overrides": {"f390": 8, "f420": None},
            },
        },
        identification={
            "version": 7,
            "job_id": "identify",
            "user_id": "user",
            "match_id": "match",
            "units": [
                {"key": "a", "events": ["f360", "f390"]},
                {"key": "b", "events": ["f420"]},
            ],
        },
    )
    players = {
        c["value"]["event_id"]: c["value"]
        for c in feedback.candidates(b)
        if c["scope"] == "player"
    }
    assert players == {
        "f360": {"event_id": "f360", "player": 7, "unit": "a", "unit_player": 7, "override": False},
        "f390": {"event_id": "f390", "player": 8, "unit": "a", "unit_player": 7, "override": True},
        # Cleared by the user: still an edit, on a removed group.
        "f420": {"event_id": "f420", "player": None, "unit": "b", "unit_player": None, "override": True},
    }


def test_filed_match_names_players_from_its_folder_roster():
    b = bundle(
        [("spike", 13)],
        corrections={
            "roster": [{"id": 7, "jersey": 7, "name": "stale", "position": "", "hue": 0}],
            "player_identification": {
                "unit_roster": {},
                "removed_units": [],
                "event_overrides": {"f390": 7},
            },
        },
        folder_roster=[{"id": 7, "jersey": 7, "name": "Folder", "position": "", "hue": 0}],
    )
    assert project(b)["actions"][0]["player"]["name"] == "Folder"
    assert [p["name"] for p in project(b)["roster"]] == ["Folder"]


def test_library_uuid_trim_and_synthetic_score():
    uid = "11111111-1111-4111-8111-111111111111"
    b = bundle(
        [],
        corrections={"scores": [correction(f"rally-{uid}", loss_reason="other")]},
        library_rallies=[
            {
                "id": uid,
                "match_id": "match",
                "index": 1,
                "set": 1,
                "start": 10,
                "end": 19,
            }
        ],
    )
    c = project(b)["scores"][0]
    assert c["key"] == f"rally-{uid}"
    assert (c["start"], c["end"]) == (10, 19)
    assert c["loss_reason"] == "other"
    assert project(b, corrected=False)["scores"][0]["start"] == 9


def test_court_counts_all_rallies():
    b = bundle([], [(1, 0, 10), (2, 20, 30), (3, 40, 50)])
    b.result.rallies[0].winner = "left"
    b.result.rallies[1].winner = "near"
    r = project(b)
    assert r["court_totals"] == [
        {
            "set": 1,
            "points": {"left": 1, "right": 0, "near": 1, "far": 0},
            "unknown": 1,
        }
    ]
    assert r["scores"][0]["court_score"]["unknown"] == 0
    assert r["scores"][0]["winner"] == "left"


def test_winner_override_rescores_the_set():
    b = bundle(
        [],
        [(1, 0, 10), (2, 20, 30)],
        corrections={"rally_winner_overrides": {"2": "left"}},
    )
    b.result.rallies[0].winner = "left"
    b.result.rallies[1].winner = "right"
    r = project(b)
    assert [c["winner"] for c in r["scores"]] == ["left", "left"]
    assert r["court_totals"][0]["points"] == {"left": 2, "right": 0}
    assert project(b, corrected=False)["court_totals"][0]["points"] == {
        "left": 1,
        "right": 1,
    }
    assert [(c["id"], c["rally_index"]) for c in feedback.candidates(b)] == [
        ("winner:2", 2)
    ]


@pytest.mark.parametrize(
    "events,reason",
    [
        ([("serve", 10)], "serve_error"),
        ([("serve", 10), ("receive", 11)], "receive_error"),
        ([("serve", 10), ("receive", 11), ("set", 12)], None),
    ],
)
def test_inferred_loss_reason_follows_rally_shape(events, reason):
    c = project(bundle(events))["scores"][0]
    assert c["loss_reason"] == reason
    assert c["loss_reason_inferred"] is (reason is not None)


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "5.0"},
        {"match_id": "wrong"},
        {"actions": [correction("1", trim_start=3, trim_end=2)]},
    ],
)
def test_bad_corrections(change):
    with pytest.raises(ValidationError):
        bundle(corrections=change)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "REVIEW_DIR", tmp_path / "reviews")
    monkeypatch.setattr(feedback, "RALLY_ANNOTATIONS_DIR", tmp_path / "rallies")
    monkeypatch.setattr(
        feedback,
        "annotation_path",
        lambda video: tmp_path / "actions" / f"{video}_actions.jsonl",
    )
    flags = []
    monkeypatch.setattr(
        feedback.label_done, "set_done", lambda *args: flags.append(args)
    )
    return flags


def action_file():
    path = feedback.annotation_path("game.mp4")
    write_jsonl(
        path,
        {"fps": 30, "num_frames": 3000},
        [
            {
                "id": "local-id",
                "frame": 300,
                "label": "spike",
                "xy": [0.5, 0.5],
                "visible": True,
            },
            {
                "id": "other",
                "frame": 360,
                "label": "set",
                "xy": [0.2, 0.5],
                "visible": True,
            },
        ],
    )
    return path


def review():
    return feedback.create(
        bundle(
            [("spike", 10)],
            corrections={
                "actions": [correction("10.000", removed=True)],
                "deleted_rally_indices": [1],
            },
        ),
        "reader",
    )


def apply(r, **overrides):
    options = {
        "video": "game.mp4",
        "same_source": True,
        "revision": feedback.target_revision("game.mp4", "remove_event"),
        **overrides,
    }
    return feedback.decide(
        r["id"],
        "actions:10.000",
        "remove_event",
        "No contact at frame 300",
        "reviewer",
        **options,
    )


def test_snapshot_dedup_provenance_no_implicit_labels(store):
    path = action_file()
    before = path.read_bytes()
    r = review()
    assert r == review()
    feedback.decide(
        r["id"], "actions:10.000", "accepted_feedback", "Curated hide", "reviewer"
    )
    assert path.read_bytes() == before
    assert feedback.load(r["id"])["decisions"]["actions:10.000"]["actor"] == "reviewer"
    assert feedback.list_reviews("match")[0]["reviewed"] == 1


def test_false_positive_import_preserves_others_clears_done(store):
    path = action_file()
    r = review()
    saved, changed = apply(r)
    assert changed == path
    assert [e["id"] for e in read_jsonl(path)[1]] == ["other"]
    assert store == [("game", "action", False)]
    decision = saved["decisions"]["actions:10.000"]
    assert decision["before_sha256"] != decision["after_sha256"]
    with pytest.raises(ValueError, match="already applied"):
        apply(r)


def test_missing_human_file_stale_source_and_wrong_duration(store):
    r = review()
    with pytest.raises(ValueError, match="Fully review"):
        apply(r)
    path = action_file()
    with pytest.raises(ValueError, match="Confirm identical"):
        apply(r, same_source=False)
    with pytest.raises(ValueError, match="labels changed"):
        apply(r, revision="old")
    meta, rows = read_jsonl(path)
    write_jsonl(path, {**meta, "num_frames": 1000}, rows)
    with pytest.raises(ValueError, match="duration"):
        apply(r)
    assert len(read_jsonl(path)[1]) == 2


def test_ambiguous_event_no_join(store):
    b = bundle(
        [("spike", 10), ("spike", 10)],
        corrections={"actions": [correction("10.000", removed=True)]},
    )
    assert not feedback.candidates(b)[0]["can_remove_event"]


def test_rally_delete_preserves_id_high_water(store):
    path = feedback.target_path("game.mp4", "remove_rally")
    write_jsonl(
        path,
        {"duration": 100, "max_rally_id": 99},
        [{"rally_id": 42, "start": 9, "end": 20, "label": "rally", "winner": "left"}],
    )
    r = review()
    feedback.decide(
        r["id"],
        "rally:1",
        "remove_rally",
        "No rally here",
        "reviewer",
        video="game.mp4",
        revision=feedback.target_revision("game.mp4", "remove_rally"),
        same_source=True,
    )
    meta, rows = read_jsonl(path)
    assert rows == [] and meta["max_rally_id"] == 99
    assert store == [("game", "rally", False)]


def test_crash_after_label_write_recovers(store, monkeypatch):
    path = action_file()
    r = review()
    original = feedback.save

    def crash(p, value):
        if value["decisions"]:
            raise OSError("disk failed")
        original(p, value)

    monkeypatch.setattr(feedback, "save", crash)
    with pytest.raises(OSError):
        apply(r)
    assert len(read_jsonl(path)[1]) == 1
    assert feedback.load(r["id"])["application"] is not None
    monkeypatch.setattr(feedback, "save", original)
    result, _ = feedback.recover(r["id"])
    assert result["application"] is None
    assert len(read_jsonl(path)[1]) == 1


def test_recovery_rejects_external_edits(store, monkeypatch):
    path = action_file()
    r = review()

    def crash(*args):
        raise OSError("stop")

    monkeypatch.setattr(feedback.label_done, "set_done", crash)
    with pytest.raises(OSError):
        apply(r)
    write_jsonl(path, {"fps": 30}, [])
    with pytest.raises(ValueError, match="conflicts"):
        feedback.recover(r["id"])


def test_bad_paths_partial_snapshots(store):
    for value in ("../game.mp4", "/tmp/game.mp4", "game", "../../secret.json"):
        with pytest.raises(ValueError):
            feedback.target_path(value, "remove_event")
    with pytest.raises(ValueError):
        feedback.load("../x")
    b = bundle()
    b.result.partial = True
    with pytest.raises(ValueError, match="Partial"):
        feedback.create(b, "reader")


def test_reviewed_library_bounds_update_preserves_winner_and_identity(store):
    b = bundle(
        library_rallies=[
            {
                "id": "11111111-1111-4111-8111-111111111111",
                "match_id": "match",
                "index": 1,
                "set": 1,
                "start": 10,
                "end": 21,
            }
        ]
    )
    b.corrections = None
    path = feedback.target_path("game.mp4", "update_rally")
    write_jsonl(
        path,
        {"duration": 100, "max_rally_id": 50},
        [{"rally_id": 42, "start": 9, "end": 20, "label": "rally", "winner": "left"}],
    )
    review = feedback.create(b, "reader")
    feedback.decide(
        review["id"],
        "rally_bounds:1",
        "update_rally",
        "Verified serve and dead ball",
        "reviewer",
        video="game.mp4",
        revision=feedback.target_revision("game.mp4", "update_rally"),
        same_source=True,
    )
    assert read_jsonl(path)[1] == [
        {"rally_id": 42, "start": 10, "end": 21, "label": "rally", "winner": "left"}
    ]


def test_library_bounds_cannot_overlap_neighbor(store):
    b = bundle(
        library_rallies=[
            {
                "id": "11111111-1111-4111-8111-111111111111",
                "match_id": "match",
                "index": 1,
                "set": 1,
                "start": 10,
                "end": 31,
            }
        ]
    )
    path = feedback.target_path("game.mp4", "update_rally")
    rows = [
        {"rally_id": 1, "start": 9, "end": 20, "label": "rally"},
        {"rally_id": 2, "start": 30, "end": 40, "label": "rally"},
    ]
    write_jsonl(path, {"duration": 100}, rows)
    r = feedback.create(b, "reader")
    with pytest.raises(ValueError, match="overlap"):
        feedback.decide(
            r["id"],
            "rally_bounds:1",
            "update_rally",
            "Verified",
            "reviewer",
            video="game.mp4",
            revision=feedback.target_revision("game.mp4", "update_rally"),
            same_source=True,
        )
    assert read_jsonl(path)[1] == rows


MATCH = "0b7e1f2a-5d7c-4a8e-9f3b-2c1d0e9f8a7b"


def app_library(b, loss_rule_url=None, action_fix_url=None, **keys):
    """What the Worker's admin API returns for a user owning one match."""
    return {
        "matches": [
            {
                "id": MATCH,
                "owner_id": "user",
                "deleted_at": None,
                "folder_id": None,
                "loss_rule_url": loss_rule_url,
                "action_fix_url": action_fix_url,
                "source_video": {
                    "id": "s",
                    "r2_key": "src.mp4",
                    "public_url": "https://v/src.mp4",
                },
                "r2_keys": {
                    "source": "src.mp4",
                    "result": "results/user/match/job.json",
                    "corrections": "corrections/user/match.json",
                    "reid": None,
                    "rules": None,
                    "action_fix": None,
                    **keys,
                },
            }
        ],
        "rallies": [
            {
                **r.model_dump(),
                "id": f"{r.index:08d}-0000-4000-8000-000000000000",
                "match_id": MATCH,
            }
            for r in b.result.rallies
        ],
        "folders": [],
    }


def serve_library(monkeypatch, b, loss_rule_url=None, action_fix_url=None, **keys):
    from yp_video.web.app_review import sources

    monkeypatch.setattr(sources, "library", lambda user: app_library(b, loss_rule_url, action_fix_url, **keys))
    payloads = {
        "results/user/match/job.json": {**b.result.model_dump(), "match_id": MATCH},
        "corrections/user/match.json": {
            **b.corrections.model_dump(mode="json"),
            "match_id": MATCH,
        },
    }
    monkeypatch.setattr(sources.customer, "read_json", payloads.__getitem__)
    return payloads


def test_http_match_review_apply_and_reload(store, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from yp_video.web.routers import app_review

    app = FastAPI()
    app.include_router(app_review.router, prefix="/api/app-review")
    monkeypatch.setattr(app_review, "current_actor", lambda: "reviewer@example.com")
    mirrored = []
    monkeypatch.setattr(app_review, "sync_to_r2", lambda *args: mirrored.append(args))
    path = action_file()
    b = bundle(
        [("spike", 10)], corrections={"actions": [correction("10.000", removed=True)]}
    )
    serve_library(monkeypatch, b)
    base = f"/api/app-review/users/user/matches/{MATCH}"
    with TestClient(app) as client:
        raw = client.get(base, params={"corrected": False})
        assert raw.status_code == 200 and len(raw.json()["preview"]["actions"]) == 1
        assert raw.json()["review_id"] is None
        assert client.get("/api/app-review/users/user/matches/other").status_code == 404
        video = client.get(f"{base}/video", follow_redirects=False)
        assert video.headers["location"] == "https://v/src.mp4"
        probed = []
        monkeypatch.setattr(
            app_review,
            "probe_video_metadata",
            lambda src: probed.append(src)
            or {"fps": 29.97, "duration": 30.03, "num_frames": 900, "start_time": 0.0},
        )
        meta = client.get(f"{base}/video/meta").json()
        assert meta["fps"] == 29.97 and probed == ["https://v/src.mp4"]
        created = client.post(f"{base}/review")
        assert created.status_code == 200
        data = created.json()
        assert data["preview"]["actions"] == []
        assert data["candidates"][0]["clip"]["event_id"] == "f300"
        assert client.get(base).json()["review_id"] == data["id"]
        target = client.get(
            "/api/app-review/target", params={"video": "game.mp4"}
        ).json()
        body = {
            "candidate_id": "actions:10.000",
            "decision": "remove_event",
            "note": "Verified no contact",
            "video": "game.mp4",
            "revision": target["remove_event"],
            "same_source": True,
        }
        applied = client.post(
            f"/api/app-review/reviews/{data['id']}/decisions", json=body
        )
        assert applied.status_code == 200, applied.text
        assert mirrored == [(path, "action/annotations")]
        assert (
            client.post(
                f"/api/app-review/reviews/{data['id']}/decisions", json=body
            ).status_code
            == 409
        )
        saved = client.get(f"/api/app-review/reviews/{data['id']}").json()
        assert saved["decisions"]["actions:10.000"]["actor"] == "reviewer@example.com"
        assert client.get(base).json()["reviews"][0]["reviewed"] == 1


def test_library_source_joins_synced_rallies_and_named_identification(monkeypatch):
    from yp_video.web.app_review import sources

    b = bundle(
        [("spike", 10)],
        corrections={
            "player_identification": {
                "result_id": "identify",
                "unit_roster": {},
                "removed_units": [],
                "event_overrides": {},
            }
        },
    )
    payloads = serve_library(monkeypatch, b)
    payloads[f"reid/user/{MATCH}/identify.json"] = {
        "version": 7,
        "job_id": "identify",
        "user_id": "user",
        "match_id": MATCH,
        "units": [],
    }
    lib, row = sources.library_match("user", MATCH)
    loaded, notes = sources.match_bundle(lib, row)
    assert notes == []
    assert [r.id for r in loaded.library_rallies] == [
        "00000001-0000-4000-8000-000000000000"
    ]
    assert loaded.identification.job_id == "identify"
    # A run the App no longer reads: dropped with a note, as the App does.
    payloads[f"reid/user/{MATCH}/identify.json"]["version"] = 5
    old_run, notes = sources.match_bundle(lib, row)
    assert old_run.identification is None and "version 5" in notes[0]
    # A v6 run predates the vectors but keeps its appearances, as in the App.
    payloads[f"reid/user/{MATCH}/identify.json"]["version"] = 6
    assert sources.match_bundle(lib, row)[0].identification.version == 6
    payloads[f"reid/user/{MATCH}/identify.json"]["version"] = 7
    b.corrections.player_identification.result_id = "../x"
    payloads["corrections/user/match.json"] = {
        **b.corrections.model_dump(mode="json"),
        "match_id": MATCH,
    }
    with pytest.raises(ValueError, match="identifier"):
        sources.match_bundle(lib, row)
    payloads["corrections/user/match.json"] = {"schema_version": "6.0"}
    stale, notes = sources.match_bundle(lib, row)
    assert stale.corrections is None and "6.0" in notes[0]
    with pytest.raises(sources.NotFound):
        sources.library_match("user", "missing")
    lib, row = sources.library_match("user", MATCH)
    row["r2_keys"]["result"] = None
    with pytest.raises(ValueError, match="no analysis"):
        sources.match_bundle(lib, row)


def rule_blob(*points, version=1):
    return {"version": version, "job_id": "rule", "match_id": MATCH, "points": list(points)}


def test_library_source_reads_the_rule_result_the_app_is_handed(monkeypatch):
    from yp_video.web.app_review import sources

    b = bundle([("serve", 10)])
    key = f"rules/user/{MATCH}/rule.json"
    point = {"rally_index": 1, "winner": "near", "loss_reason": "receive_error",
             "deciding": {"event_id": "f300", "effect": "won"}}
    payloads = serve_library(monkeypatch, b, loss_rule_url="https://m/rule.json", rules=key)
    payloads[key] = rule_blob(point)
    lib, row = sources.library_match("user", MATCH)
    loaded, notes = sources.match_bundle(lib, row)
    assert notes == [] and loaded.rule.points[0].deciding.effect == "won"
    # A version the App does not read: dropped with a note, as the App does.
    payloads[key] = rule_blob(point, version=2)
    dropped, notes = sources.match_bundle(lib, row)
    assert dropped.rule is None and "version 2" in notes[0]
    # Not handed to the App (rules off): not applied.
    serve_library(monkeypatch, b, rules=key)
    lib, row = sources.library_match("user", MATCH)
    assert sources.match_bundle(lib, row)[0].rule is None


def action_fix_blob(b, events, version=1):
    """The court job's ActionFix over ``b``'s rallies: ``events`` revised,
    attacks and outcomes recomputed over them."""
    action_events = [
        {"id": f"f{round(t * 30)}", "label": label, "time": t, "frame": round(t * 30), "visible": True}
        for label, t in events
    ]
    rallies = [r.model_dump() for r in b.result.rallies]
    return {"version": version, "action_events": action_events,
            "attacks": rules.attacks(rallies, action_events),
            "rally_outcomes": rules.rally_outcomes(rallies, action_events),
            "events": [], "arcs": []}


def test_library_source_reads_the_actions_from_the_action_fix_the_app_is_handed(monkeypatch):
    from yp_video.web.app_review import sources

    b = bundle([("serve", 10), ("receive", 11), ("set", 12), ("spike", 13)])
    key = f"court/user/{MATCH}/court.action-fix.json"
    # The fix moved the set and the spike and added the whistle.
    fix = action_fix_blob(b, [("serve", 10), ("receive", 11), ("set", 12.5), ("spike", 13.5), ("score", 15)])
    payloads = serve_library(monkeypatch, b, action_fix_url="https://m/fix.json", action_fix=key)
    payloads[key] = fix
    lib, row = sources.library_match("user", MATCH)
    fixed, notes = sources.match_bundle(lib, row)
    assert notes == []
    assert [e.time for e in fixed.result.action_events] == [10, 11, 12.5, 13.5, 15]
    assert fixed.result.attacks[0].model_dump() == fix["attacks"][0]
    assert [o.model_dump() for o in fixed.result.rally_outcomes] == fix["rally_outcomes"]
    shown = {c["key"] for c in project(fixed)["actions"]}
    assert {"12.500", "13.500"} <= shown and not {"12.000", "13.000"} & shown
    # A version the App does not read: the analysis result, with a note.
    payloads[key] = {**fix, "version": 2}
    plain, notes = sources.match_bundle(lib, row)
    assert [e.time for e in plain.result.action_events] == [10, 11, 12, 13] and "version 2" in notes[0]
    # Not handed to the App (switch off): the analysis result.
    serve_library(monkeypatch, b, action_fix=key)
    lib, row = sources.library_match("user", MATCH)
    assert sources.match_bundle(lib, row)[0].result.action_events == b.result.action_events


def test_the_rule_decides_winners_reasons_and_the_deciding_touch():
    # A serve, its reception, a spike: the rule says the reception lost it.
    events = [("serve", 10), ("receive", 11), ("spike", 12)]
    deciding = {"event_id": "f330", "effect": "lost"}
    b = bundle(
        events,
        rallies=((1, 9, 14), (2, 20, 24)),
        rule=rule_blob(
            {"rally_index": 1, "winner": "far", "loss_reason": "receive_error", "deciding": deciding},
            {"rally_index": 2, "winner": None, "loss_reason": None, "deciding": None},
        ),
    )
    b.result.rallies[0].winner = "near"
    scores = {c["rally_index"]: c for c in project(b)["scores"]}
    # The rule's winner outranks the detector; its touch and reason stand.
    assert scores[1]["winner"] == "far"
    assert scores[1]["event_id"] == "f330" and scores[1]["deciding_effect"] == "lost"
    assert (scores[1]["loss_reason"], scores[1]["loss_reason_inferred"]) == ("receive_error", True)
    # Nothing judged: no reason (not the shape guess), no effect.
    assert scores[2]["loss_reason"] is None and scores[2]["deciding_effect"] is None

    # The user gives the point back: the rule judged the wrong side.
    b.corrections.rally_winner_overrides = {1: "near"}
    score = next(c for c in project(b)["scores"] if c["rally_index"] == 1)
    assert score["winner"] == "near"
    assert score["deciding_effect"] is None and score["loss_reason"] is None


def test_a_users_other_reason_sets_the_rules_touch_and_sheet_aside():
    # The rule: the reception lost the point. The user marks a spike error.
    b = bundle(
        [("serve", 10), ("receive", 11), ("spike", 12)],
        rallies=((1, 9, 14),),
        rule=rule_blob(
            {"rally_index": 1, "winner": "far", "loss_reason": "receive_error",
             "deciding": {"event_id": "f330", "effect": "lost"},
             "stats": [{"event_id": "f300", "stat": "serve.ace"}, {"event_id": "f330", "stat": "receive.lost"}]},
        ),
    )
    preview = project(b)
    assert preview["scores"][0]["deciding_effect"] == "lost"
    assert [c["stat"] for c in preview["actions"][:2]] == ["serve.ace", "receive.lost"]
    b.corrections.scores = [ClipCorrection.model_validate(correction("unmapped-rally-1", loss_reason="spike_error"))]
    preview = project(b)
    [score] = preview["scores"]
    assert score["loss_reason"] == "spike_error" and score["winner"] == "far"
    assert score["deciding_effect"] is None and score["losing_stat"] is None
    assert [c["stat"] for c in preview["actions"]] == [None, None, None]
    # The same reason as the rule's: the rule's touch and sheet stand.
    b.corrections.scores = [ClipCorrection.model_validate(correction("unmapped-rally-1", loss_reason="receive_error"))]
    assert project(b)["scores"][0]["deciding_effect"] == "lost"


def test_opponent_errors_leave_out_points_we_won_with_an_ace_kill_or_block():
    b = bundle(
        [("serve", 10), ("receive", 11), ("serve", 21), ("receive", 22), ("set", 23), ("spike", 24),
         ("receive", 31), ("set", 32), ("spike", 33)],
        rallies=((1, 9, 14), (2, 20, 26), (3, 30, 35)),
        corrections={"team_sides": {"start": "near", "switches": []}},
        rule=rule_blob(
            # Our ace their reception touched: our point, not their error.
            {"rally_index": 1, "winner": "near", "loss_reason": "receive_error",
             "deciding": {"event_id": "f330", "effect": "lost"},
             "stats": [{"event_id": "f300", "stat": "serve.ace"}, {"event_id": "f330", "stat": "receive.lost"}]},
            # Their attack out: their error.
            {"rally_index": 2, "winner": "near", "loss_reason": "spike_error",
             "deciding": {"event_id": "f720", "effect": "lost"},
             "stats": [{"event_id": "f630", "stat": "serve.in"}, {"event_id": "f660", "stat": "receive.attack"},
                       {"event_id": "f690", "stat": "set.good"}, {"event_id": "f720", "stat": "attack.error"}]},
            # Our block, undetected (no block.kill filed): still our point, not their error.
            {"rally_index": 3, "winner": "near", "loss_reason": "blocked",
             "deciding": {"event_id": "f990", "effect": "lost"},
             "stats": [{"event_id": "f930", "stat": "receive.attack"}, {"event_id": "f960", "stat": "set.good"},
                       {"event_id": "f990", "stat": "attack.blocked"}]},
        ),
    )
    assert project(b)["stats"]["opponent_errors"] == {"attack": 1}


def test_summary_stats_follow_team_sides_and_round_half_up():
    b = bundle(
        [("serve", 10), ("serve", 21), ("receive", 22), ("serve", 31)],
        rallies=((1, 9, 12), (2, 20, 24), (3, 30, 33)),
        corrections={
            "rally_winner_overrides": {1: "near", 2: "far", 3: "far"},
            "team_sides": {"start": "near", "switches": [3]},
            "roster": [{"id": 7, "jersey": 7, "name": "王", "position": "", "hue": 0}],
            "player_identification": {
                "result_id": None,
                "unit_roster": {},
                "removed_units": [],
                "event_overrides": {"f300": 7, "f630": 7},
            },
        },
    )
    stats = project(b)["stats"]
    # Rally 3 is after the change of ends: far is ours there.
    assert stats["team_score"] == {"us": 2, "them": 1}
    assert stats["has_teams"]
    assert [s for s in stats["progression"] if s["rally"] == 3] == [
        {"rally": 3, "side": "them", "points": 1},
        {"rally": 3, "side": "us", "points": 2},
    ]
    # Inferred reasons count: a lone serve is a serve error, serve + receive
    # a receive error — each charged to the side that lost.
    assert stats["losses"] == [
        {"side": "us", "total": 1, "reasons": [{"reason": "receive_error", "count": 1, "percent": 100}]},
        {"side": "them", "total": 2, "reasons": [{"reason": "serve_error", "count": 2, "percent": 100}]},
    ]
    [line] = stats["players"]
    assert line["player"]["id"] == 7
    assert line["touches"]["serve"] == 2
    assert stats["rally_count"] == 3 and stats["in_rally_seconds"] == 10
    assert [half_up(x) for x in (12.5, 33.5, 66.49)] == [13, 34, 66]


def test_unnumbered_player_is_named_by_id():
    # No jersey and no name: the App titles them 球員 3, so the touch still
    # names player 3 and the roster entry carries no jersey.
    b = bundle(
        [("spike", 13)],
        corrections={
            "player_identification": {
                "unit_roster": {},
                "removed_units": [],
                "event_overrides": {"f390": 3},
            },
        },
        folder_roster=[{"id": 3, "jersey": None, "name": "", "position": "", "hue": 0}],
    )
    player = project(b)["actions"][0]["player"]
    assert (player["id"], player["jersey"], player["name"]) == (3, None, "")


def test_roster_rejects_a_jersey_worn_twice():
    with pytest.raises(ValueError):
        bundle([], folder_roster=[
            {"id": 1, "jersey": 7, "name": "a", "position": "", "hue": 0},
            {"id": 2, "jersey": 7, "name": "b", "position": "", "hue": 0},
        ])


def test_jersey_zero_keeps_id_zero():
    # 7.0 numbers ran from 0, and the rewrite makes the number the id.
    b = bundle([], folder_roster=[{"id": 0, "jersey": 0, "name": "", "position": "", "hue": 0}])
    assert b.roster[0].id == 0
