"""The one-shot corrections 8.0 rewrite (scripts/rewrite_corrections_v8.py),
on dicts only: nothing here reaches R2."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "rewrite_corrections_v8", Path(__file__).resolve().parents[1] / "scripts/rewrite_corrections_v8.py"
)
rewrite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rewrite)


def _v7(**changes):
    return {
        "schema_version": "7.0",
        "match_id": "m",
        "roster": [
            {"number": 7, "name": "王", "position": "OH", "hue": 3, "player_id": None},
            {"number": 11, "name": "", "position": "", "hue": 5},
        ],
        "player_identification": {"unit_roster": {"u": 7}, "event_overrides": {"e": 11}},
        **changes,
    }


def test_upgrade_converts_roster():
    upgraded = rewrite.upgrade(_v7())
    assert upgraded["schema_version"] == "8.0"
    assert upgraded["roster"] == [
        {"id": 7, "jersey": 7, "name": "王", "position": "OH", "hue": 3},
        {"id": 11, "jersey": 11, "name": "", "position": "", "hue": 5},
    ]
    # The pairings name the same people: ids are the old numbers.
    assert upgraded["player_identification"] == {"unit_roster": {"u": 7}, "event_overrides": {"e": 11}}


def test_upgrade_skips_v8():
    once = rewrite.upgrade(_v7())
    assert rewrite.upgrade(once) is None


def test_upgrade_refuses_unknown_version():
    with pytest.raises(ValueError):
        rewrite.upgrade(_v7(schema_version="6.0"))
