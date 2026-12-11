"""The loss rule on 27 real matches, rally by rally.

``fixtures/loss_rule_matches.json.gz`` holds each match reduced to what the
rule reads (names anonymised) and the call the measured rule made on every
rally — the one scored against the users' own marks (2026-12, 81 of 90
causes, 431 of 442 winners) — with the touch that decided each point and every touch's stat-sheet line. A
change to the rule that moves any call fails here: re-measure it, then
regenerate the expected calls.
"""

import gzip
import json
from pathlib import Path

import pytest

from yp_video.court import loss_rule

FIXTURE = Path(__file__).parent / "fixtures" / "loss_rule_matches.json.gz"
MATCHES = json.loads(gzip.decompress(FIXTURE.read_bytes()))["matches"]


@pytest.mark.parametrize("match", MATCHES, ids=[m["name"] for m in MATCHES])
def test_every_call_unchanged(match):
    got = loss_rule.judge(match["analysis"], match["court"], match["corrections"], match["rallies"])
    assert got == match["expected"]


def test_every_stat_is_on_the_sheet():
    filed = {s["stat"] for m in MATCHES for p in m["expected"] for s in p["stats"]}
    assert filed <= loss_rule.STATS
    assert loss_rule.WINNING_STATS <= filed
