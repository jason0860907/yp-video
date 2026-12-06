"""The player grouping held to the shared fixture.

The fixture lives with the App (``VolleyIQTests/Fixtures/player_groups.json``);
the Swift port reads the same file, so a change on either side fails until
both agree again. A NaN vector row is ``null`` there.

Regenerate after a deliberate change to the grouping or its parameters:

  cd yp-video && .venv/bin/python tests/test_player_groups_fixture.py
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from yp_video.reid.player_groups import PLAYER_GROUP_PARAMS, GroupParams, player_groups

FIXTURE = Path(__file__).resolve().parents[2] / "VolleyIQ/VolleyIQTests/Fixtures/player_groups.json"
DIM = 8


def _vectors(case) -> np.ndarray:
    rows = [row if row is not None else [np.nan] * DIM for row in case["vectors"]]
    return np.array(rows, dtype=float).reshape(len(rows), DIM)


def _run(case, params: GroupParams) -> list[int]:
    return player_groups(_vectors(case), case["events"],
                         must=[tuple(p) for p in case["must"]], cannot=[tuple(p) for p in case["cannot"]],
                         params=params)


def test_grouping_matches_fixture():
    fixture = json.loads(FIXTURE.read_text())
    params = GroupParams(**fixture["params"])
    assert params == PLAYER_GROUP_PARAMS
    for case in fixture["cases"]:
        assert _run(case, params) == case["labels"], case["name"]


def _people(spec, seed, noise=0.01):
    rng = np.random.default_rng(seed)
    vectors, events = [], []
    for units, per_unit in spec:
        centre = rng.normal(size=DIM)
        centre /= np.linalg.norm(centre)
        for _ in range(units):
            v = centre + rng.normal(scale=noise, size=DIM)
            vectors.append(v / np.linalg.norm(v))
            events.append(per_unit)
    return np.array(vectors), events


def _cases():
    def case(name, vectors, events, must=(), cannot=()):
        rows = [None if not np.isfinite(v).all() else [round(float(x), 4) for x in v] for v in vectors]
        return {"name": name, "vectors": rows, "events": list(events),
                "must": [list(p) for p in must], "cannot": [list(p) for p in cannot]}

    v, e = _people([(6, 3)] * 12 + [(2, 1)] * 3, seed=1)
    yield case("fifteen people: twelve seeds and three extras", v, e)
    v, e = _people([(3, 5)] * 20, seed=2)
    yield case("twenty people: never more than fifteen groups", v, e)
    v, e = _people([(6, 3)] * 14, seed=3)
    yield case("a unit far from everyone fills the last free group", np.vstack([v, -v[0]]), e + [1])
    v, e = _people([(3, 3)], seed=4)
    yield case("cannot-link splits identical looks", np.vstack([v, v]), e * 2, cannot=[(0, 3)])
    v, e = _people([(1, 3), (1, 3)], seed=5)
    yield case("must-link wins over cannot-link", v, e, must=[(0, 1)], cannot=[(0, 1)])
    v, e = _people([(6, 3)] * 3, seed=6)
    v[2] = np.nan
    yield case("a NaN vector is unassigned", v, e)
    v, e = _people([(1, 9)] * 5, seed=7, noise=0.0)
    yield case("ties break by index", np.vstack([v, v]), e * 2)
    v, e = _people([(5, 2)] * 4, seed=8)
    yield case("a small video gives fewer groups", v, e, must=[(0, 6)])
    yield case("no units", np.empty((0, DIM)), [])
    v, e = _people([(6, 3)] * 12 + [(2, 1)] * 3, seed=9, noise=0.004)
    scales = np.random.default_rng(10).uniform(0.5, 2.0, size=(len(v), 1))
    yield case("rows off unit length are renormalized", v * scales, e)
    v, e = _people([(3, 4)] * 6, seed=11)
    rng = np.random.default_rng(12)
    for _ in range(5):
        centre = rng.normal(size=DIM)
        centre /= np.linalg.norm(centre)
        for _ in range(2):
            x = centre + rng.normal(scale=0.15, size=DIM)
            v = np.vstack([v, x / np.linalg.norm(x)])
            e.append(4)
    yield case("a short clip never pairs strangers into seeds", v, e)
    # Noise sized so a pair's expected distance (noise² × DIM) sits at the
    # join distance.
    v, e = _people([(6, 3)] * 14, seed=13, noise=0.055)
    yield case("appearances near the join distance", v, e)


def _write():
    cases = []
    for case in _cases():
        case["labels"] = _run(case, PLAYER_GROUP_PARAMS)
        cases.append(case)
    FIXTURE.write_text(json.dumps({"params": asdict(PLAYER_GROUP_PARAMS), "cases": cases},
                                  ensure_ascii=False) + "\n")
    print(FIXTURE, [max(c["labels"], default=-1) + 1 for c in cases])


if __name__ == "__main__":
    _write()
