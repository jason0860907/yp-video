"""The constrained 12+3 player grouping (reid/player_groups.py).

Vectors are synthetic: each person is a random direction in 8-D, each of
their appearances that direction plus a little noise — tight enough that
the grouping, not the embedder, is what is under test.
"""

import numpy as np

from yp_video.reid.player_groups import GroupParams, player_groups

PARAMS = GroupParams(seeds=12, extra=3, min_seed_events=4, join_distance=0.05)
DIM = 8


def _people(spec, seed=0, noise=0.01):
    """spec: [(units, events_per_unit)] per person → vectors, events, person."""
    rng = np.random.default_rng(seed)
    vectors, events, person = [], [], []
    for index, (units, per_unit) in enumerate(spec):
        centre = rng.normal(size=DIM)
        centre /= np.linalg.norm(centre)
        for _ in range(units):
            v = centre + rng.normal(scale=noise, size=DIM)
            vectors.append(v / np.linalg.norm(v))
            events.append(per_unit)
            person.append(index)
    return np.array(vectors), events, person


def _groups_of(labels, person):
    """label → set of people in it (unassigned left out)."""
    out = {}
    for label, who in zip(labels, person):
        if label >= 0:
            out.setdefault(label, set()).add(who)
    return out


def test_fifteen_people_give_twelve_seeds_and_three_extras():
    vectors, events, person = _people([(6, 3)] * 12 + [(2, 1)] * 3)
    labels = player_groups(vectors, events, [None] * len(events), params=PARAMS)
    groups = _groups_of(labels, person)
    assert sorted(groups) == list(range(15))
    assert all(len(who) == 1 for who in groups.values())
    assert {next(iter(groups[k])) for k in range(12)} == set(range(12))
    assert {next(iter(groups[k])) for k in range(12, 15)} == {12, 13, 14}


def test_never_merges_across_halves_in_one_set():
    vectors, events, _ = _people([(3, 3)])
    twin = np.vstack([vectors, vectors])
    halves = [(0, 0)] * 3 + [(0, 1)] * 3
    labels = player_groups(twin, events * 2, halves, params=PARAMS)
    assert not set(labels[:3]) & set(labels[3:])


def test_same_vector_different_sets_may_merge():
    vectors, events, _ = _people([(3, 3)])
    twin = np.vstack([vectors, vectors])
    halves = [(0, 0)] * 3 + [(1, 1)] * 3
    labels = player_groups(twin, events * 2, halves, params=PARAMS)
    assert len(set(labels)) == 1 and labels[0] >= 0


def test_far_unit_stays_unassigned():
    vectors, events, _ = _people([(6, 3)] * 14)
    loner = -vectors[0]
    labels = player_groups(np.vstack([vectors, loner]), events + [1], [None] * (len(events) + 1),
                           params=GroupParams(seeds=12, extra=0, min_seed_events=4, join_distance=0.05))
    assert labels[-1] == -1


def test_must_link_wins_over_half_conflict():
    vectors, events, _ = _people([(1, 3), (1, 3)])
    labels = player_groups(vectors, events, [(0, 0), (0, 1)], must=[(0, 1)], params=PARAMS)
    assert labels[0] == labels[1] >= 0


def test_cannot_link_is_respected():
    vectors, events, _ = _people([(1, 3)])
    twin = np.vstack([vectors, vectors])
    labels = player_groups(twin, events * 2, [None, None], cannot=[(0, 1)], params=PARAMS)
    assert labels[0] != labels[1]


def test_small_video_returns_fewer_groups():
    vectors, events, person = _people([(5, 2)] * 4)
    labels = player_groups(vectors, events, [None] * len(events), params=PARAMS)
    groups = _groups_of(labels, person)
    assert max(labels) <= 3 + 3
    assert all(len(who) == 1 for who in groups.values())


def test_nan_vector_is_unassigned():
    vectors, events, person = _people([(6, 3)] * 3)
    vectors[2] = np.nan
    labels = player_groups(vectors, events, [None] * len(events), params=PARAMS)
    assert labels[2] == -1
    others = [label for i, label in enumerate(labels) if i != 2]
    assert min(others) >= 0
    assert all(len(who) == 1 for who in _groups_of(labels, person).values())


def test_labels_are_deterministic_under_ties():
    vectors, events, _ = _people([(1, 3)] * 5, noise=0.0)
    vectors = np.vstack([vectors, vectors])
    args = (vectors, events * 2, [None] * 10)
    assert player_groups(*args, params=PARAMS) == player_groups(*args, params=PARAMS)
