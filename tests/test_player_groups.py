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
    labels = player_groups(vectors, events, params=PARAMS)
    groups = _groups_of(labels, person)
    assert sorted(groups) == list(range(15))
    assert all(len(who) == 1 for who in groups.values())
    assert {next(iter(groups[k])) for k in range(12)} == set(range(12))
    assert {next(iter(groups[k])) for k in range(12, 15)} == {12, 13, 14}


def test_far_unit_stays_unassigned():
    vectors, events, _ = _people([(6, 3)] * 14)
    loner = -vectors[0]
    labels = player_groups(np.vstack([vectors, loner]), events + [1],
                           params=GroupParams(seeds=12, extra=0, min_seed_events=4, join_distance=0.05))
    assert labels[-1] == -1


def test_must_link_wins_over_cannot_link():
    vectors, events, _ = _people([(1, 3), (1, 3)])
    labels = player_groups(vectors, events, must=[(0, 1)], cannot=[(0, 1)], params=PARAMS)
    assert labels[0] == labels[1] >= 0


def test_cannot_link_is_respected():
    vectors, events, _ = _people([(1, 3)])
    twin = np.vstack([vectors, vectors])
    labels = player_groups(twin, events * 2, cannot=[(0, 1)], params=PARAMS)
    assert labels[0] != labels[1]


def test_small_video_returns_fewer_groups():
    vectors, events, person = _people([(5, 2)] * 4)
    labels = player_groups(vectors, events, params=PARAMS)
    groups = _groups_of(labels, person)
    assert max(labels) <= 3 + 3
    assert all(len(who) == 1 for who in groups.values())


def test_nan_vector_is_unassigned():
    vectors, events, person = _people([(6, 3)] * 3)
    vectors[2] = np.nan
    labels = player_groups(vectors, events, params=PARAMS)
    assert labels[2] == -1
    others = [label for i, label in enumerate(labels) if i != 2]
    assert min(others) >= 0
    assert all(len(who) == 1 for who in _groups_of(labels, person).values())


def test_labels_are_deterministic_under_ties():
    vectors, events, _ = _people([(1, 3)] * 5, noise=0.0)
    vectors = np.vstack([vectors, vectors])
    args = (vectors, events * 2)
    assert player_groups(*args, params=PARAMS) == player_groups(*args, params=PARAMS)


def test_never_more_than_fifteen_groups():
    # Twenty people, every single appearance already big enough to seed.
    vectors, events, _ = _people([(3, 5)] * 20)
    labels = player_groups(vectors, events,
                           params=GroupParams(seeds=12, extra=3, min_seed_events=2, join_distance=0.05))
    assert max(labels) == 14


def test_no_units_returns_no_labels():
    assert player_groups(np.empty((0, 0)), [], params=PARAMS) == []
    assert player_groups(np.empty((0, DIM)), [], params=PARAMS) == []


def test_unnormalized_rows_group_like_normalized():
    # float16 rows arrive a hair off unit length; scale them far more than that.
    vectors, events, _ = _people([(6, 3)] * 12 + [(2, 1)] * 3, noise=0.004)
    scales = np.random.default_rng(9).uniform(0.5, 2.0, size=(len(vectors), 1))
    assert player_groups(vectors * scales, events, params=PARAMS) == player_groups(vectors, events, params=PARAMS)


def test_short_clip_never_merges_different_people_into_a_seed():
    # Six people, then ten strangers in five look-alike pairs (each pair far
    # beyond join_distance apart, yet nearer than anyone else): twelve seeds
    # are out of reach, and pairing strangers would add seeds.
    vectors, events, person = _people([(3, 4)] * 6, seed=11)
    rng = np.random.default_rng(12)
    for pair in range(5):
        centre = rng.normal(size=DIM)
        centre /= np.linalg.norm(centre)
        for _ in range(2):
            v = centre + rng.normal(scale=0.15, size=DIM)
            vectors = np.vstack([vectors, v / np.linalg.norm(v)])
            events.append(4)
            person.append(6 + len(person) - 18)
    labels = player_groups(vectors, events, params=GroupParams(seeds=12, extra=3, min_seed_events=8,
                                                               join_distance=0.012))
    assert all(len(who) == 1 for who in _groups_of(labels, person).values())
