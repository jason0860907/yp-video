"""Split one video's appearances (units) into up to 20 players.

The reference the App's Swift port is checked against
(``VolleyIQ/VolleyIQTests/Fixtures/player_groups.json``), so it is plain
numpy with every tie broken by index — no scipy, whose tie order the port
could not reproduce.

1. Must-links (the user's merges) join units up front; everything else
   starts on its own.
2. Seeds: average-linkage agglomeration from the tightest pair upward to
   ``join_distance``, never merging across one of the user's cannot-links.
   It stops the first time ``seeds`` clusters hold at least
   ``min_seed_events`` touches; a video that never gets there keeps the
   moment it had the most. Seeds within
   ``join_distance`` of each other then merge: one person can reach the
   seed size twice before the twelfth player does.
3. Every other must-link component joins its nearest non-conflicting seed
   within ``join_distance`` (average cosine distance to the seed's
   members), closest components first. Distances stay measured to the
   seeds as they were before any joined; only the conflicts grow.
4. What is left agglomerates on its own up to ``join_distance``; its
   biggest groups fill the players up to ``seeds + extra``. Everything else
   is -1: wrongly splitting one person costs less than merging two.

Only the user's statements constrain the grouping. Rules that are right
almost always — two halves of one set, two tracklets alive together — made
it worse on the labeled sideline videos (F0.5 .679 without either, .659
with halves, .637 with both): one early wrong merge then conflicts with the
right person forever (work/player-groups-20261202).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GroupParams:
    seeds: int
    extra: int
    #: Touches a cluster needs to count as a seed.
    min_seed_events: int
    #: Average cosine distance within which a unit joins a group.
    join_distance: float


#: Measured 2026-12-06 with the reid-tracklet-ss-20261206 package on five
#: ReID-labeled sideline videos (human names, work/player-groups-20261202's
#: measure.py via work/reid-res-20261203/group_eval.py): pairwise precision
#: .748 / recall .726 / F0.5 .743 with 1% of touches unassigned, the best
#: join distance on a .006–.030 grid (the old package's 8 / 0.012 scored
#: .667). Distances are the package's: retune with any new ReID weights.
PLAYER_GROUP_PARAMS = GroupParams(seeds=12, extra=8, min_seed_events=8, join_distance=0.024)


class _Clusters:
    """Constrained average-linkage state over must-link components."""

    def __init__(self, members, dist, events, clash):
        self.members = [list(m) for m in members]
        k = len(self.members)
        self.events = [sum(events[i] for i in m) for m in self.members]
        self.active = [True] * k
        self.d = np.full((k, k), np.inf)
        for a in range(k):
            for b in range(a + 1, k):
                self.d[a, b] = self.d[b, a] = dist[np.ix_(self.members[a], self.members[b])].mean()
        self.conflict = np.zeros((k, k), dtype=bool)
        for a in range(k):
            for b in range(a + 1, k):
                self.conflict[a, b] = self.conflict[b, a] = clash[np.ix_(self.members[a], self.members[b])].any()

    def closest(self) -> tuple[int, int, float] | None:
        """The nearest mergeable pair; ties go to the smallest (a, b)."""
        if sum(self.active) < 2:
            return None
        masked = np.where(self.conflict, np.inf, self.d)
        masked[np.tril_indices(len(masked))] = np.inf
        inactive = ~np.array(self.active, dtype=bool)
        masked[inactive, :] = np.inf
        masked[:, inactive] = np.inf
        flat = int(np.argmin(masked))
        a, b = divmod(flat, len(masked))
        return (a, b, float(masked[a, b])) if np.isfinite(masked[a, b]) else None

    def merge(self, a: int, b: int) -> None:
        na, nb = len(self.members[a]), len(self.members[b])
        row = (na * self.d[a] + nb * self.d[b]) / (na + nb)
        self.d[a], self.d[:, a] = row, row
        self.d[a, a] = np.inf
        self.conflict[a] |= self.conflict[b]
        self.conflict[:, a] = self.conflict[a]
        self.members[a] += self.members[b]
        self.events[a] += self.events[b]
        self.members[b], self.events[b], self.active[b] = [], 0, False
        self.d[b], self.d[:, b] = np.inf, np.inf

    def groups(self) -> list[list[int]]:
        return [sorted(m) for m, on in zip(self.members, self.active) if on]


def _components(units: list[int], must: Sequence[tuple[int, int]]) -> list[list[int]]:
    """Must-link components over ``units``, ordered by their first unit."""
    parent = {i: i for i in units}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in must:
        if i in parent and j in parent:
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    out: dict[int, list[int]] = {}
    for i in units:
        out.setdefault(find(i), []).append(i)
    return sorted(out.values(), key=lambda m: m[0])


def _unit_clash(n, cannot) -> np.ndarray:
    """Unit pairs the user said are two people."""
    clash = np.zeros((n, n), dtype=bool)
    for i, j in cannot:
        if 0 <= i < n and 0 <= j < n and i != j:
            clash[i, j] = clash[j, i] = True
    return clash


def _by_size(groups, events):
    """Most touches first; ties by first unit."""
    return sorted(groups, key=lambda m: (-sum(events[i] for i in m), m[0]))


def player_groups(
    vectors: np.ndarray,
    events: Sequence[int],
    must: Sequence[tuple[int, int]] = (),
    cannot: Sequence[tuple[int, int]] = (),
    params: GroupParams = PLAYER_GROUP_PARAMS,
) -> list[int]:
    """Group label per unit: seeds 0.., then extras; -1 unassigned.

    ``vectors`` are L2-normalized unit centroids (a NaN row takes no part);
    ``must``/``cannot`` the user's same-person / different-person pairs.
    Units in rallies outside every set are the caller's to leave out.
    """
    n = len(events)
    labels = [-1] * n
    if n == 0:
        return labels
    vectors = np.asarray(vectors, dtype=float).reshape(n, -1)
    valid = [i for i in range(n) if np.isfinite(vectors[i]).all() and np.linalg.norm(vectors[i]) > 0]
    if not valid:
        return labels
    # Shipped rows are float16, a hair off unit length: the parameters were
    # measured on unit vectors, so every row is renormalized here.
    vectors = vectors / np.linalg.norm(np.nan_to_num(vectors), axis=1, keepdims=True).clip(1e-12)
    dist = np.clip(1.0 - vectors @ np.nan_to_num(vectors).T, 0.0, 2.0)
    components = _components(valid, must)
    clash = _unit_clash(n, cannot)

    def big(c: _Clusters) -> list[list[int]]:
        return [sorted(m) for m, e, on in zip(c.members, c.events, c.active)
                if on and e >= params.min_seed_events]

    clusters = _Clusters(components, dist, events, clash)
    best = big(clusters)
    # Never past join_distance: a short video that cannot reach ``seeds``
    # would otherwise pair strangers into seeds just to have more of them.
    while (len(best) < params.seeds and (pair := clusters.closest()) is not None
           and pair[2] <= params.join_distance):
        clusters.merge(pair[0], pair[1])
        now = big(clusters)
        if len(now) > len(best):
            best = now
    # One person can reach the seed size twice before the twelfth player
    # does: seeds within join_distance of each other are one player.
    joined_seeds = _Clusters(best, dist, events, clash)
    while (pair := joined_seeds.closest()) is not None and pair[2] <= params.join_distance:
        joined_seeds.merge(pair[0], pair[1])
    # A video can start with more than ``seeds`` big units; the rest wait
    # their turn like any other unit.
    seeds = _by_size(joined_seeds.groups(), events)[: params.seeds]

    seeded = {i for m in seeds for i in m}
    rest = [m for m in components if m[0] not in seeded]
    if seeds and rest:
        pool = _Clusters(seeds + rest, dist, events, clash)
        s = len(seeds)
        order = sorted(range(s, len(pool.members)), key=lambda c: (pool.d[c, :s].min(), pool.members[c][0]))
        joined = set()
        for c in order:
            fits = [g for g in range(s) if not pool.conflict[g, c] and pool.d[g, c] <= params.join_distance]
            if fits:
                g = min(fits, key=lambda g: (pool.d[g, c], g))
                seeds[g] = seeds[g] + pool.members[c]
                pool.conflict[g] |= pool.conflict[c]
                pool.conflict[:, g] = pool.conflict[g]
                joined.add(c)
        rest = [pool.members[c] for c in range(s, len(pool.members)) if c not in joined]

    extras = []
    room = params.seeds + params.extra - len(seeds)
    if rest and room > 0:
        leftovers = _Clusters(rest, dist, events, clash)
        while (pair := leftovers.closest()) is not None and pair[2] <= params.join_distance:
            leftovers.merge(pair[0], pair[1])
        extras = _by_size(leftovers.groups(), events)[:room]

    for label, group in enumerate(seeds + extras):
        for i in group:
            labels[i] = label
    return labels
