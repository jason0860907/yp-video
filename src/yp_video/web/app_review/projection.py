"""App-shaped projection of a customer result: a port of the iOS clip builder.

Volleyball rules (attacks, how a point was decided) are not derived here: they
arrive in the result as ``attacks`` / ``rally_outcomes``, computed once by
``yp_video.action.rules``. What is left is framing clips around them and
applying the customer's corrections and the loss rule's result
(``yp_video.court.loss_rule``: winners, reasons, deciding touches), which the
App does on-device — with one exception, ``TouchIndex.inferred_loss_reason``,
which the App also derives on-device and this module mirrors. This module
mirrors ``Match+Actions.swift`` (``TouchIndex``, ``actionClips``,
``scoreClips``) and ``TouchContext.window``; the shared fixture
``VolleyIQTests/Fixtures/clip_windows.json`` holds both sides to one answer.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from yp_video.action import rules
from yp_video.action.sets import assign
from yp_video.contracts.action import ACTOR_LABELS, END_LABELS, ActionLabel
from yp_video.court.loss_rule import STATS

from .models import Bundle, Deciding, Event, Rally, RulePoint, Side, Window
from .stats import Player, Stats, summary

PAD = 1.0
# Lead-in before a chain's first touch, short so a play opens on its own
# receive rather than on the serve or attack 0.5–1.3 s before it.
CHAIN_LEAD = 0.3


class Touch(TypedDict):
    kind: str
    time: float
    event_id: str
    player: Player | None
    #: The ball was seen at contact.
    visible: bool


class CourtScore(TypedDict):
    """Running camera-side points of a set (``CourtScoreTimeline``)."""

    set: int
    #: Court side -> points.
    points: dict[str, int]
    #: Rallies of the set with no known winner.
    unknown: int


class Attack(TypedDict):
    """One 組織進攻 of a rally: its own touches' span and the spiker."""

    key: str
    start: float
    end: float
    player: Player | None


class Clip(TypedDict):
    """An action or score clip, as the App frames it."""

    key: str
    kind: ActionLabel
    #: Actions: the clip's number among all actions; scores: its rally's index
    #: (or its number when outside every rally).
    index: int
    anchor_time: float
    #: The touch a user's mark lands on (a score's deciding touch).
    event_id: str
    rally_index: int | None
    set: int
    start: float
    end: float
    #: The window before any user trim.
    default_window: tuple[float, float]
    player: Player | None
    loss_reason: str | None
    loss_reason_inferred: bool
    winner: Side | None
    court_score: CourtScore | None
    #: Scores only: whether the deciding touch (``event_id``) won or lost the
    #: point, as the loss rule judged it; None when nothing did.
    deciding_effect: Literal["won", "lost"] | None
    #: Actions only: the touch's stat-sheet line (``TouchStat``), None
    #: without a rule result that holds.
    stat: str | None
    #: Scores only: the stat-sheet line of the touch that lost the point.
    losing_stat: str | None
    tag_ids: list[str]
    touches: list[Touch]
    #: Actions only: the number among clips of the same kind (扣球 #3).
    kind_index: NotRequired[int]


class RallyClip(TypedDict):
    """A rally of the timeline: its stored fields plus what the App derives."""

    index: int
    set: int
    start: float
    end: float
    #: The model's highlight score (★).
    score: int
    #: Library rows only: the App's rally UUID and its match.
    id: NotRequired[str]
    match_id: NotRequired[str]
    deleted_at: NotRequired[int | None]
    key: str
    kind: Literal["rally"]
    rally_index: int
    winner: Side | None
    court_score: CourtScore | None
    touches: list[Touch]
    #: Its attacks, in time order.
    attacks: list[Attack]
    loss_reason: str | None
    loss_reason_inferred: bool


class Preview(TypedDict):
    rallies: list[RallyClip]
    actions: list[Clip]
    scores: list[Clip]
    roster: list[Player]
    court_totals: list[CourtScore]
    warnings: list[str]
    stats: Stats


def kind(event: Event) -> str:
    return rules.kind({"label": event.label})


def ends_rally(event: Event) -> bool:
    """A whistle: the ball on the floor, off the antenna, or any other end."""
    return kind(event) in END_LABELS


def is_touch(event: Event) -> bool:
    """A player's touch — not the ball meeting the net or ending the rally."""
    return kind(event) in ACTOR_LABELS


def clip_key(event: Event) -> str:
    return f"{event.time:.3f}"


def player_ids(bundle: Bundle) -> dict[str, int]:
    """Action event id → the roster player id the App credits it to."""
    correction = bundle.corrections
    if not correction or not correction.player_identification:
        return {}
    pi = correction.player_identification
    players = {}
    identification = bundle.identification
    if identification and pi.result_id == identification.job_id:
        for unit in identification.units:
            if unit.key not in pi.removed_units and unit.key in pi.unit_roster:
                players.update(dict.fromkeys(unit.events, pi.unit_roster[unit.key]))
    players.update(pi.event_overrides)
    return {event: player for event, player in players.items() if player is not None}


@dataclass(frozen=True)
class Context:
    """``TouchContext``: one anchor plus what frames a clip around it."""

    anchor: Event
    chain: list[Event]
    prev: Event | None
    next: Event | None
    rally: Rally | None
    key: str
    # The build-up opens on a receive with no touch before it in the rally.
    opens_on_receive: bool = False
    # A point's ending: whether its chain's last touch won or lost it, as the
    # loss rule judged it.
    deciding_effect: str | None = None

    @property
    def markable(self) -> Event:
        if not ends_rally(self.anchor):
            return self.anchor
        touches = [e for e in self.chain if is_touch(e)]
        return touches[-1] if touches else self.prev or self.anchor

    def window(self, mode: Window) -> tuple[float, float]:
        if mode == "whole_rally" and self.rally:
            start = max(0, self.rally.start)
            return start, max(start, self.rally.end)
        anchor = self.anchor.time
        chain_start = self.chain[0].time if self.chain else anchor
        if ends_rally(self.anchor):
            start = max(0, chain_start - CHAIN_LEAD)
            return start, max(start, anchor + PAD)
        result = (
            self.next.time if self.next else self.rally.end if self.rally else anchor
        )
        if mode != "full_play":
            lo = anchor - PAD
        elif self.opens_on_receive and self.rally:
            lo = self.rally.start
        else:
            lo = chain_start - CHAIN_LEAD
        start = max(0, lo)
        return start, max(start, result + PAD)


class TouchIndex:
    """Events sliced by rally with the backend's rules re-addressed onto them."""

    def __init__(
        self,
        events: list[Event],
        rallies: list[Rally],
        bundle: Bundle,
    ):
        # Sort positions, not values: the rules address events by position.
        order = sorted(range(len(events)), key=lambda i: (events[i].time, i))
        position_of = {shipped: p for p, shipped in enumerate(order)}
        self.all = [events[i] for i in order]
        ordered = sorted(rallies, key=lambda r: r.start)
        # Containment is start <= t <= end with no tolerance, as the backend.
        self.rally_of: list[Rally | None] = [None] * len(self.all)
        self.ranges: dict[int, range] = {}
        cursor = 0
        for position, event in enumerate(self.all):
            while cursor < len(ordered) and event.time > ordered[cursor].end:
                cursor += 1
            if cursor == len(ordered) or event.time < ordered[cursor].start:
                continue
            rally = ordered[cursor]
            self.rally_of[position] = rally
            first = self.ranges.get(rally.index, range(position, position)).start
            self.ranges[rally.index] = range(first, position + 1)
        self.attack_of: dict[int, list[int]] = {}
        for attack in bundle.result.attacks:
            members = [position_of[i] for i in attack.event_indices]
            for position in members:
                self.attack_of[position] = members
        self.outcomes: dict[int, tuple[int | None, list[int]]] = {}
        for outcome in bundle.result.rally_outcomes:
            self.outcomes.setdefault(
                outcome.rally_index,
                (
                    None
                    if outcome.score_event_index is None
                    else position_of[outcome.score_event_index],
                    [position_of[i] for i in outcome.deciding_event_indices],
                ),
            )

    def events_in(self, rally_index: int) -> list[Event]:
        return [self.all[p] for p in self.ranges.get(rally_index, [])]

    def whistle(self, rally_index: int) -> int | None:
        position = self.outcomes.get(rally_index, (None, []))[0]
        if position is None:
            return None
        rally = self.rally_of[position]
        return position if rally and rally.index == rally_index else None

    def inferred_loss_reason(self, rally_index: int, removed: set[str]) -> str | None:
        """A serve or receive error read off the rally's shape, after the
        customer's removals.

        A deliberate mirror of the App's ``TouchIndex.inferredLossReason``
        (Match+Actions.swift), not a rule from ``action.rules``: it depends on
        corrections only the App sees, so the App derives it on-device and
        this port must answer the same.
        """
        kinds = [
            kind(e)
            for e in self.events_in(rally_index)
            if is_touch(e) and clip_key(e) not in removed
        ]
        return {("serve",): "serve_error", ("serve", "receive"): "receive_error"}.get(
            tuple(kinds)
        )

    def scope(self, position: int) -> range:
        rally = self.rally_of[position]
        return self.ranges[rally.index] if rally else range(len(self.all))

    def chain(self, position: int) -> list[Event]:
        """The anchor's attack up to it, from the serve it was received off."""
        attack = self.attack_of.get(position)
        if attack is None:
            return [self.all[position]]
        serve = self.serve_before(attack)
        lead = [] if serve is None else [self.all[serve]]
        return lead + [self.all[p] for p in attack[: attack.index(position) + 1]]

    def serve_before(self, attack: list[int]) -> int | None:
        first = attack[0]
        if (
            kind(self.all[first]) == "receive"
            and self.rally_of[first] is not None
            and first - 1 in self.scope(first)
            and kind(self.all[first - 1]) == "serve"
        ):
            return first - 1
        return None

    def opens_on_receive(self, position: int) -> bool:
        head = self.attack_of.get(position, [position])[0]
        return (
            kind(self.all[head]) == "receive"
            and self.rally_of[head] is not None
            and self.scope(head).start == head
        )

    def context(self, position: int) -> Context:
        anchor = self.all[position]
        rally = self.rally_of[position]
        scoped = [self.all[p] for p in self.scope(position)]
        return Context(
            anchor=anchor,
            chain=self.chain(position),
            prev=next((e for e in reversed(scoped) if e.time < anchor.time), None),
            next=next((e for e in scoped if e.time > anchor.time), None),
            rally=rally,
            key=clip_key(anchor),
            opens_on_receive=self.opens_on_receive(position),
        )

    def framing(
        self, position: int, mode: Window
    ) -> tuple[tuple[float, float], list[Event]]:
        """Playback bounds and timeline events; 組織進攻 runs a receive or a
        set on through its attack's spike, a received attack from its serve,
        and one opening the rally on its receive from the rally's start."""
        original = self.context(position)
        terminal = (
            self.attack_of.get(position, [position])[-1]
            if mode == "full_play"
            else position
        )
        framed = self.context(terminal)
        if mode == "to_next":
            events = [original.anchor]
        elif mode == "full_play":
            events = framed.chain
        else:
            events = (
                self.events_in(original.rally.index)
                if original.rally
                else [original.anchor]
            )
        return framed.window(mode), events

    def ending(
        self, anchor: Event, key: str, rally: Rally | None, ruling: Deciding | None
    ) -> Context:
        """The play that decided the point: the loss rule's deciding touch
        (``ruling``, None where the rule does not hold) when it names one
        still in the rally (the play up to it, and won or lost), else the
        outcome's positional guess."""
        position = next(
            (
                p
                for p in self.ranges.get(rally.index, [])
                if self.all[p].id == ruling.event_id and is_touch(self.all[p])
            ),
            None,
        ) if ruling else None
        if position is not None:
            chain = self.chain(position)
            return Context(
                anchor=anchor,
                chain=chain,
                prev=chain[-1],
                next=None,
                rally=rally,
                key=key,
                deciding_effect=ruling.effect,
            )
        deciding = (
            [self.all[p] for p in self.outcomes.get(rally.index, (None, []))[1]]
            if rally
            else []
        )
        return Context(
            anchor=anchor,
            chain=deciding,
            prev=deciding[-1] if deciding else None,
            next=None,
            rally=rally,
            key=key,
        )


def court_scores(rallies: list[Rally], winner) -> tuple[dict[int, CourtScore], list[CourtScore]]:
    """``CourtScoreTimeline``: running camera-side points per set."""
    by_rally, totals = {}, []
    for set_number in sorted({r.set for r in rallies}):
        ordered = sorted(
            (r for r in rallies if r.set == set_number),
            key=lambda r: (r.start, r.index),
        )
        observed = {winner(r) for r in ordered} - {None}
        opposite = {"left": "right", "right": "left", "near": "far", "far": "near"}
        sides = [s for s in opposite if s in observed or opposite[s] in observed]
        points = dict.fromkeys(sides, 0)
        unknown = 0
        for rally in ordered:
            if side := winner(rally):
                points[side] += 1
            else:
                unknown += 1
            by_rally[rally.index] = {
                "set": set_number,
                "points": dict(points),
                "unknown": unknown,
            }
        totals.append({"set": set_number, "points": points, "unknown": unknown})
    return by_rally, totals


def rally_plays(bundle: Bundle, actions: list[dict], scores: list[dict]) -> dict[int, dict]:
    """``Match.rallyPlays`` + ``attackSpans``: each rally's attacks — the
    surviving spike clips the backend named attacks, spanning their own
    touches — and the loss reason its score clip carries."""
    events = bundle.result.action_events
    spans = {}
    for attack in bundle.result.attacks:
        touches = [events[i] for i in attack.event_indices if 0 <= i < len(events)]
        if touches:
            spans[clip_key(touches[-1])] = (touches[0].time, max(touches[0].time, touches[-1].time))
    plays: dict[int, dict] = {}

    def play(rally_index: int) -> dict:
        return plays.setdefault(
            rally_index, {"attacks": [], "loss_reason": None, "loss_reason_inferred": False}
        )

    for c in actions:
        if c["kind"] == "spike" and c["key"] in spans and c["rally_index"] is not None:
            start, end = spans[c["key"]]
            play(c["rally_index"])["attacks"].append(
                {"key": c["key"], "start": start, "end": end, "player": c["player"]}
            )
    for c in scores:
        if c["rally_index"] is not None and c["loss_reason"]:
            play(c["rally_index"]).update(
                loss_reason=c["loss_reason"], loss_reason_inferred=c["loss_reason_inferred"]
            )
    return plays


def project(
    bundle: Bundle, *, mode: Window = "full_play", corrected: bool = True
) -> Preview:
    correction = bundle.corrections if corrected else None
    source_rallies = bundle.result.rallies
    if corrected and bundle.library_rallies is not None:
        source_rallies = [r for r in bundle.library_rallies if r.deleted_at is None]
    rallies = sorted(
        (
            r
            for r in source_rallies
            if not correction or r.index not in correction.deleted_rally_indices
        ),
        key=lambda r: (r.start, r.index),
    )
    # The user's 局開頭 / 局結尾 marks: rallies outside every set leave, the
    # rest take the set they play in, and only touches inside a set's span
    # (its first rally's start to its last rally's end) count — as the App's
    # Match.setSpans.
    spans: list[tuple[float, float]] | None = None
    excluded: list[Rally] = []
    marks = correction.sets if correction else None
    if marks and {r.index for r in rallies} & {*marks.starts, *marks.ends}:
        numbers = assign(((r.index, r.start) for r in rallies), marks.starts, marks.ends)
        excluded = [r for r in rallies if r.index not in numbers]
        rallies = [r.model_copy(update={"set": numbers[r.index]}) for r in rallies if r.index in numbers]
        by_set: dict[int, list[Rally]] = {}
        for r in rallies:
            by_set.setdefault(r.set, []).append(r)
        spans = [(min(r.start for r in s), max(r.end for r in s)) for s in by_set.values()]

    def counted(event: Event) -> bool:
        return spans is None or any(start <= event.time <= end for start, end in spans)

    overrides = correction.rally_winner_overrides if correction else {}
    # Rally index -> the loss rule's point; None when the match has no rule
    # result (then the rally-shape guess stands in for its reasons).
    rule = {p.rally_index: p for p in bundle.rule.points} if bundle.rule else None

    def winner(rally: Rally | None):
        """The user's call, then the rule's, then the detector's."""
        point = rule.get(rally.index) if rule and rally else None
        return rally and (overrides.get(rally.index) or (point and point.winner) or rally.winner)

    roster = {r.id: r.model_dump() for r in bundle.roster} if corrected else {}
    players = player_ids(bundle) if corrected else {}
    annotations = (
        {c.key: c for c in correction.actions + correction.scores} if correction else {}
    )
    index = TouchIndex(bundle.result.action_events, rallies, bundle)

    def score_key(rally: Rally) -> str:
        """The key of the rally's Score clip: its whistle's, else its id's."""
        whistle = index.whistle(rally.index)
        if whistle is not None:
            return clip_key(index.all[whistle])
        uuid = bundle.rally_ids.get(rally.index)
        return f"rally-{uuid}" if uuid else f"unmapped-rally-{rally.index}"

    def ruling(rally: Rally) -> RulePoint | None:
        """The rule's point while it still describes the rally: judged for
        the side that won it, and not contradicted by the user's own loss
        reason (the rule's touch and sheet were read off its reason)."""
        point = rule.get(rally.index) if rule else None
        mark = annotations.get(score_key(rally))
        marked = mark.loss_reason if mark else None
        if not point or point.winner not in (None, winner(rally)):
            return None
        return point if marked in (None, point.loss_reason) else None

    removed_actions = (
        {c.key for c in correction.actions if c.removed} if correction else set()
    )
    removed_scores = (
        {c.key for c in correction.scores if c.removed} if correction else set()
    )
    # Event id -> its stat-sheet line, over the rallies the rule holds for;
    # a line this port does not know is not counted, as in the App.
    touch_stats = {
        s.event_id: s.stat
        for r in rallies
        if (point := ruling(r))
        for s in point.stats
        if s.stat in STATS
    }
    by_rally, totals = court_scores(rallies, winner)

    def player(e: Event):
        player_id = players.get(e.id)
        return roster.get(player_id) if player_id is not None else None

    def touch(e: Event) -> Touch:
        return {
            "kind": kind(e),
            "time": e.time,
            "event_id": e.id,
            "player": player(e),
            "visible": e.visible,
        }

    def clip(
        context: Context,
        number: int,
        window: tuple[float, float],
        timeline: list[Event],
        *,
        inferred: str | None = None,
        score: bool = False,
    ) -> Clip:
        ann = annotations.get(context.key)
        trimmed = ann is not None and ann.trim_start is not None
        start, end = (ann.trim_start, ann.trim_end) if trimmed else window
        rally = context.rally
        loss_reason = (ann.loss_reason if ann else None) or inferred
        return {
            "key": context.key,
            "kind": kind(context.anchor),
            "index": number,
            "anchor_time": context.anchor.time,
            "event_id": context.markable.id,
            "rally_index": rally.index if rally else None,
            "set": rally.set if rally else 1,
            "start": start,
            "end": end,
            "default_window": list(window),
            "player": player(context.markable),
            "loss_reason": loss_reason if score else None,
            "loss_reason_inferred": bool(
                score and not (ann and ann.loss_reason) and inferred
            ),
            "winner": winner(rally) if score else None,
            "court_score": by_rally.get(rally.index) if score and rally else None,
            "deciding_effect": context.deciding_effect if score else None,
            "stat": None if score else touch_stats.get(context.markable.id),
            "losing_stat": touch_stats.get(context.markable.id)
            if score and context.deciding_effect == "lost"
            else None,
            "tag_ids": ann.tag_ids if ann else [],
            "touches": [
                touch(e)
                for e in sorted(
                    index.all if trimmed else timeline, key=lambda e: e.time
                )
                if start <= e.time <= end and counted(e)
            ],
        }

    action_contexts = [
        (p, index.context(p)) for p, e in enumerate(index.all) if is_touch(e)
    ]
    actions = [
        clip(context, number, *index.framing(position, mode))
        for number, (position, context) in enumerate(
            (
                item
                for item in action_contexts
                if item[1].key not in removed_actions and counted(item[1].anchor)
            ),
            1,
        )
    ]
    # ``actionClips(anchor:)`` numbers a kind's clips among themselves:
    # 扣球 #3 is the third spike, whatever came between.
    per_kind = Counter()
    for c in actions:
        per_kind[c["kind"]] += 1
        c["kind_index"] = per_kind[c["kind"]]

    def rally_ending(rally: Rally) -> Context:
        point = ruling(rally)
        deciding = point.deciding if point else None
        key = score_key(rally)
        whistle = index.whistle(rally.index)
        anchor = (
            index.all[whistle]
            if whistle is not None
            else Event(id=key, label="score", time=rally.end, frame=0, visible=False)
        )
        return index.ending(anchor, key, rally, deciding)

    score_contexts = [rally_ending(r) for r in rallies] + [
        index.ending(e, clip_key(e), None, None)
        for p, e in enumerate(index.all)
        if ends_rally(e) and index.rally_of[p] is None
    ]
    score_contexts.sort(key=lambda c: c.anchor.time)
    visible_scores = [
        c for c in score_contexts if c.key not in removed_scores and counted(c.anchor)
    ]
    scores = [
        clip(
            context,
            context.rally.index if context.rally else number,
            context.window("whole_rally" if not context.chain else "full_play"),
            context.chain,
            # The server's rule outranks the rally-shape guess.
            inferred=context.rally
            and (
                (point.loss_reason if (point := ruling(context.rally)) else None)
                if rule is not None
                else index.inferred_loss_reason(context.rally.index, removed_actions)
            ),
            score=True,
        )
        for number, context in enumerate(visible_scores, 1)
    ]

    plays = rally_plays(bundle, actions, scores)

    warnings = []
    if bundle.library_rallies is None:
        warnings.append(
            "No library rallies: using the model's rally bounds; App trims and whistle-less Score corrections cannot be restored."
        )
    if correction and correction.player_identification:
        pi = correction.player_identification
        if pi.unit_roster and (
            not bundle.identification or pi.result_id != bundle.identification.job_id
        ):
            warnings.append(
                "Identification result missing or its result_id differs: only single-touch player assignments are applied, not the whole person grouping."
            )
    if correction:
        # A rally outside the sets keeps its marks for when it counts again.
        known = (
            {c.key for _, c in action_contexts}
            | {c.key for c in score_contexts}
            | {f"rally-{bundle.rally_ids[r.index]}" for r in excluded if r.index in bundle.rally_ids}
        )
        unresolved = [
            c.key for c in correction.actions + correction.scores if c.key not in known
        ]
        if unresolved:
            warnings.append(
                "Corrections that could not be mapped (they need the same analysis version / Rally UUID): "
                + ", ".join(unresolved)
            )
    out = {
        "rallies": [
            {
                **r.model_dump(),
                "key": str(r.index),
                "kind": "rally",
                "rally_index": r.index,
                "winner": winner(r),
                "court_score": by_rally.get(r.index),
                "touches": [touch(e) for e in index.events_in(r.index)],
                **plays.get(r.index, {"attacks": [], "loss_reason": None, "loss_reason_inferred": False}),
            }
            for r in rallies
        ],
        "actions": actions,
        "scores": scores,
        "roster": list(roster.values()),
        "court_totals": totals,
        "warnings": warnings,
    }
    out["stats"] = summary(
        rallies, out, correction.team_sides if correction else None, winner
    )
    return out
