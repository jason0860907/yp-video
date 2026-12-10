"""Current customer artifacts. No legacy schema conversion or inferred joins."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from yp_video.web.schemas import StrictModel


class Artifact(BaseModel):
    # Artifacts also contain presentation/model metadata we do not consume.
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)


class Event(Artifact):
    id: str
    label: str
    time: float = Field(ge=0)
    frame: int = Field(ge=0)
    # The ball was seen at contact; the App draws an unseen touch hollow.
    visible: bool


Side = Literal["left", "right", "near", "far"]


class Rally(Artifact):
    index: int = Field(ge=1)
    set: int = Field(ge=1)
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    score: int = Field(default=0, ge=0, le=100)
    winner: Side | None = None

    @model_validator(mode="after")
    def ordered(self):
        if self.end < self.start:
            raise ValueError("Rally end must not precede start")
        return self


class Attack(Artifact):
    rally_index: int = Field(ge=1)
    event_indices: list[int] = Field(min_length=1)


class RallyOutcome(Artifact):
    rally_index: int = Field(ge=1)
    serve_point: bool | None
    score_event_index: int | None
    deciding_event_indices: list[int]
    serving_side: Literal["left", "right", "near", "far"] | None
    serving_side_from: Literal["serve", "previous_winner"] | None


class Result(Artifact):
    job_id: str
    user_id: str
    match_id: str
    video_r2_key: str
    total_duration: float = Field(gt=0)
    rallies: list[Rally]
    action_events: list[Event]
    attacks: list[Attack]
    rally_outcomes: list[RallyOutcome]
    partial: bool = False

    @model_validator(mode="after")
    def unique_rallies(self):
        if len({r.index for r in self.rallies}) != len(self.rallies):
            raise ValueError("Duplicate rally indices")
        ordered = sorted(self.rallies, key=lambda r: r.start)
        if any(a.end > b.start for a, b in zip(ordered, ordered[1:])):
            raise ValueError(
                "Overlapping rallies are not supported by the App projection"
            )
        if any(r.end > self.total_duration + 0.1 for r in ordered):
            raise ValueError("Rally exceeds video duration")
        if any(e.time > self.total_duration + 0.1 for e in self.action_events):
            raise ValueError("Event exceeds video duration")
        positions = [i for a in self.attacks for i in a.event_indices] + [
            i
            for o in self.rally_outcomes
            for i in [*o.deciding_event_indices, o.score_event_index]
            if i is not None
        ]
        if any(not 0 <= i < len(self.action_events) for i in positions):
            raise ValueError("Rule output points past action_events")
        return self


class Roster(Artifact):
    """One person on a roster: ``id`` is the identity every pairing names;
    the jersey is optional and only what is printed on the shirt."""

    id: int = Field(ge=0)
    jersey: int | None = Field(default=None, ge=0, le=999)
    name: str
    position: str
    hue: int


def check_roster(roster: list[Roster]) -> None:
    """Ids are unique, and so are the jerseys that are set."""
    if len({r.id for r in roster}) != len(roster):
        raise ValueError("Duplicate roster ids")
    jerseys = [r.jersey for r in roster if r.jersey is not None]
    if len(set(jerseys)) != len(jerseys):
        raise ValueError("Duplicate roster jerseys")


class ClipCorrection(Artifact):
    key: str
    loss_reason: str | None = None
    removed: bool
    tag_ids: list[str]
    trim_start: float | None = Field(default=None, ge=0)
    trim_end: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def trim_range(self):
        if (self.trim_start is None) != (self.trim_end is None):
            raise ValueError("A trim needs both boundaries")
        if (
            self.trim_start is not None
            and self.trim_end is not None
            and self.trim_end <= self.trim_start
        ):
            raise ValueError("Trim end must be after start")
        return self


class IdentificationCorrection(Artifact):
    result_id: str | None = None
    unit_roster: dict[str, int]
    # None is the user's "nobody" mark on a touch, outranking its unit.
    event_overrides: dict[str, int | None]
    removed_units: list[str]
    # The user's statements the App groups players under: unit pairs that are
    # one person (merges) and two people (taken apart).
    linked_units: list[tuple[str, str]] | None = None
    apart_units: list[tuple[str, str]] | None = None


CORRECTIONS_VERSION = "8.0"


class TeamSides(Artifact):
    """Where the user's team stood: its side at the first rally, and the
    rallies (timeline index) that start after each change of ends."""

    start: Side
    switches: list[int]


class MatchSets(Artifact):
    """The user's set marks (rally indices); ``sets.assign`` reads them."""

    starts: list[int]
    ends: list[int]


class Corrections(Artifact):
    schema_version: Literal["8.0"]
    match_id: str
    updated_at: str
    roster: list[Roster]
    actions: list[ClipCorrection]
    scores: list[ClipCorrection]
    deleted_rally_indices: list[int]
    # Rally index (as a JSON object key) → the court side the user says won.
    rally_winner_overrides: dict[int, Side]
    player_identification: IdentificationCorrection | None = None
    team_sides: TeamSides | None = None
    sets: MatchSets | None = None

    @model_validator(mode="after")
    def unique_keys(self):
        for values in (self.actions, self.scores):
            if len({c.key for c in values}) != len(values):
                raise ValueError("Duplicate correction keys")
        check_roster(self.roster)
        return self


class Unit(Artifact):
    key: str
    events: list[str]


# The App reads all three: 8 carries the unit vectors it groups players from
# (reid-tracklet-ss-20261206); 7's vectors came from the old ReID weights and
# 6 predates vectors, so the App groups neither (their appearances and the
# names given them stay). Drop 6 and 7 with the App's once none is left.
IDENTIFICATION_VERSIONS = (6, 7, 8)


class Identification(Artifact):
    version: Literal[6, 7, 8]
    job_id: str
    user_id: str
    match_id: str
    units: list[Unit]


class Deciding(Artifact):
    """The touch that decided a point: an action event, and whether it won
    or lost the point for its side."""

    event_id: str
    effect: Literal["won", "lost"]


class RuleStat(Artifact):
    """A touch's line on the stat sheet (``loss_rule.touch_stats``)."""

    event_id: str
    stat: str


class RulePoint(Artifact):
    rally_index: int = Field(ge=1)
    winner: Side | None
    loss_reason: str | None
    deciding: Deciding | None = None
    stats: list[RuleStat] = []


RULE_VERSION = 1
#: The court job's action fix (``yp_video.court.positions.ActionFix``) the
#: App reads (``ActionFix``): only this version.
ACTION_FIX_VERSION = 1


class LossRule(Artifact):
    """The loss rule's blob (``yp_video.court.loss_rule``), as the App reads
    it (``LossRuleResult``): only ``RULE_VERSION``."""

    version: Literal[1]
    points: list[RulePoint]


class LibraryRally(Rally):
    id: str
    match_id: str
    deleted_at: int | None = None


class Bundle(StrictModel):
    result: Result
    corrections: Corrections | None = None
    identification: Identification | None = None
    # The loss rule's result the App applies: winners, reasons, deciding
    # touches. None = the match has none.
    rule: LossRule | None = None
    # The current per-match rows from the library /sync response. These own
    # App UUIDs and freely trimmed rally bounds, which corrections omits.
    library_rallies: list[LibraryRally] | None = None
    # A filed match's players resolve against its folder's shared roster; only
    # a loose match's corrections carry the roster it uses. None = loose.
    folder_roster: list[Roster] | None = None

    @property
    def rally_ids(self) -> dict[int, str]:
        return {r.index: r.id for r in self.library_rallies or []}

    @property
    def roster(self) -> list[Roster]:
        """The roster the App resolves this match's players against."""
        if self.folder_roster is not None:
            return self.folder_roster
        return self.corrections.roster if self.corrections else []

    @model_validator(mode="after")
    def same_match(self):
        if self.folder_roster is not None:
            check_roster(self.folder_roster)
        if (
            self.corrections
            and self.corrections.match_id.lower() != self.result.match_id.lower()
        ):
            raise ValueError("Corrections belong to a different match")
        if self.identification and (
            self.identification.match_id.lower() != self.result.match_id.lower()
            or self.identification.user_id != self.result.user_id
        ):
            raise ValueError("Identification belongs to a different match/user")
        from uuid import UUID

        library = self.library_rallies or []
        if len({r.index for r in library}) != len(library):
            raise ValueError("Duplicate library rally indices")
        if any(r.match_id.lower() != self.result.match_id.lower() for r in library):
            raise ValueError("Library rallies belong to a different match")
        if {r.index for r in library} - {r.index for r in self.result.rallies}:
            raise ValueError(
                "Library contains rallies absent from this analysis version"
            )
        for r in library:
            r.id = str(UUID(r.id)).upper()
            if r.end > self.result.total_duration + 0.1:
                raise ValueError("Library rally exceeds video duration")
        if len({r.id for r in library}) != len(library):
            raise ValueError("Duplicate rally UUIDs")
        return self


Window = Literal["full_play", "to_next", "whole_rally"]
