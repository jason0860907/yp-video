"""The App's 分析 → 摘要 numbers for one match: a port of ``MatchStats`` /
``MatchFindings`` over the projection's clips, without the parts that need a
court calibration (球路, 球速與高度 and the court findings).

Inputs are what the App reads: every surviving player touch
(outside rallies too), one score clip per point, and each rally's winner —
as a team once the user has said where theirs stood (``team_sides``), else
the camera-frame side.
"""

from collections import Counter
from typing import Literal, TypedDict

from yp_video.contracts.action import ACTION_LABELS_ORDERED, ACTOR_LABELS

from .models import Rally, TeamSides

#: The touches a player makes, in rally order — the App's TouchKind.filterable.
KINDS = [label for label in ACTION_LABELS_ORDERED if label in ACTOR_LABELS]
OPPOSITE = {"left": "right", "right": "left", "near": "far", "far": "near", "us": "them", "them": "us"}
# ``LossReason`` group order on the card: teams first, then sides.
SIDE_ORDER = ["us", "them", "left", "right", "near", "far"]
TITLE = {"us": "我方", "them": "對手", "left": "左", "right": "右", "near": "近", "far": "遠"}
MINIMUM_SAMPLE = 4


class Player(TypedDict):
    """A roster entry (``models.Roster``) as clips and stats name it."""

    id: int
    jersey: int | None
    name: str
    position: str
    hue: int


class TeamScore(TypedDict):
    us: int
    them: int


class Finding(TypedDict):
    """重點: only 失分最多 reads no court data."""

    kind: Literal["top_loss_reason"]
    #: "us" once the user said where their team stood, else None.
    team: Literal["us"] | None
    reason: str
    count: int
    total: int


class ProgressionPoint(TypedDict):
    """得分走勢: one side's running points after a rally (timeline position)."""

    rally: int
    side: str
    points: int


class PlayerLine(TypedDict):
    player: Player
    #: Touch kind (KINDS) -> count.
    touches: dict[str, int]
    #: Points the player's touch decided, as the loss rule judged them
    #: (決定得分 / 決定失分); only matches with a rule result count.
    won: int
    lost: int
    #: The player's touches on the stat sheet: line (TOUCH_STATS) -> count.
    stats: dict[str, int]


class LossReasonShare(TypedDict):
    reason: str
    count: int
    #: Rounded half up, as Foundation does.
    percent: int


class Losses(TypedDict):
    """失分原因 of one side: points with both a loser and a reason."""

    side: str
    total: int
    reasons: list[LossReasonShare]


class Stats(TypedDict):
    """The App's 分析 → 摘要 numbers."""

    rally_count: int
    in_rally_seconds: float
    team_sides: TeamSides | None
    team_score: TeamScore | None
    has_teams: bool
    findings: list[Finding]
    progression: list[ProgressionPoint]
    #: Most touches first.
    players: list[PlayerLine]
    losses: list[Losses]
    #: 對方失誤: the opponents' points lost by a touch of theirs, by its
    #: category; empty without teams.
    opponent_errors: dict[str, int]


#: The stat sheet's lines (``TouchStat``): category.outcome, as the loss rule
#: files touches (``yp_video.court.loss_rule.touch_stats``).
TOUCH_STATS = frozenset(
    f"{category}.{outcome}"
    for category, outcomes in {
        "serve": ("ace", "in", "error"),
        "receive": ("attack", "no_attack", "lost"),
        "attack": ("kill", "error", "blocked", "in"),
        "block": ("kill", "touch", "lost"),
        "dig": ("attack", "no_attack", "lost"),
        "free": ("attack", "no_attack", "lost"),
        "set": ("good", "bad", "lost"),
    }.items()
    for outcome in outcomes
)


def team(sides: TeamSides | None, side: str | None, rally_index: int) -> str | None:
    """``TeamSides.team(on:inRally:)``: us / them, nil off the start's axis."""
    if not sides or not side:
        return None
    switched = sum(1 for s in sides.switches if s <= rally_index) % 2
    ours = OPPOSITE[sides.start] if switched else sides.start
    return "us" if side == ours else "them" if side == OPPOSITE[ours] else None


def half_up(x: float) -> int:
    """Foundation's rounding for the loss-reason shares (not banker's)."""
    return int(x + 0.5)


def summary(
    rallies: list[Rally], preview: dict, sides: TeamSides | None, winner
) -> Stats:
    ordered = sorted(rallies, key=lambda r: (r.start, r.index))

    def point_side(rally: Rally) -> str | None:
        side = winner(rally)
        return team(sides, side, rally.index) or side

    # Touches and the points they decided, per rostered player.
    players: dict[int, dict] = {}

    def line(player: dict) -> dict:
        return players.setdefault(
            player["id"],
            {"player": player, "touches": dict.fromkeys(KINDS, 0), "won": 0, "lost": 0, "stats": {}},
        )

    for clip in preview["actions"]:
        if clip["kind"] in KINDS and clip["player"]:
            line(clip["player"])["touches"][clip["kind"]] += 1
            if clip["stat"]:
                stats = line(clip["player"])["stats"]
                stats[clip["stat"]] = stats.get(clip["stat"], 0) + 1

    rally_by_index = {r.index: r for r in rallies}
    points = []
    for clip in preview["scores"]:
        if clip["player"] and clip["deciding_effect"]:
            line(clip["player"])[clip["deciding_effect"]] += 1
        rally = rally_by_index.get(clip["rally_index"])
        won = winner(rally) if rally else None
        lost = OPPOSITE[won] if won else None
        points.append(
            {
                "losing": (team(sides, lost, rally.index) if rally else None) or lost,
                "losing_team": team(sides, lost, rally.index) if rally else None,
                "reason": clip["loss_reason"],
                "losing_stat": clip["losing_stat"],
            }
        )
    has_teams = any(p["losing_team"] for p in points)

    ranked = sorted(
        players.values(), key=lambda p: (-sum(p["touches"].values()), p["player"]["id"])
    )

    # 得分走勢: both sides of every axis a point went to, ordered by title.
    winners = [point_side(r) for r in ordered]
    running = {}
    for w in filter(None, winners):
        running[w] = running[OPPOSITE[w]] = 0
    order = sorted(running, key=lambda s: TITLE[s])
    progression = []
    for position, w in enumerate(winners, 1):
        if w:
            running[w] += 1
        progression.extend({"rally": position, "side": s, "points": running[s]} for s in order)

    # 失分原因: points with both a loser and a reason, grouped by who lost.
    losses = []
    for side in SIDE_ORDER:
        reasons = Counter(p["reason"] for p in points if p["losing"] == side and p["reason"])
        total = sum(reasons.values())
        if total:
            losses.append(
                {
                    "side": side,
                    "total": total,
                    "reasons": [
                        {"reason": code, "count": n, "percent": half_up(n / total * 100)}
                        for code, n in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))
                    ],
                }
            )

    # 重點: only 失分最多 reads no court data.
    findings = []
    lost = [p for p in points if p["reason"] and (not has_teams or p["losing_team"] == "us")]
    if lost:
        counts = Counter(p["reason"] for p in lost)
        code, top = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if top >= 2:
            findings.append(
                {"kind": "top_loss_reason", "team": "us" if has_teams else None,
                 "reason": code, "count": top, "total": len(lost)}
            )

    team_score = None
    if sides:
        won = Counter(team(sides, winner(r), r.index) for r in rallies)
        team_score = {"us": won["us"], "them": won["them"]}

    return {
        "rally_count": len(rallies),
        "in_rally_seconds": sum(max(0.0, r.end - r.start) for r in rallies),
        "team_sides": sides.model_dump() if sides else None,
        "team_score": team_score,
        "has_teams": has_teams,
        "findings": findings,
        "progression": progression,
        "players": ranked,
        "losses": losses,
        "opponent_errors": dict(
            Counter(
                p["losing_stat"].split(".")[0]
                for p in points
                if p["losing_team"] == "them" and p["losing_stat"]
            )
        ),
    }
