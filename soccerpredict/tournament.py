"""Tournament structure: group ranking, best-thirds, and the knockout bracket.

This module holds the *mechanism* (generic enough for any cup format) plus the
*data* for the 48-team 2026 World Cup bracket (constants prefixed ``WC2026_``).

A scoreline-producing callable is supplied by the simulation layer; everything
here works on concrete integer goals, which makes it fully deterministic and
unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

GROUP_LABELS = list("ABCDEFGHIJKL")


@dataclass
class TournamentSpec:
    """Everything needed to simulate one tournament.

    ``groups`` maps each of the twelve labels 'A'..'L' to its four team codes.
    ``home_adv`` gives an Elo bonus a (host) team carries in every group match;
    the net advantage in a match is ``home_adv[t1] - home_adv[t2]``.
    """

    names: dict[str, str]
    elos: dict[str, float]
    groups: dict[str, list[str]]
    continents: dict[str, str] = field(default_factory=dict)
    home_adv: dict[str, float] = field(default_factory=dict)

    @property
    def teams(self) -> list[str]:
        return [t for g in GROUP_LABELS for t in self.groups[g]]

    def group_fixtures(self, group: str):
        """The six round-robin pairs of a group, with each pair's net home
        advantage for the first-listed team."""
        teams = self.groups[group]
        out = []
        for t1, t2 in combinations(teams, 2):
            net = self.home_adv.get(t1, 0.0) - self.home_adv.get(t2, 0.0)
            out.append((t1, t2, net))
        return out


# ----------------------------------------------------------------- group stage
@dataclass(frozen=True)
class Standing:
    """A team's record within its group."""

    team: str
    points: int
    gf: int
    ga: int

    @property
    def gd(self) -> int:
        return self.gf - self.ga


def group_table(teams, results) -> dict[str, Standing]:
    """Build the group table from played results.

    ``results`` is an iterable of ``(team1, team2, goals1, goals2)`` tuples.
    Returns a mapping ``team -> Standing``.
    """
    pts = {t: 0 for t in teams}
    gf = {t: 0 for t in teams}
    ga = {t: 0 for t in teams}
    for t1, t2, g1, g2 in results:
        gf[t1] += g1
        ga[t1] += g2
        gf[t2] += g2
        ga[t2] += g1
        if g1 > g2:
            pts[t1] += 3
        elif g2 > g1:
            pts[t2] += 3
        else:
            pts[t1] += 1
            pts[t2] += 1
    return {t: Standing(t, pts[t], gf[t], ga[t]) for t in teams}


def _sort_key(standing: Standing):
    """FIFA-style ordering proxy: points, then goal difference, then goals for.

    (Full head-to-head tiebreakers are omitted; over a Monte-Carlo this proxy is
    a faithful approximation, with genuine ties broken randomly by the caller.)
    """
    return (standing.points, standing.gd, standing.gf)


def rank_standings(standings, rng: np.random.Generator | None = None) -> list[str]:
    """Order ``Standing`` objects best-first, breaking exact ties at random
    (or stably by team name when no rng is given)."""
    def key(s):
        jitter = rng.random() if rng is not None else 0.0
        # Stable fallback uses team name so tests are deterministic.
        return (*_sort_key(s), jitter, s.team if rng is None else 0)

    return [s.team for s in sorted(standings, key=key, reverse=True)]


def rank_group(teams, results, rng: np.random.Generator | None = None) -> list[str]:
    """Return the four teams of a group ordered from 1st to 4th."""
    table = group_table(teams, results)
    return rank_standings(table.values(), rng=rng)


def select_best_thirds(thirds: dict[str, Standing], n: int = 8,
                       rng: np.random.Generator | None = None) -> list[str]:
    """Pick the ``n`` best third-placed groups, ranked across all groups.

    ``thirds`` maps a group label to that group's 3rd-placed ``Standing``.
    Returns the list of *group labels* whose third-placed team qualifies,
    best-first.
    """
    ordered_teams = rank_standings(thirds.values(), rng=rng)
    team_to_group = {s.team: g for g, s in thirds.items()}
    return [team_to_group[t] for t in ordered_teams[:n]]


# ----------------------------------------------------------------- WC2026 data
# Round of 32 (matches 73-88). Slots: ('W', group) winner, ('R', group)
# runner-up, ('3', match_id) a best third assigned to this match's slot.
WC2026_R32 = {
    73: (("R", "A"), ("R", "B")),
    74: (("W", "E"), ("3", 74)),
    75: (("W", "F"), ("R", "C")),
    76: (("W", "C"), ("R", "F")),
    77: (("W", "I"), ("3", 77)),
    78: (("R", "E"), ("R", "I")),
    79: (("W", "A"), ("3", 79)),
    80: (("W", "L"), ("3", 80)),
    81: (("W", "D"), ("3", 81)),
    82: (("W", "G"), ("3", 82)),
    83: (("R", "K"), ("R", "L")),
    84: (("W", "H"), ("R", "J")),
    85: (("W", "B"), ("3", 85)),
    86: (("W", "J"), ("R", "H")),
    87: (("W", "K"), ("3", 87)),
    88: (("R", "D"), ("R", "G")),
}

# The eight third-place slots and the set of groups each may draw from.
WC2026_THIRD_SLOTS = {
    74: frozenset("ABCDF"),
    77: frozenset("CDFGH"),
    79: frozenset("CEFHI"),
    80: frozenset("EHIJK"),
    81: frozenset("BEFIJ"),
    82: frozenset("AEHIJ"),
    85: frozenset("EFGIJ"),
    87: frozenset("DEIJL"),
}

# Round of 16 through final/third-place: each feeds from ('w', match) winner
# or ('l', match) loser of an earlier match.
WC2026_LATER = {
    89: (("w", 74), ("w", 77)),
    90: (("w", 73), ("w", 75)),
    91: (("w", 76), ("w", 78)),
    92: (("w", 79), ("w", 80)),
    93: (("w", 83), ("w", 84)),
    94: (("w", 81), ("w", 82)),
    95: (("w", 86), ("w", 88)),
    96: (("w", 85), ("w", 87)),
    97: (("w", 89), ("w", 90)),
    98: (("w", 93), ("w", 94)),
    99: (("w", 91), ("w", 92)),
    100: (("w", 95), ("w", 96)),
    101: (("w", 97), ("w", 98)),
    102: (("w", 99), ("w", 100)),
    103: (("l", 101), ("l", 102)),  # third-place play-off
    104: (("w", 101), ("w", 102)),  # final
}

WC2026_FINAL = 104
WC2026_THIRD_PLACE = 103

# Match ids grouped by the *stage* a team reaches by appearing in them. Used by
# the simulation to credit "reached round of N" to both teams of each match.
WC2026_ROUND_MATCHES = {
    "r32": list(WC2026_R32.keys()),         # appearing => reached round of 32
    "r16": list(range(89, 97)),
    "quarter": list(range(97, 101)),
    "semi": list(range(101, 103)),          # 101, 102
    "final": [104],
}


def assign_thirds(qualified_groups, third_slots: dict[int, frozenset]) -> dict[int, str]:
    """Assign each qualified third-placed group to a Round-of-32 third slot.

    Solved as a bipartite matching honouring each slot's allowed-group set
    (the published FIFA constraint). When several valid assignments exist any
    one is returned deterministically; the precise official tie-break ordering
    among them is approximated, which only perturbs Round-of-16 pairings.
    """
    groups = list(qualified_groups)
    slots = list(third_slots.keys())
    if len(groups) != len(slots):
        raise ValueError("number of qualified thirds must equal number of slots")

    BIG = 1e6
    cost = np.empty((len(slots), len(groups)))
    for i, slot in enumerate(slots):
        allowed = third_slots[slot]
        for j, g in enumerate(groups):
            cost[i, j] = 0.0 if g in allowed else BIG
    rows, cols = linear_sum_assignment(cost)
    if cost[rows, cols].sum() >= BIG:
        raise ValueError(f"no valid third-place assignment for {qualified_groups}")
    return {slots[i]: groups[j] for i, j in zip(rows, cols)}


def wc2026_knockout_matches(group_ranks: dict[str, list[str]],
                            qualified_thirds) -> dict[int, tuple]:
    """Resolve the WC2026 bracket's group-stage slots to concrete teams.

    ``group_ranks`` maps each group to its ordered ``[1st, 2nd, 3rd, 4th]``.
    ``qualified_thirds`` is the set/list of group labels whose third qualifies.
    Returns a ``{match_id: (teamA_or_feed, teamB_or_feed)}`` dict ready for
    :func:`play_bracket` (later-round feeds are passed through unchanged).
    """
    assignment = assign_thirds(set(qualified_thirds), WC2026_THIRD_SLOTS)

    def resolve(slot):
        kind = slot[0]
        if kind == "W":
            return group_ranks[slot[1]][0]
        if kind == "R":
            return group_ranks[slot[1]][1]
        if kind == "3":
            group = assignment[slot[1]]
            return group_ranks[group][2]
        return slot  # ('w'/'l', match_id) feeds resolved later

    matches = {mid: (resolve(a), resolve(b)) for mid, (a, b) in WC2026_R32.items()}
    matches.update(WC2026_LATER)
    return matches


# ----------------------------------------------------------------- bracket engine
def play_bracket(matches: dict[int, tuple], resolver, play_fn) -> dict[int, dict]:
    """Play a single-elimination bracket.

    ``matches`` maps a match id to a pair of feeds; a feed is either resolvable
    by ``resolver`` (group-stage slots / concrete teams) or a progression token
    ``('w', other_id)`` / ``('l', other_id)``. ``play_fn(team1, team2)`` returns
    the winning team. Returns ``{match_id: {'winner': .., 'loser': ..}}``.
    """
    results: dict[int, dict] = {}

    def feed_team(feed):
        if isinstance(feed, tuple) and feed and feed[0] in ("w", "l"):
            src = results[feed[1]]
            return src["winner"] if feed[0] == "w" else src["loser"]
        return resolver(feed)

    def ready(feed):
        return not (isinstance(feed, tuple) and feed and feed[0] in ("w", "l")
                    and feed[1] not in results)

    pending = dict(matches)
    while pending:
        progressed = False
        for mid, (a, b) in list(pending.items()):
            if ready(a) and ready(b):
                t1, t2 = feed_team(a), feed_team(b)
                winner = play_fn(t1, t2)
                loser = t2 if winner == t1 else t1
                results[mid] = {"winner": winner, "loser": loser,
                                "team1": t1, "team2": t2}
                del pending[mid]
                progressed = True
        if not progressed:
            raise ValueError("bracket has unresolved dependencies (cycle?)")
    return results
