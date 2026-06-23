"""Vectorized Monte-Carlo simulation of the tournament.

The whole tournament is simulated for ``nr_runs`` parallel "universes" using
numpy arrays of shape ``(nr_runs,)`` rather than a Python loop over runs (the old
notebooks looped, which capped them at a slow ~500k runs). Each match's scoreline
is sampled from the :mod:`soccerpredict.model` distribution, so the same engine
produces stage-reach statistics, exact group positions, and per-team goal totals
(needed for the goal-based bonus questions) all at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import model
from . import tournament as T


# ----------------------------------------------------------------- observations
@dataclass
class Observed:
    """Already-played results to pin during simulation (drives in-tournament
    re-optimization as the real cup unfolds)."""

    #: {(team1, team2): (goals1, goals2)} for finished group matches (either order)
    group_scores: dict = field(default_factory=dict)
    #: {match_id: winning_team_code} for finished knockout matches
    knockout: dict = field(default_factory=dict)

    def lookup_group(self, t1, t2):
        if (t1, t2) in self.group_scores:
            return self.group_scores[(t1, t2)]
        if (t2, t1) in self.group_scores:
            g2, g1 = self.group_scores[(t2, t1)]
            return g1, g2
        return None


# ----------------------------------------------------------------- results
STAGES = ["r32", "r16", "quarter", "semi", "final", "winner", "second", "third"]


@dataclass
class SimResults:
    nr_runs: int
    teams: list[str]
    stage_counts: dict[str, dict[str, int]]
    position_counts: dict[str, np.ndarray]      # group -> (4 teams, 4 positions)
    _stage_membership: dict[str, np.ndarray]     # stage -> bool (n_teams, nr_runs)
    _goals_for: np.ndarray                        # (n_teams, nr_runs)
    _goals_against: np.ndarray                    # (n_teams, nr_runs)
    _group_scores_run: dict                       # (t1, t2) -> (g1, g2) int8 arrays, per run
    _group_order_run: dict                        # group -> (nr_runs, 4) global team idx by finish pos
    aggregates: dict[str, float]
    spec: T.TournamentSpec

    # --- probabilities ----------------------------------------------------
    def stage_probabilities(self) -> dict[str, dict[str, float]]:
        return {
            stage: {t: c / self.nr_runs for t, c in counts.items()}
            for stage, counts in self.stage_counts.items()
        }

    def group_position_probabilities(self) -> dict[str, np.ndarray]:
        """group -> (4 teams, 4 positions) probability matrix."""
        return {g: m / self.nr_runs for g, m in self.position_counts.items()}

    # --- goals ------------------------------------------------------------
    def _idx(self, team):
        return self.teams.index(team)

    def mean_goals_for(self) -> dict[str, float]:
        return {t: float(self._goals_for[i].mean()) for i, t in enumerate(self.teams)}

    def mean_goals_against(self) -> dict[str, float]:
        return {t: float(self._goals_against[i].mean()) for i, t in enumerate(self.teams)}

    def goals_for_distribution(self, team) -> np.ndarray:
        """Distribution over the team's total goals scored across the tournament."""
        counts = np.bincount(self._goals_for[self._idx(team)])
        return counts / counts.sum()

    def goals_against_distribution(self, team) -> np.ndarray:
        counts = np.bincount(self._goals_against[self._idx(team)])
        return counts / counts.sum()

    # --- arbitrary-prediction evaluation (for variance / distribution plots) --
    def points_distribution(self, prediction: dict, category_to_pts: dict) -> np.ndarray:
        """Per-run total points for a prediction.

        ``prediction`` maps a stage name to an iterable of predicted teams;
        ``category_to_pts`` maps a stage name to points per correct team.
        """
        pts = np.zeros(self.nr_runs, dtype=np.int32)
        for stage, teams in prediction.items():
            member = self._stage_membership[stage]
            for team in teams:
                pts += category_to_pts[stage] * member[self._idx(team)]
        return pts


# ----------------------------------------------------------------- the engine
def simulate(spec: T.TournamentSpec, nr_runs: int = 100_000, seed: int = 0,
             observed: Observed | None = None) -> SimResults:
    observed = observed or Observed()
    rng = np.random.default_rng(seed)
    n = nr_runs

    teams = spec.teams
    n_teams = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    elos = np.array([spec.elos[t] for t in teams], dtype=float)
    is_euro = np.array(
        [spec.continents.get(t, "") == "Europe" for t in teams], dtype=bool
    )

    K = model.DEFAULT_MAX_GOALS + 1
    _dist_cache: dict = {}

    def pair_dist(i, j, hadv):
        key = (i, j, round(hadv))
        d = _dist_cache.get(key)
        if d is None:
            d = model.match_scoreline_dist(elos[i], elos[j], float(hadv)).ravel()
            d = d / d.sum()
            _dist_cache[key] = d
        return d

    def sample_one_pair(i, j, hadv, count):
        flat = rng.choice(K * K, size=count, p=pair_dist(i, j, hadv))
        return flat // K, flat % K

    def sample_varying(iarr, jarr):
        """Sample scorelines for per-run team pairs (knockout, neutral venue)."""
        g1 = np.empty(n, dtype=np.int64)
        g2 = np.empty(n, dtype=np.int64)
        key = iarr.astype(np.int64) * n_teams + jarr
        for k in np.unique(key):
            mask = key == k
            s1, s2 = sample_one_pair(int(k // n_teams), int(k % n_teams), 0.0,
                                     int(mask.sum()))
            g1[mask], g2[mask] = s1, s2
        return g1, g2

    goals_for = np.zeros((n_teams, n), dtype=np.int32)
    goals_against = np.zeros((n_teams, n), dtype=np.int32)
    runs = np.arange(n)

    def credit_goals(team_idx_arr, gf, ga):
        np.add.at(goals_for, (team_idx_arr, runs), gf)
        np.add.at(goals_against, (team_idx_arr, runs), ga)

    # ---- group stage -----------------------------------------------------
    winners = {}      # group -> (n,) global team idx
    runners = {}
    third_team = np.empty((n, len(T.GROUP_LABELS)), dtype=np.int64)
    third_comp = np.empty((n, len(T.GROUP_LABELS)), dtype=float)
    position_counts = {}
    group_goal_total = np.zeros(n, dtype=np.int64)
    group_nil_nil = np.zeros(n, dtype=np.int64)
    group_goals_for = np.zeros((n_teams, n), dtype=np.int32)  # group stage only
    group_scores_run: dict = {}    # (t1, t2) -> (g1, g2) realized scoreline per run
    group_order_run: dict = {}     # group -> (n, 4) global team idx by finishing position

    for gi, g in enumerate(T.GROUP_LABELS):
        members = spec.groups[g]
        local = {t: k for k, t in enumerate(members)}
        gidx = np.array([idx[t] for t in members])
        points = np.zeros((n, 4), dtype=np.int64)
        gf_loc = np.zeros((n, 4), dtype=np.int64)
        ga_loc = np.zeros((n, 4), dtype=np.int64)

        for t1, t2, net in spec.group_fixtures(g):
            obs = observed.lookup_group(t1, t2)
            if obs is not None:
                s1 = np.full(n, obs[0], dtype=np.int64)
                s2 = np.full(n, obs[1], dtype=np.int64)
            else:
                s1, s2 = sample_one_pair(idx[t1], idx[t2], net, n)
            group_scores_run[(t1, t2)] = (s1.astype(np.int8), s2.astype(np.int8))
            l1, l2 = local[t1], local[t2]
            gf_loc[:, l1] += s1
            ga_loc[:, l1] += s2
            gf_loc[:, l2] += s2
            ga_loc[:, l2] += s1
            win1, win2, draw = s1 > s2, s2 > s1, s1 == s2
            points[:, l1] += 3 * win1 + draw
            points[:, l2] += 3 * win2 + draw
            credit_goals(np.full(n, idx[t1]), s1, s2)
            credit_goals(np.full(n, idx[t2]), s2, s1)
            group_goals_for[idx[t1]] += s1
            group_goals_for[idx[t2]] += s2
            group_goal_total += s1 + s2
            group_nil_nil += draw & (s1 == 0)

        gd_loc = gf_loc - ga_loc
        jitter = rng.random((n, 4))
        composite = points * 1e6 + gd_loc * 1e3 + gf_loc + jitter * 1e-3
        order = np.argsort(-composite, axis=1, kind="stable")  # finishing order
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.broadcast_to(np.arange(4), (n, 4)), axis=1)

        pc = np.zeros((4, 4), dtype=np.int64)
        for lt in range(4):
            pc[lt] = np.bincount(ranks[:, lt], minlength=4)
        position_counts[g] = pc

        group_order_run[g] = gidx[order].astype(np.int16)  # (n, 4): col p = team at finish pos p
        winners[g] = gidx[order[:, 0]]
        runners[g] = gidx[order[:, 1]]
        third_team[:, gi] = gidx[order[:, 2]]
        third_comp[:, gi] = np.take_along_axis(composite, order[:, 2:3], axis=1)[:, 0]

    # ---- best thirds & their slot assignment -----------------------------
    third_order = np.argsort(-third_comp, axis=1, kind="stable")
    qual_cols = third_order[:, :8]                       # (n, 8) group columns
    mask_bits = np.zeros(n, dtype=np.int64)
    np.add.at(mask_bits, runs, (1 << qual_cols.astype(np.int64)).sum(axis=1))

    third_slot_team = {mid: np.empty(n, dtype=np.int64) for mid in T.WC2026_THIRD_SLOTS}
    col_of_label = {lab: k for k, lab in enumerate(T.GROUP_LABELS)}
    for m in np.unique(mask_bits):
        sel = mask_bits == m
        groups_in = {T.GROUP_LABELS[b] for b in range(12) if (m >> b) & 1}
        assignment = T.assign_thirds(groups_in, T.WC2026_THIRD_SLOTS)
        for mid, lab in assignment.items():
            third_slot_team[mid][sel] = third_team[sel, col_of_label[lab]]

    # ---- knockout --------------------------------------------------------
    match_winner: dict[int, np.ndarray] = {}
    match_loser: dict[int, np.ndarray] = {}
    stage_membership = {s: np.zeros((n_teams, n), dtype=bool) for s in STAGES}

    def resolve_slot(slot):
        kind = slot[0]
        if kind == "W":
            return winners[slot[1]]
        if kind == "R":
            return runners[slot[1]]
        if kind == "3":
            return third_slot_team[slot[1]]
        if kind == "w":
            return match_winner[slot[1]]
        if kind == "l":
            return match_loser[slot[1]]
        raise ValueError(f"unknown slot {slot}")

    def play(mid, a_idx, b_idx):
        g1, g2 = sample_varying(a_idx, b_idx)
        credit_goals(a_idx, g1, g2)
        credit_goals(b_idx, g2, g1)
        we = 1.0 / (1.0 + 10.0 ** (-(elos[a_idx] - elos[b_idx]) / 400.0))
        a_wins = (g1 > g2) | ((g1 == g2) & (rng.random(n) < we))
        winner = np.where(a_wins, a_idx, b_idx)
        loser = np.where(a_wins, b_idx, a_idx)
        if mid in observed.knockout:
            w = idx[observed.knockout[mid]]
            forced_a = a_idx == w
            winner = np.where(forced_a, a_idx, b_idx)
            loser = np.where(forced_a, b_idx, a_idx)
        match_winner[mid] = winner
        match_loser[mid] = loser

    all_matches = {**T.WC2026_R32, **T.WC2026_LATER}
    for mid in sorted(all_matches):       # 73..104, dependencies precede
        a, b = all_matches[mid]
        play(mid, resolve_slot(a), resolve_slot(b))

    # ---- credit stage membership ----------------------------------------
    def mark(stage, team_idx_arr):
        stage_membership[stage][team_idx_arr, runs] = True

    for stage, mids in T.WC2026_ROUND_MATCHES.items():
        for mid in mids:
            a, b = all_matches[mid]
            mark(stage, resolve_slot(a))
            mark(stage, resolve_slot(b))
    mark("winner", match_winner[T.WC2026_FINAL])
    mark("second", match_loser[T.WC2026_FINAL])
    mark("third", match_winner[T.WC2026_THIRD_PLACE])

    stage_counts = {
        s: {teams[i]: int(stage_membership[s][i].sum()) for i in range(n_teams)
            if stage_membership[s][i].any()}
        for s in STAGES
    }

    # ---- tournament-wide aggregates -------------------------------------
    semi_euro = np.zeros(n, dtype=np.int64)
    for mid in T.WC2026_ROUND_MATCHES["semi"]:
        a, b = all_matches[mid]
        semi_euro += is_euro[resolve_slot(a)] + is_euro[resolve_slot(b)]
    teams_zero_group = (group_goals_for == 0).sum(axis=0)

    aggregates = {
        "avg_goals_group": float(group_goal_total.mean() / 72.0),
        "mean_group_nil_nil": float(group_nil_nil.mean()),
        "mean_european_semifinalists": float(semi_euro.mean()),
        "mean_teams_zero_goals_group": float(teams_zero_group.mean()),
    }

    return SimResults(
        nr_runs=n,
        teams=teams,
        stage_counts=stage_counts,
        position_counts=position_counts,
        _stage_membership=stage_membership,
        _goals_for=goals_for,
        _goals_against=goals_against,
        _group_scores_run=group_scores_run,
        _group_order_run=group_order_run,
        aggregates=aggregates,
        spec=spec,
    )
