"""Invariant tests for the Monte-Carlo simulation."""

import numpy as np
import pytest

from soccerpredict import simulate, tournament as T


def make_spec(seed=0):
    """A synthetic but structurally valid 48-team World Cup.

    Teams are named ``A1``..``L4``; the first team of each group is given a
    clearly higher Elo so we can assert strength-related monotonicity.
    """
    rng = np.random.default_rng(seed)
    names, elos, continents, groups = {}, {}, {}, {}
    europe = set("ABCD")  # pretend groups A-D are European for the continent test
    for g in T.GROUP_LABELS:
        members = []
        for i in range(1, 5):
            code = f"{g}{i}"
            members.append(code)
            names[code] = code
            # team 1 strong (~1900), descending to team 4 (~1500) + noise
            elos[code] = 1950 - (i - 1) * 130 + rng.normal(0, 20)
            continents[code] = "Europe" if g in europe else "Other"
        groups[g] = members
    return T.TournamentSpec(names=names, elos=elos, groups=groups, continents=continents)


@pytest.fixture(scope="module")
def sim():
    return simulate.simulate(make_spec(), nr_runs=4000, seed=1)


# ----------------------------------------------------------------- conservation
def test_stage_membership_counts_are_conserved(sim):
    n = sim.nr_runs
    assert sum(sim.stage_counts["r32"].values()) == 32 * n
    assert sum(sim.stage_counts["r16"].values()) == 16 * n
    assert sum(sim.stage_counts["quarter"].values()) == 8 * n
    assert sum(sim.stage_counts["semi"].values()) == 4 * n
    assert sum(sim.stage_counts["final"].values()) == 2 * n
    assert sum(sim.stage_counts["winner"].values()) == n
    assert sum(sim.stage_counts["second"].values()) == n
    assert sum(sim.stage_counts["third"].values()) == n


def test_group_position_counts_are_conserved(sim):
    n = sim.nr_runs
    for g in T.GROUP_LABELS:
        mat = sim.position_counts[g]  # shape (4 teams, 4 positions)
        assert mat.shape == (4, 4)
        assert mat.sum() == 4 * n  # every team in exactly one position each run
        assert (mat.sum(axis=1) == n).all()  # each team: one position per run
        assert (mat.sum(axis=0) == n).all()  # each position: one team per run


def test_probabilities_helper_sums_to_one_per_category(sim):
    probas = sim.stage_probabilities()
    assert sum(probas["winner"].values()) == pytest.approx(1.0)
    assert sum(probas["semi"].values()) == pytest.approx(4.0, abs=1e-6)


# ----------------------------------------------------------------- monotonicity
def test_stronger_teams_win_more_often(sim):
    win = sim.stage_probabilities()["winner"]
    # The group-A top seed should be far likelier champion than a 4th seed.
    assert win.get("A1", 0) > win.get("A4", 0)


def test_stronger_team_scores_more_goals_on_average(sim):
    gf = sim.mean_goals_for()
    assert gf["A1"] > gf["A4"]


# ----------------------------------------------------------------- determinism
def test_same_seed_reproduces_results():
    a = simulate.simulate(make_spec(), nr_runs=1500, seed=7)
    b = simulate.simulate(make_spec(), nr_runs=1500, seed=7)
    assert a.stage_counts["winner"] == b.stage_counts["winner"]


# ----------------------------------------------------------------- observed
def test_observed_group_scores_force_a_deterministic_group_winner():
    spec = make_spec()
    # Force every match of group A so that A4 wins all and tops the group.
    a1, a2, a3, a4 = spec.groups["A"]
    observed = simulate.Observed(group_scores={
        (a4, a1): (1, 0), (a4, a2): (1, 0), (a4, a3): (1, 0),
        (a1, a2): (0, 0), (a1, a3): (0, 0), (a2, a3): (0, 0),
    })
    sim = simulate.simulate(spec, nr_runs=500, seed=3, observed=observed)
    # A4 has 9 pts and is the unique winner in every run.
    assert sim.position_counts["A"][spec.groups["A"].index(a4), 0] == sim.nr_runs


# ----------------------------------------------------------------- aggregates
def test_tournament_aggregates_are_present_and_sane(sim):
    agg = sim.aggregates
    # average goals per group match is a plausible football number
    assert 1.5 < agg["avg_goals_group"] < 4.0
    # mean number of 0-0 group games is non-negative and below total games
    assert 0 <= agg["mean_group_nil_nil"] < 72
    # European semifinalists averaged over runs is within [0, 4]
    assert 0 <= agg["mean_european_semifinalists"] <= 4
