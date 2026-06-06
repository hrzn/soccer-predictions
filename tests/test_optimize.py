"""Tests for the expectation-maximizing bet pickers."""

import numpy as np
import pytest

from soccerpredict import optimize, model


# ----------------------------------------------------------------- top-k
def test_top_k_picks_highest_probability_teams():
    probas = {"a": 0.1, "b": 0.9, "c": 0.5, "d": 0.4}
    assert optimize.top_k_picks(probas, 2) == ["b", "c"]


def test_top_k_picks_returns_all_when_k_exceeds():
    probas = {"a": 0.1, "b": 0.2}
    assert set(optimize.top_k_picks(probas, 5)) == {"a", "b"}


# ----------------------------------------------------------------- standings
def test_group_standings_identity_matrix():
    teams = ["t0", "t1", "t2", "t3"]
    mat = np.eye(4) * 0.7 + 0.1  # team i clearly best at position i
    order = optimize.optimal_group_standings(mat, teams)
    assert order == teams  # position 1..4 -> t0..t3


def test_group_standings_resolves_conflicts_optimally():
    teams = ["t0", "t1", "t2", "t3"]
    mat = np.array([
        [0.9, 0.1, 0.0, 0.0],
        [0.8, 0.2, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.5, 0.5],
    ])
    order = optimize.optimal_group_standings(mat, teams)
    # Both want position 1; the assignment must keep t0 at 1 and push t1 to 2.
    assert order[0] == "t0"
    assert order[1] == "t1"
    assert sorted(order) == teams  # valid permutation


def test_group_standings_returns_permutation_for_random_matrix():
    rng = np.random.default_rng(0)
    teams = list("WXYZ")
    mat = rng.random((4, 4))
    order = optimize.optimal_group_standings(mat, teams)
    assert sorted(order) == sorted(teams)


# ----------------------------------------------------------------- scoreline
def test_optimal_scoreline_maximizes_combined_value():
    dist = model.match_scoreline_dist(1800, 1500)
    (g1, g2), ev = optimize.optimal_scoreline(dist, win_pts=6, exact_pts=8)
    # brute-force the true maximizer and compare expected values
    p1, pdraw, p2 = model.outcome_probs(dist)
    best_ev = -1.0
    for i in range(dist.shape[0]):
        for j in range(dist.shape[1]):
            outcome_p = p1 if i > j else (p2 if j > i else pdraw)
            cand = 6 * outcome_p + 8 * dist[i, j]
            best_ev = max(best_ev, cand)
    assert ev == pytest.approx(best_ev)
    # the returned score must itself achieve that EV
    outcome_p = p1 if g1 > g2 else (p2 if g2 > g1 else pdraw)
    assert 6 * outcome_p + 8 * dist[g1, g2] == pytest.approx(ev)


def test_optimal_scoreline_favors_favorite_winning():
    dist = model.match_scoreline_dist(2100, 1400)  # huge favorite (team 1)
    (g1, g2), _ = optimize.optimal_scoreline(dist)
    assert g1 > g2  # predicting the favorite to win


# ----------------------------------------------------------------- distributions
def test_argmax_distribution():
    d = np.array([0.1, 0.2, 0.5, 0.2])
    assert optimize.argmax_distribution(d) == 2


def test_expected_value_of_distribution():
    d = np.array([0.0, 0.5, 0.5])  # values 0,1,2
    assert optimize.expected_value(d) == pytest.approx(1.5)
