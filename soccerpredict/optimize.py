"""Expectation-maximizing pickers, one per independent scoring block.

The betting system's rules make every block independent (you may contradict yourself
freely), so total expected points is the *sum* of per-block expectations and each
block can be maximized on its own:

* stage / winner / 2nd / 3rd bets  -> pick the top-k teams by marginal probability
  (:func:`top_k_picks`); this is what the old notebooks did and is optimal because
  points are linear in the number of correct teams.
* group standings (5 pts per correctly placed team) -> an assignment problem,
  solved exactly with the Hungarian algorithm (:func:`optimal_group_standings`).
* exact group-match score (6 pts outcome + 8 pts exact) -> pick the scoreline
  maximizing ``6*P(outcome)+8*P(score)`` (:func:`optimal_scoreline`).
* bonus questions -> the most-likely or expected value of a simulated quantity.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import model


# ----------------------------------------------------------------- stage bets
def top_k_picks(probas: dict, k: int) -> list:
    """The ``k`` teams with the highest probability, best-first."""
    return [t for t, _ in sorted(probas.items(), key=lambda kv: -kv[1])[:k]]


def expected_points_topk(probas: dict, k: int, pts_per_team: float) -> float:
    """Expected points from the top-``k`` pick of a stage bet."""
    top = sorted(probas.values(), reverse=True)[:k]
    return pts_per_team * float(sum(top))


# ----------------------------------------------------------------- group standings
def optimal_group_standings(prob_matrix: np.ndarray, teams: list) -> list:
    """Assign the four teams to positions 1-4 to maximize expected correct slots.

    ``prob_matrix[t, p]`` is P(team ``t`` finishes in position ``p``). Returns the
    teams ordered by predicted finishing position (index 0 = predicted 1st).
    """
    # maximize sum of probabilities  ==  minimize sum of -probabilities
    rows, cols = linear_sum_assignment(-prob_matrix)
    pos_to_team = {int(p): teams[int(t)] for t, p in zip(rows, cols)}
    return [pos_to_team[p] for p in range(len(teams))]


def expected_points_standings(prob_matrix: np.ndarray, pts_per_team: float = 5.0) -> float:
    rows, cols = linear_sum_assignment(-prob_matrix)
    return pts_per_team * float(prob_matrix[rows, cols].sum())


# ----------------------------------------------------------------- exact scores
def optimal_scoreline(dist: np.ndarray, win_pts: float = 6.0,
                      exact_pts: float = 8.0):
    """Best scoreline to predict for a group match.

    Returns ``((goals1, goals2), expected_points)`` maximizing
    ``win_pts*P(predicted outcome) + exact_pts*P(exact score)``.
    """
    p1, pdraw, p2 = model.outcome_probs(dist)
    size_r, size_c = dist.shape
    i = np.arange(size_r)[:, None]
    j = np.arange(size_c)[None, :]
    outcome_p = np.where(i > j, p1, np.where(j > i, p2, pdraw))
    value = win_pts * outcome_p + exact_pts * dist
    flat = int(np.argmax(value))
    g1, g2 = divmod(flat, size_c)
    return (g1, g2), float(value[g1, g2])


# ----------------------------------------------------------------- bonus questions
def argmax_distribution(dist: np.ndarray) -> int:
    """Most likely integer value of a distribution given as counts/probabilities."""
    return int(np.argmax(dist))


def expected_value(dist: np.ndarray) -> float:
    """Mean of a distribution over non-negative integers 0,1,2,..."""
    dist = np.asarray(dist, dtype=float)
    return float((np.arange(len(dist)) * dist).sum() / dist.sum())
