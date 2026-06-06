"""Elo -> bivariate-Poisson (Dixon-Coles) scoreline model.

This is the replacement for the old kickoff.ai inputs. Instead of hand-entered
1X2 probabilities and opaque "kickscores", every match is derived from the two
teams' Elo ratings (e.g. from eloratings.net):

    Elo ratings --> expected goals (mu1, mu2) --> scoreline distribution

A single, self-consistent scoreline distribution yields everything the bet
sheet needs: 1X2 outcomes (group bet), exact scorelines (the +8 pts bet), and
goal totals (the goal-based bonus questions).

Conventions
-----------
* ``elo1``/``mu1`` always refer to *team 1* (the "home"/first-listed team).
* ``home_adv`` is an Elo bonus added to team 1 (use ~80-100 for a genuine host
  match, 0 for the neutral venues that make up most of a World Cup).
* A scoreline distribution is a 2-D numpy array ``dist`` where ``dist[i, j]`` is
  the probability of the exact result team1 ``i`` - ``j`` team2.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

# --- Tunable model parameters -------------------------------------------------
# These are deliberately exposed as module defaults so they can be calibrated
# (e.g. against bookmaker 1X2 odds) without touching call sites.

#: Average total goals in a match between evenly matched teams.
DEFAULT_MU_TOTAL = 2.6
#: Elo points corresponding to one goal of expected supremacy.
#: A 280-point Elo edge therefore maps to ~1 extra expected goal.
DEFAULT_ELO_PER_GOAL = 280.0
#: Dixon-Coles low-score dependence parameter. Negative inflates draws/low
#: scores, matching the empirical excess of 0-0 / 1-1 results.
DEFAULT_RHO = -0.05
#: Truncation of the (otherwise infinite) Poisson score grid.
DEFAULT_MAX_GOALS = 12


# --- Elo -> probabilities / goals ---------------------------------------------
def win_expectancy(elo1: float, elo2: float, home_adv: float = 0.0) -> float:
    """Classic Elo win expectancy of team 1 (a draw counts as half a win).

    Returns a value in (0, 1); equal ratings give exactly 0.5.
    """
    dr = (elo1 + home_adv) - elo2
    return 1.0 / (1.0 + 10.0 ** (-dr / 400.0))


def expected_goals(
    elo1: float,
    elo2: float,
    home_adv: float = 0.0,
    mu_total: float = DEFAULT_MU_TOTAL,
    elo_per_goal: float = DEFAULT_ELO_PER_GOAL,
) -> tuple[float, float]:
    """Map an Elo matchup to Poisson goal means ``(mu1, mu2)``.

    The total expected goals is held at ``mu_total`` and split according to a
    supremacy proportional to the (home-adjusted) Elo difference. Means are
    floored at a small positive value so no team is ever a literal zero threat.
    """
    dr = (elo1 + home_adv) - elo2
    supremacy = dr / elo_per_goal
    mu1 = max(0.05, (mu_total + supremacy) / 2.0)
    mu2 = max(0.05, (mu_total - supremacy) / 2.0)
    return mu1, mu2


# --- Scoreline distribution ---------------------------------------------------
def _dixon_coles_tau(mu1: float, mu2: float, rho: float, size: int) -> np.ndarray:
    """The Dixon-Coles low-score correction matrix (1 everywhere except the
    four cells where both teams score 0 or 1 goal)."""
    tau = np.ones((size, size))
    tau[0, 0] = 1.0 - mu1 * mu2 * rho
    tau[0, 1] = 1.0 + mu1 * rho
    tau[1, 0] = 1.0 + mu2 * rho
    tau[1, 1] = 1.0 - rho
    return tau


def scoreline_dist(
    mu1: float,
    mu2: float,
    max_goals: int = DEFAULT_MAX_GOALS,
    rho: float = DEFAULT_RHO,
) -> np.ndarray:
    """Distribution over exact scorelines for goal means ``mu1``/``mu2``.

    Independent Poisson marginals with a Dixon-Coles correction on the four
    low-score cells, truncated to ``max_goals`` and renormalized to sum to 1.
    """
    goals = np.arange(max_goals + 1)
    p1 = poisson.pmf(goals, mu1)
    p2 = poisson.pmf(goals, mu2)
    dist = np.outer(p1, p2)
    dist *= _dixon_coles_tau(mu1, mu2, rho, max_goals + 1)
    dist = np.clip(dist, 0.0, None)  # tau can dip negative for extreme rho
    return dist / dist.sum()


def match_scoreline_dist(
    elo1: float,
    elo2: float,
    home_adv: float = 0.0,
    *,
    mu_total: float = DEFAULT_MU_TOTAL,
    elo_per_goal: float = DEFAULT_ELO_PER_GOAL,
    max_goals: int = DEFAULT_MAX_GOALS,
    rho: float = DEFAULT_RHO,
) -> np.ndarray:
    """Convenience: Elo ratings straight to a scoreline distribution."""
    mu1, mu2 = expected_goals(elo1, elo2, home_adv, mu_total, elo_per_goal)
    return scoreline_dist(mu1, mu2, max_goals=max_goals, rho=rho)


# --- Derived quantities -------------------------------------------------------
def outcome_probs(dist: np.ndarray) -> tuple[float, float, float]:
    """Reduce a scoreline distribution to ``(p_team1_win, p_draw, p_team2_win)``."""
    p_draw = float(np.trace(dist))
    p1 = float(np.tril(dist, k=-1).sum())  # team1 goals > team2 goals
    p2 = float(np.triu(dist, k=1).sum())
    return p1, p_draw, p2


def total_goals_dist(dist: np.ndarray) -> np.ndarray:
    """Marginal distribution of the total number of goals in the match."""
    size = dist.shape[0]
    out = np.zeros(2 * size - 1)
    for total in range(len(out)):
        # sum the anti-diagonal i + j == total
        i = np.arange(max(0, total - size + 1), min(total, size - 1) + 1)
        j = total - i
        out[total] = dist[i, j].sum()
    return out


def knockout_advance_prob(
    elo1: float,
    elo2: float,
    home_adv: float = 0.0,
    **dist_kwargs,
) -> float:
    """Probability team 1 advances from a knockout tie (no draws allowed).

    Regular-time wins count directly; the regular-time draw mass is split by the
    teams' Elo win expectancy, a simple proxy for extra-time / penalties.
    """
    dist = match_scoreline_dist(elo1, elo2, home_adv, **dist_kwargs)
    p1, p_draw, _ = outcome_probs(dist)
    tiebreak = win_expectancy(elo1, elo2, home_adv)
    return p1 + p_draw * tiebreak


# --- Sampling -----------------------------------------------------------------
def sample_from_dist(dist: np.ndarray, rng: np.random.Generator, size=None):
    """Sample exact scoreline(s) from ``dist``.

    Returns ``(g1, g2)`` as Python ints when ``size`` is None, otherwise as two
    numpy arrays of shape ``(size,)``.
    """
    size_cols = dist.shape[1]
    flat = dist.ravel()
    flat = flat / flat.sum()
    idx = rng.choice(flat.size, size=size, p=flat)
    g1, g2 = np.divmod(idx, size_cols)
    if size is None:
        return int(g1), int(g2)
    return g1, g2
