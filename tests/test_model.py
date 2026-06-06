"""Tests for the Elo -> bivariate-Poisson (Dixon-Coles) scoreline model."""

import numpy as np
import pytest

from soccerpredict import model


# ---------------------------------------------------------------- win_expectancy
def test_win_expectancy_equal_teams_is_half():
    assert model.win_expectancy(1500, 1500) == pytest.approx(0.5)


def test_win_expectancy_favorite_above_half():
    assert model.win_expectancy(1800, 1500) > 0.5


def test_win_expectancy_is_symmetric_complement():
    a = model.win_expectancy(1700, 1500)
    b = model.win_expectancy(1500, 1700)
    assert a + b == pytest.approx(1.0)


def test_win_expectancy_home_advantage_helps_home():
    flat = model.win_expectancy(1500, 1500, home_adv=0.0)
    home = model.win_expectancy(1500, 1500, home_adv=100.0)
    assert home > flat


# ---------------------------------------------------------------- expected_goals
def test_expected_goals_equal_teams_split_total_evenly():
    mu1, mu2 = model.expected_goals(1500, 1500, mu_total=2.6)
    assert mu1 == pytest.approx(mu2)
    assert mu1 + mu2 == pytest.approx(2.6)


def test_expected_goals_favorite_scores_more():
    mu1, mu2 = model.expected_goals(1900, 1500)
    assert mu1 > mu2


def test_expected_goals_are_strictly_positive_even_for_huge_gap():
    mu1, mu2 = model.expected_goals(2400, 1200)
    assert mu1 > 0 and mu2 > 0


# ---------------------------------------------------------------- scoreline_dist
def test_scoreline_dist_is_a_normalized_2d_grid():
    dist = model.scoreline_dist(1.5, 1.2, max_goals=10)
    assert dist.ndim == 2
    assert dist.shape[0] == dist.shape[1]
    assert (dist >= 0).all()
    assert dist.sum() == pytest.approx(1.0, abs=1e-6)


def test_scoreline_dist_reduces_to_independent_poisson_when_rho_zero():
    from scipy.stats import poisson

    mu1, mu2 = 1.7, 1.1
    dist = model.scoreline_dist(mu1, mu2, max_goals=15, rho=0.0)
    # P(2,1) should equal Pois(2;mu1)*Pois(1;mu2) up to truncation renormalization.
    expected = poisson.pmf(2, mu1) * poisson.pmf(1, mu2)
    assert dist[2, 1] == pytest.approx(expected, rel=1e-3)


# ---------------------------------------------------------------- outcome_probs
def test_outcome_probs_sum_to_one():
    dist = model.scoreline_dist(*model.expected_goals(1600, 1500))
    p1, pdraw, p2 = model.outcome_probs(dist)
    assert p1 + pdraw + p2 == pytest.approx(1.0)


def test_outcome_probs_symmetric_for_equal_teams():
    dist = model.scoreline_dist(*model.expected_goals(1500, 1500))
    p1, pdraw, p2 = model.outcome_probs(dist)
    assert p1 == pytest.approx(p2)


def test_outcome_probs_favorite_more_likely_to_win():
    weak = model.outcome_probs(model.match_scoreline_dist(1550, 1500))[0]
    strong = model.outcome_probs(model.match_scoreline_dist(1900, 1500))[0]
    assert strong > weak


def test_dixon_coles_negative_rho_inflates_draws():
    mu1, mu2 = 1.4, 1.3
    p_draw_plain = model.outcome_probs(model.scoreline_dist(mu1, mu2, rho=0.0))[1]
    p_draw_dc = model.outcome_probs(model.scoreline_dist(mu1, mu2, rho=-0.08))[1]
    assert p_draw_dc > p_draw_plain


# ---------------------------------------------------------------- total goals
def test_total_goals_dist_normalized_and_mean_matches_mus():
    mu1, mu2 = 1.5, 1.0
    tg = model.total_goals_dist(model.scoreline_dist(mu1, mu2, max_goals=20, rho=0.0))
    assert tg.sum() == pytest.approx(1.0, abs=1e-6)
    mean = (np.arange(len(tg)) * tg).sum()
    assert mean == pytest.approx(mu1 + mu2, abs=0.05)


# ---------------------------------------------------------------- knockout
def test_knockout_advance_prob_in_unit_interval():
    p = model.knockout_advance_prob(1700, 1500)
    assert 0.0 <= p <= 1.0


def test_knockout_advance_probs_are_complementary():
    a = model.knockout_advance_prob(1700, 1500)
    b = model.knockout_advance_prob(1500, 1700)
    assert a + b == pytest.approx(1.0)


def test_knockout_equal_teams_is_a_coin_flip():
    assert model.knockout_advance_prob(1500, 1500) == pytest.approx(0.5)


def test_knockout_favorite_more_likely_than_in_a_single_match():
    # With draws resolved in the favorite's favor, advancing is at least as likely
    # as winning outright in regular time.
    p1 = model.outcome_probs(model.match_scoreline_dist(1800, 1500))[0]
    adv = model.knockout_advance_prob(1800, 1500)
    assert adv > p1


# ---------------------------------------------------------------- sampling
def test_sample_from_dist_returns_valid_indices():
    rng = np.random.default_rng(0)
    dist = model.match_scoreline_dist(1600, 1500)
    g1, g2 = model.sample_from_dist(dist, rng)
    assert 0 <= g1 < dist.shape[0]
    assert 0 <= g2 < dist.shape[1]


def test_sample_from_dist_approximates_distribution():
    rng = np.random.default_rng(42)
    dist = model.scoreline_dist(1.3, 1.1, max_goals=8, rho=-0.05)
    g1, g2 = model.sample_from_dist(dist, rng, size=200_000)
    # Empirical P(1,1) should be close to the modeled value.
    emp = np.mean((g1 == 1) & (g2 == 1))
    assert emp == pytest.approx(dist[1, 1], abs=0.005)
