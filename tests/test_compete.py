"""Tests for the opponent-aware ("beat the field") strategy."""

from types import SimpleNamespace

import numpy as np
import pytest

from soccerpredict import compete, report, simulate, tournament as T


def make_spec(seed=0):
    """A synthetic but structurally valid 48-team World Cup (mirrors test_simulate)."""
    rng = np.random.default_rng(seed)
    names, elos, continents, groups = {}, {}, {}, {}
    for g in T.GROUP_LABELS:
        members = []
        for i in range(1, 5):
            code = f"{g}{i}"
            members.append(code)
            names[code] = code
            elos[code] = 1950 - (i - 1) * 130 + rng.normal(0, 20)
            continents[code] = "Other"
        groups[g] = members
    return T.TournamentSpec(names=names, elos=elos, groups=groups, continents=continents)


@pytest.fixture(scope="module")
def sim():
    return simulate.simulate(make_spec(), nr_runs=3000, seed=1)


@pytest.fixture(scope="module")
def ev_sheet(sim):
    recs = report.build_recommendations(sim, sim.spec)
    return compete.recs_to_sheet(recs)


# ----------------------------------------------------------------- prob_win
def test_prob_win_handles_wins_losses_and_ties():
    my = np.array([10, 10, 10, 10])
    opp = np.array([[5, 10, 20, 10],     # rival 1
                    [5, 10, 20, 8]])     # rival 2
    # run0: 10 > 5         -> win (1)
    # run1: tie with both  -> share 1/3
    # run2: 10 < 20        -> 0
    # run3: tie with one (rival1=10), rival2=8 -> share 1/2
    expected = (1 + 1 / 3 + 0 + 1 / 2) / 4
    assert compete.prob_win(my, opp) == pytest.approx(expected)


def test_prob_win_no_rivals_is_certain():
    my = np.array([0, 1, 2])
    assert compete.prob_win(my, np.zeros((0, 3))) == 1.0


# ----------------------------------------------------------------- scorers
def test_score_contrib_outcome_and_exact():
    sim = SimpleNamespace(
        teams=["A", "B"], nr_runs=3,
        _group_scores_run={("A", "B"): (np.array([2, 0, 1], dtype=np.int8),
                                        np.array([1, 0, 1], dtype=np.int8))},
    )
    sc = compete.Scorer(sim)
    # actual results: A-B = 2-1 (A win), 0-0 (draw), 1-1 (draw)
    np.testing.assert_array_equal(sc.score_contrib("A", "B", (1, 0)), [6, 0, 0])
    np.testing.assert_array_equal(sc.score_contrib("A", "B", (0, 0)), [0, 14, 6])


def test_probability_matched_rival_scores_the_perfect_sheet(sim):
    """A rival built from run r predicts run r exactly, so it scores the maximum
    possible total on that run -- validating every block scorer at once."""
    scorer = compete.Scorer(sim)
    sheets = compete.sample_opponent_sheets(sim, 1, np.random.default_rng(0))
    # recover which run rival 0 was built from (the function draws runs first)
    run = int(np.random.default_rng(0).integers(0, sim.nr_runs, size=1)[0])
    pts = scorer.sheet_points(sheets[0])
    perfect = (72 * (report.WC2026_SCORING["match_outcome"]
                     + report.WC2026_SCORING["match_exact"])      # 1008
               + 12 * 4 * report.WC2026_SCORING["standing"]       # 240
               + sum(k * report.WC2026_SCORING[s]
                     for s, k in compete.STAGE_SIZES.items())     # 514
               + sum(report.WC2026_SCORING[p] for p in compete.PODIUM_BLOCKS))  # 105
    assert pts[run] == perfect
    assert pts.max() <= perfect      # nothing can beat a perfect sheet


# ----------------------------------------------------------------- opponent sheets
def test_opponent_sheets_are_well_sized_and_coherent(sim):
    sheets = compete.sample_opponent_sheets(sim, 5, np.random.default_rng(2))
    for s in sheets:
        for stage, k in compete.STAGE_SIZES.items():
            assert len(s[stage]) == k
        assert s["winner"] in s["final"]          # champion reached the final
        assert set(s["final"]) <= set(s["semi"])  # bracket is nested
        assert len(s["scores"]) == 72
        for g in T.GROUP_LABELS:
            assert sorted(s["standings"][g]) == sorted(sim.spec.groups[g])


# ----------------------------------------------------------------- optimization
def test_blend_zero_makes_rivals_the_ev_sheet(sim, ev_sheet):
    sheets = compete.sample_opponent_sheets(
        sim, 4, np.random.default_rng(5), ev_sheet=ev_sheet, blend=0.0)
    for s in sheets:
        assert s == ev_sheet            # every block copied from the favorite sheet


def test_mean_prob_win_matches_single_field(sim, ev_sheet):
    scorer = compete.Scorer(sim)
    opp = compete.field_points(scorer, compete.sample_opponent_sheets(
        sim, 8, np.random.default_rng(6)))
    my = scorer.sheet_points(ev_sheet)
    assert compete.mean_prob_win(my, [opp]) == pytest.approx(compete.prob_win(my, opp))


def test_optimizer_never_worsens_win_probability(sim, ev_sheet):
    scorer = compete.Scorer(sim)
    opp = compete.field_points(scorer, compete.sample_opponent_sheets(
        sim, 10, np.random.default_rng(3)))
    start = compete.prob_win(scorer.sheet_points(ev_sheet), opp)
    _, best = compete.optimize_winprob(scorer, ev_sheet, opp, passes=2)
    assert best >= start - 1e-12


def test_optimizer_trivial_when_no_rivals(sim, ev_sheet):
    scorer = compete.Scorer(sim)
    sheet, obj = compete.optimize_winprob(scorer, ev_sheet, np.zeros((0, sim.nr_runs)))
    assert obj == 1.0
    assert sheet == ev_sheet


def test_wildness_is_nonnegative_for_an_optimized_sheet(sim, ev_sheet):
    scorer = compete.Scorer(sim)
    opp = compete.field_points(scorer, compete.sample_opponent_sheets(
        sim, 30, np.random.default_rng(4)))
    sheet, _ = compete.optimize_winprob(scorer, ev_sheet, opp, passes=2)
    # the EV-max sheet maximizes expected points, so deviating can only sacrifice some
    assert compete.wildness(scorer, sheet, ev_sheet) >= -1e-9
