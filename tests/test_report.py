"""Tests for assembling the bet-sheet recommendations."""

import numpy as np

from soccerpredict import report, simulate, tournament as T
from tests.test_simulate import make_spec


def test_build_recommendations_has_correct_block_sizes():
    sim = simulate.simulate(make_spec(), nr_runs=2000, seed=2)
    recs = report.build_recommendations(sim, sim.spec)

    assert len(recs["r32"]) == 32
    assert len(recs["r16"]) == 16
    assert len(recs["quarter"]) == 8
    assert len(recs["semi"]) == 4
    assert len(recs["final"]) == 2
    assert set(recs["podium"]) == {"winner", "second", "third"}

    # one standings prediction per group, each a permutation of its 4 teams
    assert set(recs["standings"]) == set(T.GROUP_LABELS)
    for g, order in recs["standings"].items():
        assert sorted(order) == sorted(sim.spec.groups[g])

    # one score prediction per group match: 12 groups * 6 = 72
    assert len(recs["scores"]) == 72
    for entry in recs["scores"]:
        (g1, g2) = entry["score"]
        assert g1 >= 0 and g2 >= 0


def test_expected_points_is_positive_and_summed():
    sim = simulate.simulate(make_spec(), nr_runs=2000, seed=4)
    recs = report.build_recommendations(sim, sim.spec)
    ep = recs["expected_points"]
    assert ep["total"] > 0
    assert ep["total"] == sum(v for k, v in ep.items() if k != "total")
