"""Tests for group ranking, best-thirds selection and the knockout bracket."""

import numpy as np
import pytest

from soccerpredict import tournament as T


# ----------------------------------------------------------------- group tables
def _results(*rows):
    """Helper: rows of (team1, team2, goals1, goals2)."""
    return list(rows)


def test_group_table_counts_points_and_goals():
    # A beats B 2-0, A draws C 1-1, B beats C 3-1, ...
    res = _results(
        ("A", "B", 2, 0),
        ("A", "C", 1, 1),
        ("A", "D", 0, 0),
        ("B", "C", 3, 1),
        ("B", "D", 1, 0),
        ("C", "D", 2, 2),
    )
    table = T.group_table(["A", "B", "C", "D"], res)
    assert table["A"].points == 3 + 1 + 1  # win, draw, draw
    assert table["A"].gf == 3 and table["A"].ga == 1
    assert table["B"].points == 3 + 3  # lost to A, beat C, beat D
    assert table["D"].points == 1 + 0 + 1  # draw vs A, lost to B, draw vs C


def test_rank_group_orders_by_points():
    res = _results(
        ("A", "B", 1, 0),
        ("A", "C", 1, 0),
        ("A", "D", 1, 0),
        ("B", "C", 1, 0),
        ("B", "D", 1, 0),
        ("C", "D", 1, 0),
    )
    # A: 9, B: 6, C: 3, D: 0
    assert T.rank_group(["A", "B", "C", "D"], res) == ["A", "B", "C", "D"]


def test_rank_group_tiebreak_by_goal_difference_then_goals_for():
    # X and Y both end on the same points; X has better GD.
    res = _results(
        ("X", "Z", 5, 0),
        ("Y", "Z", 1, 0),
        ("X", "Y", 0, 0),
        ("X", "W", 0, 0),
        ("Y", "W", 0, 0),
        ("Z", "W", 0, 0),
    )
    rank = T.rank_group(["X", "Y", "Z", "W"], res)
    assert rank[0] == "X"  # +5 GD beats Y's +1 GD


# ------------------------------------------------------------- best thirds
def test_select_best_thirds_picks_top_n_by_rank():
    # Twelve third-placed standings; eight best should be selected.
    thirds = {
        g: T.Standing(team=f"{g}3", points=pts, gf=gf, ga=0)
        for g, pts, gf in [
            ("A", 6, 5), ("B", 6, 4), ("C", 4, 3), ("D", 4, 2),
            ("E", 3, 9), ("F", 3, 1), ("G", 1, 0), ("H", 1, 5),
            ("I", 0, 0), ("J", 0, 7), ("K", 7, 1), ("L", 2, 2),
        ]
    }
    chosen = set(T.select_best_thirds(thirds, n=8))
    # The four lowest-ranked thirds must be excluded.
    assert "K" in chosen and "A" in chosen and "B" in chosen
    assert chosen == {"K", "A", "B", "C", "D", "E", "F", "L"}
    assert len(chosen) == 8


# ------------------------------------------------------------- thirds assignment
def test_assign_thirds_respects_allowed_sets_and_is_a_bijection():
    qualified = {"A", "B", "C", "D", "E", "F", "G", "H"}
    assignment = T.assign_thirds(qualified, T.WC2026_THIRD_SLOTS)
    # every slot filled
    assert set(assignment.keys()) == set(T.WC2026_THIRD_SLOTS.keys())
    # bijection back onto the qualified groups
    assert set(assignment.values()) == qualified
    # each assigned group lies in its slot's allowed set
    for match_id, group in assignment.items():
        assert group in T.WC2026_THIRD_SLOTS[match_id]


def test_assign_thirds_handles_a_realistic_combination():
    qualified = {"E", "F", "G", "H", "I", "J", "K", "L"}  # FIFA "combination #1"
    assignment = T.assign_thirds(qualified, T.WC2026_THIRD_SLOTS)
    assert set(assignment.values()) == qualified
    for match_id, group in assignment.items():
        assert group in T.WC2026_THIRD_SLOTS[match_id]


# ------------------------------------------------------------- bracket integrity
def test_wc2026_r32_covers_every_group_slot_once():
    winners, runners, thirds = set(), set(), 0
    for a, b in T.WC2026_R32.values():
        for slot in (a, b):
            kind = slot[0]
            if kind == "W":
                winners.add(slot[1])
            elif kind == "R":
                runners.add(slot[1])
            elif kind == "3":
                thirds += 1
    groups = set("ABCDEFGHIJKL")
    assert winners == groups  # all 12 group winners enter
    assert runners == groups  # all 12 runners-up enter
    assert thirds == 8  # plus eight third-placed teams -> 32 teams


def test_wc2026_bracket_has_full_match_set():
    all_matches = {**T.WC2026_R32, **T.WC2026_LATER}
    assert set(all_matches) == set(range(73, 105))  # matches 73..104
    assert T.WC2026_FINAL == 104
    assert T.WC2026_THIRD_PLACE == 103


# ------------------------------------------------------------- bracket execution
def test_play_bracket_deterministic_winner():
    # tiny 4-team single elimination; resolver maps slots to teams, play_fn
    # always returns the lexicographically smaller team (the "stronger" one).
    matches = {
        1: (("S", "A"), ("S", "D")),
        2: (("S", "B"), ("S", "C")),
        3: (("w", 1), ("w", 2)),
    }
    resolver = {("S", x): x for x in "ABCD"}.get
    results = T.play_bracket(matches, resolver, play_fn=lambda x, y: min(x, y))
    assert results[3]["winner"] == "A"
    assert results[1]["winner"] == "A" and results[1]["loser"] == "D"


def test_full_wc2026_knockout_produces_one_champion_and_valid_podium():
    # Build a complete group-rank input where group G's winner is "G1" etc.
    group_ranks = {
        g: [f"{g}1", f"{g}2", f"{g}3", f"{g}4"] for g in "ABCDEFGHIJKL"
    }
    qualified_thirds = {"A", "B", "C", "D", "E", "F", "G", "H"}
    matches = T.wc2026_knockout_matches(group_ranks, qualified_thirds)

    # 32 distinct teams enter the round of 32.
    entrants = set()
    for mid in T.WC2026_R32:
        for slot in matches[mid]:
            entrants.add(slot)
    assert len(entrants) == 32

    rng = np.random.default_rng(1)
    results = T.play_bracket(
        matches, resolver=lambda s: s, play_fn=lambda x, y: x if rng.random() < 0.5 else y
    )
    champion = results[T.WC2026_FINAL]["winner"]
    runner_up = results[T.WC2026_FINAL]["loser"]
    third = results[T.WC2026_THIRD_PLACE]["winner"]
    assert champion != runner_up
    assert third not in (champion, runner_up)
