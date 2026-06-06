"""Assemble and display expectation-maximizing tournament predictions.

:func:`build_recommendations` is pure (returns a dict) so it can be unit-tested;
:func:`print_betsheet` and the ``plot_*`` helpers are the human-facing layer.
"""

from __future__ import annotations

from . import model, optimize
from . import tournament as T

# Points per scoring block.
WC2026_SCORING = {
    "match_outcome": 6, "match_exact": 8, "standing": 5,
    "r32": 4, "r16": 8, "quarter": 13, "semi": 22, "final": 33,
    "winner": 68, "second": 21, "third": 16,
}

# How many teams to predict for each "reached stage" block.
STAGE_SIZES = {"r32": 32, "r16": 16, "quarter": 8, "semi": 4, "final": 2}


def build_recommendations(sim, spec, scoring: dict = WC2026_SCORING) -> dict:
    """Compute the expected-points-maximizing pick for every block of the sheet."""
    probas = sim.stage_probabilities()
    pos_probs = sim.group_position_probabilities()

    recs: dict = {"expected_points": {}}

    # --- exact scores (6 pts outcome + 8 pts exact) ----------------------
    scores = []
    ev_scores = 0.0
    for g in T.GROUP_LABELS:
        for t1, t2, net in spec.group_fixtures(g):
            dist = model.match_scoreline_dist(spec.elos[t1], spec.elos[t2], net)
            (s1, s2), ev = optimize.optimal_scoreline(
                dist, scoring["match_outcome"], scoring["match_exact"])
            scores.append({"group": g, "home": t1, "away": t2, "score": (s1, s2),
                           "ev": ev})
            ev_scores += ev
    recs["scores"] = scores
    recs["expected_points"]["scores"] = ev_scores

    # --- group standings (5 pts per correctly placed team) ---------------
    standings = {}
    ev_standings = 0.0
    for g in T.GROUP_LABELS:
        mat = pos_probs[g]
        standings[g] = optimize.optimal_group_standings(mat, spec.groups[g])
        ev_standings += optimize.expected_points_standings(mat, scoring["standing"])
    recs["standings"] = standings
    recs["expected_points"]["standings"] = ev_standings

    # --- reached-stage blocks --------------------------------------------
    for stage, k in STAGE_SIZES.items():
        recs[stage] = optimize.top_k_picks(probas[stage], k)
        recs["expected_points"][stage] = optimize.expected_points_topk(
            probas[stage], k, scoring[stage])

    # --- podium ----------------------------------------------------------
    podium, ev_podium = {}, 0.0
    for place in ("winner", "second", "third"):
        pick = optimize.top_k_picks(probas[place], 1)[0]
        podium[place] = pick
        ev_podium += scoring[place] * probas[place][pick]
    recs["podium"] = podium
    recs["expected_points"]["podium"] = ev_podium

    recs["expected_points"]["total"] = sum(recs["expected_points"].values())
    return recs


# ----------------------------------------------------------------- printing
def print_betsheet(recs: dict, spec, sim=None) -> None:
    name = spec.names.get
    print("=" * 60)
    print(f"EXPECTATION-MAXIMIZING PREDICTIONS   (E[points] = "
          f"{recs['expected_points']['total']:.0f})")
    print("=" * 60)

    print("\n-- Group match scores (6 pts outcome, +8 exact) --")
    for g in T.GROUP_LABELS:
        print(f" Group {g}:")
        for e in (s for s in recs["scores"] if s["group"] == g):
            s1, s2 = e["score"]
            print(f"   {name(e['home']):<16} {s1}-{s2} {name(e['away']):<16}"
                  f"  (E={e['ev']:.1f})")

    print("\n-- Group standings (5 pts/correct slot) --")
    for g in T.GROUP_LABELS:
        order = " > ".join(name(t) for t in recs["standings"][g])
        print(f" {g}: {order}")

    labels = {"r32": "Round of 32 (1/16, 4 pts)", "r16": "Round of 16 (1/8, 8 pts)",
              "quarter": "Quarter-finals (13 pts)", "semi": "Semi-finals (22 pts)",
              "final": "Finalists (33 pts)"}
    for stage in STAGE_SIZES:
        print(f"\n-- {labels[stage]} --")
        print("   " + ", ".join(name(t) for t in recs[stage]))

    print("\n-- Podium --")
    for place, lbl in [("winner", "Champion (68)"), ("second", "2nd (21)"),
                       ("third", "3rd (16)")]:
        print(f"   {lbl:<14}: {name(recs['podium'][place])}")

    if sim is not None:
        print("\n-- Bonus-question estimates (simulation-derived) --")
        agg = sim.aggregates
        print(f"   Avg goals / group match : {agg['avg_goals_group']:.2f}")
        print(f"   Expected #0-0 (group)   : {agg['mean_group_nil_nil']:.1f}")
        print(f"   European semi-finalists : {agg['mean_european_semifinalists']:.2f}")
        print(f"   Teams w/ 0 group goals  : {agg['mean_teams_zero_goals_group']:.1f}")


# ----------------------------------------------------------------- plotting
def plot_stage_probabilities(sim, stage, top=20):
    """Bar chart of the most likely teams to reach a given stage."""
    import matplotlib.pyplot as plt

    probas = sim.stage_probabilities()[stage]
    items = sorted(probas.items(), key=lambda kv: -kv[1])[:top]
    names = [sim.spec.names.get(t, t) for t, _ in items]
    vals = [100 * p for _, p in items]
    plt.figure(figsize=(12, 3))
    plt.bar(range(len(items)), vals, tick_label=names)
    plt.xticks(rotation=90)
    plt.ylabel("probability (%)")
    plt.title(stage)
    plt.grid(axis="y")
    return plt.gca()
