"""Opponent-aware ("beat the field") prediction strategy.

The EV-max sheet (:mod:`soccerpredict.report`) maximizes *expected points*. But the
pool pays 70/20/10 to the top three of the field, so the rational target is your
**placement relative to rivals**, not your absolute score. This module optimizes the
probability of finishing first against ``N`` rival players.

Framing
-------
* **Objective:** ``P(finish 1st)`` -- per simulated tournament I win the run iff my total
  exceeds every rival's; ties at the top split the win.
* **Opponents (probability-matching):** each rival fills their *entire* sheet from one
  random simulation run's realized scenario (its group scores, standings, bracket and
  champion). This is coherent across blocks, correctly sized, and matches the true joint
  distribution by construction. As ``N`` grows the field's maximum rises, so the win-prob
  optimum is pushed toward lower-probability / higher-payoff ("wilder") picks.

Everything is scored *per run* from the arrays the simulation already stored
(:class:`soccerpredict.simulate.SimResults`), so no re-simulation is needed and a single
pick change is an ``O(nr_runs)`` update -- which is what makes the local search cheap.

A "sheet" is a plain dict::

    {
      "scores":    {(home, away): (g1, g2), ...},   # 72 group fixtures
      "standings": {group: [t0, t1, t2, t3], ...},  # finishing order, 12 groups
      "r32"/"r16"/"quarter"/"semi"/"final": [team, ...],
      "winner"/"second"/"third": team,
    }

Sheets may be internally inconsistent -- the scoring rules explicitly allow it.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from . import tournament as T
from .report import WC2026_SCORING, STAGE_SIZES

STAGE_BLOCKS = list(STAGE_SIZES)              # r32, r16, quarter, semi, final
PODIUM_BLOCKS = ["winner", "second", "third"]


# ----------------------------------------------------------------- sheet helpers
def recs_to_sheet(recs: dict) -> dict:
    """Convert :func:`report.build_recommendations` output to a sheet dict."""
    sheet = {
        "scores": {(e["home"], e["away"]): tuple(e["score"]) for e in recs["scores"]},
        "standings": {g: list(order) for g, order in recs["standings"].items()},
    }
    for stage in STAGE_BLOCKS:
        sheet[stage] = list(recs[stage])
    for place in PODIUM_BLOCKS:
        sheet[place] = recs["podium"][place]
    return sheet


# ----------------------------------------------------------------- per-run scoring
class Scorer:
    """Scores any sheet against a :class:`SimResults`, fully vectorized over runs.

    Block contributions are exposed individually so the optimizer can swap a single
    pick with an ``O(nr_runs)`` update rather than rescoring the whole sheet.
    """

    def __init__(self, sim, scoring: dict = WC2026_SCORING):
        self.sim = sim
        self.scoring = scoring
        self.n = sim.nr_runs
        self.idx = {t: i for i, t in enumerate(sim.teams)}

    # --- block contributions (each returns an (nr_runs,) int array) -----------
    def score_contrib(self, home, away, pred) -> np.ndarray:
        a1, a2 = self.sim._group_scores_run[(home, away)]
        pg1, pg2 = pred
        if pg1 > pg2:
            outcome = a1 > a2
        elif pg1 < pg2:
            outcome = a1 < a2
        else:
            outcome = a1 == a2
        exact = (a1 == pg1) & (a2 == pg2)
        return (self.scoring["match_outcome"] * outcome
                + self.scoring["match_exact"] * exact).astype(np.int32)

    def standing_contrib(self, group, order) -> np.ndarray:
        actual = self.sim._group_order_run[group]          # (n, 4) global idx
        pts = np.zeros(self.n, dtype=np.int32)
        for pos, team in enumerate(order):
            pts += self.scoring["standing"] * (actual[:, pos] == self.idx[team])
        return pts

    def stage_contrib(self, stage, teams) -> np.ndarray:
        member = self.sim._stage_membership[stage]         # (n_teams, n) bool
        pts = np.zeros(self.n, dtype=np.int32)
        for team in teams:
            pts += member[self.idx[team]]
        return self.scoring[stage] * pts

    # --- whole sheet ----------------------------------------------------------
    def sheet_points(self, sheet) -> np.ndarray:
        total = np.zeros(self.n, dtype=np.int64)
        for (home, away), pred in sheet["scores"].items():
            total += self.score_contrib(home, away, pred)
        for group, order in sheet["standings"].items():
            total += self.standing_contrib(group, order)
        for stage in STAGE_BLOCKS:
            total += self.stage_contrib(stage, sheet[stage])
        for place in PODIUM_BLOCKS:
            total += self.stage_contrib(place, [sheet[place]])
        return total

    def expected_points(self, sheet) -> float:
        return float(self.sheet_points(sheet).mean())


# ----------------------------------------------------------------- opponent field
def _run_sheet(sim, r: int, teams: list) -> dict:
    """The coherent sheet implied by simulation run ``r`` (its realized scenario)."""
    scores = {key: (int(a1[r]), int(a2[r]))
              for key, (a1, a2) in sim._group_scores_run.items()}
    standings = {g: [teams[i] for i in sim._group_order_run[g][r]]
                 for g in T.GROUP_LABELS}
    sheet = {"scores": scores, "standings": standings}
    for stage in STAGE_BLOCKS:
        members = np.flatnonzero(sim._stage_membership[stage][:, r])
        sheet[stage] = [teams[i] for i in members]
    for place in PODIUM_BLOCKS:
        members = np.flatnonzero(sim._stage_membership[place][:, r])
        sheet[place] = teams[int(members[0])]
    return sheet


def sample_opponent_sheets(sim, n_rivals: int, rng: np.random.Generator,
                           ev_sheet: dict | None = None,
                           blend: float = 1.0) -> list[dict]:
    """``n_rivals`` coherent, probability-matched rival sheets.

    Each rival starts from one random simulation run's realized scenario (read off the
    stored per-run arrays; stage picks are automatically the right size). The optional
    ``blend`` interpolates the field's *sharpness*: with probability ``1 - blend`` each
    block instead copies the ``ev_sheet`` (favorite) pick, so

    * ``blend = 1`` (default): pure probability-matching -- a diffuse field of plausible
      scenarios;
    * ``blend -> 0``: rivals concentrate on the EV-max favorites (a sharp, mutually-
      agreeing "rational" field), which is where differentiating from the field pays off.

    Differentiation only helps against a field with both spread *and* concentration on
    favorites, i.e. intermediate ``blend``; this knob is what lets the notebook show the
    optimum getting "wilder" as the field grows.
    """
    runs = rng.integers(0, sim.nr_runs, size=n_rivals)
    teams = sim.teams
    sheets = []
    for r in runs:
        run = _run_sheet(sim, r, teams)
        if ev_sheet is None or blend >= 1.0:
            sheets.append(run)
            continue
        pick = lambda a, b: a if rng.random() < blend else b   # noqa: E731
        sheet = {
            "scores": {k: pick(run["scores"][k], ev_sheet["scores"][k])
                       for k in run["scores"]},
            "standings": {g: pick(run["standings"][g], ev_sheet["standings"][g])
                          for g in T.GROUP_LABELS},
        }
        for stage in STAGE_BLOCKS:
            sheet[stage] = pick(run[stage], ev_sheet[stage])
        for place in PODIUM_BLOCKS:
            sheet[place] = pick(run[place], ev_sheet[place])
        sheets.append(sheet)
    return sheets


def field_points(scorer: Scorer, sheets: list[dict]) -> np.ndarray:
    """``(n_rivals, nr_runs)`` matrix of rival per-run points."""
    if not sheets:
        return np.zeros((0, scorer.n), dtype=np.int64)
    return np.stack([scorer.sheet_points(s) for s in sheets])


# ----------------------------------------------------------------- the objective
def _field_top(opp_pts: np.ndarray):
    """Precompute (field_max, n_tied_at_top) so P(win) is O(nr_runs) to evaluate."""
    if opp_pts.shape[0] == 0:
        return None, None
    field_max = opp_pts.max(axis=0)
    n_at_top = (opp_pts == field_max).sum(axis=0)
    return field_max, n_at_top


def prob_win(my_pts: np.ndarray, opp_pts: np.ndarray) -> float:
    """P(my sheet finishes strictly 1st), splitting ties at the top."""
    field_max, n_at_top = _field_top(opp_pts)
    return _prob_win_fast(my_pts, field_max, n_at_top)


def _prob_win_fast(my_pts, field_max, n_at_top) -> float:
    if field_max is None:                      # no rivals -> always first
        return 1.0
    win = my_pts > field_max
    tie = my_pts == field_max
    return float((win + tie / (1.0 + n_at_top)).mean())


def sample_field_draws(sim, n_rivals: int, n_draws: int, rng: np.random.Generator,
                       ev_sheet: dict | None = None,
                       blend: float = 1.0) -> list[np.ndarray]:
    """``n_draws`` independent fields, each a ``(n_rivals, nr_runs)`` rival-points matrix.

    Optimizing P(win) against a *single* sampled field overfits to those particular
    rivals; averaging over several independent draws estimates the marginal
    ``P(win against a random field of size n_rivals)`` and denoises small fields.
    ``ev_sheet``/``blend`` tune the field sharpness (see :func:`sample_opponent_sheets`).
    """
    scorer = Scorer(sim)
    return [field_points(scorer, sample_opponent_sheets(
                sim, n_rivals, rng, ev_sheet=ev_sheet, blend=blend))
            for _ in range(n_draws)]


def _prepare_fields(opp):
    """Normalize ``opp`` (a single (N,n) matrix or a list of them) to a list of
    precomputed ``(field_max, n_at_top)`` pairs."""
    draws = opp if isinstance(opp, list) else [opp]
    return [_field_top(o) for o in draws]


def _winprob_over(my_pts, fields) -> float:
    """Mean P(finish 1st) across the prepared field draws."""
    return float(np.mean([_prob_win_fast(my_pts, fm, nt) for fm, nt in fields]))


def mean_prob_win(my_pts: np.ndarray, opp) -> float:
    """P(finish 1st), averaged over one or several field draws (`opp` may be a list)."""
    return _winprob_over(my_pts, _prepare_fields(opp))


# ----------------------------------------------------------------- optimization
def _candidate_scorelines(max_each: int):
    return [(i, j) for i in range(max_each + 1) for j in range(max_each + 1)]


def optimize_winprob(scorer: Scorer, start_sheet: dict, opp,
                     passes: int = 4, score_max_each: int = 6,
                     lock: tuple = ()) -> tuple[dict, float]:
    """Greedy coordinate-ascent on ``P(finish 1st)``, warm-started at ``start_sheet``.

    Tries single-pick changes in every block (scorelines, group orderings, stage swaps,
    podium picks), keeping any that raise P(win); repeats until a full pass yields no
    improvement (or ``passes`` is reached). Blocks named in ``lock`` are held fixed.

    ``opp`` is either a single ``(N, nr_runs)`` rival matrix or a list of such draws
    (from :func:`sample_field_draws`); the objective is averaged over the draws. With no
    rivals every sheet wins w.p. 1, so the start sheet is returned unchanged -- callers
    should pass the EV-max sheet there.
    """
    import copy

    fields = _prepare_fields(opp)
    sheet = copy.deepcopy(start_sheet)
    my_pts = scorer.sheet_points(sheet)
    cur = _winprob_over(my_pts, fields)
    if all(fm is None for fm, _ in fields):
        return sheet, cur

    scorelines = _candidate_scorelines(score_max_each)
    perms = list(permutations(range(4)))
    all_teams = scorer.sim.teams

    for _ in range(passes):
        improved = False

        # -- group match scorelines --
        if "scores" not in lock:
            for key in sheet["scores"]:
                home, away = key
                base = my_pts - scorer.score_contrib(home, away, sheet["scores"][key])
                best_pred, best_obj = sheet["scores"][key], cur
                for pred in scorelines:
                    obj = _winprob_over(base + scorer.score_contrib(home, away, pred),
                                        fields)
                    if obj > best_obj:
                        best_pred, best_obj = pred, obj
                if best_pred != sheet["scores"][key]:
                    sheet["scores"][key] = best_pred
                    my_pts = base + scorer.score_contrib(home, away, best_pred)
                    cur, improved = best_obj, True

        # -- group standings (orderings) --
        if "standings" not in lock:
            for g in T.GROUP_LABELS:
                members = scorer.sim.spec.groups[g]
                base = my_pts - scorer.standing_contrib(g, sheet["standings"][g])
                best_order, best_obj = sheet["standings"][g], cur
                for p in perms:
                    order = [members[i] for i in p]
                    obj = _winprob_over(base + scorer.standing_contrib(g, order), fields)
                    if obj > best_obj:
                        best_order, best_obj = order, obj
                if best_order != sheet["standings"][g]:
                    sheet["standings"][g] = best_order
                    my_pts = base + scorer.standing_contrib(g, best_order)
                    cur, improved = best_obj, True

        # -- reached-stage blocks (swap a picked team for an unpicked one) --
        for stage in STAGE_BLOCKS:
            if stage in lock:
                continue
            member = scorer.sim._stage_membership[stage]
            pts = scorer.scoring[stage]
            picked = set(sheet[stage])
            change = True
            while change:
                change = False
                outs = list(picked)
                ins = [t for t in all_teams if t not in picked]
                best = (None, None, cur)
                for t_out in outs:
                    d_out = member[scorer.idx[t_out]]
                    for t_in in ins:
                        delta = pts * (member[scorer.idx[t_in]].astype(np.int64) - d_out)
                        obj = _winprob_over(my_pts + delta, fields)
                        if obj > best[2]:
                            best = (t_out, t_in, obj)
                if best[0] is not None:
                    t_out, t_in, obj = best
                    delta = pts * (member[scorer.idx[t_in]].astype(np.int64)
                                   - member[scorer.idx[t_out]])
                    my_pts = my_pts + delta
                    picked.discard(t_out)
                    picked.add(t_in)
                    cur, improved, change = obj, True, True
            sheet[stage] = [t for t in all_teams if t in picked]

        # -- podium single picks --
        for place in PODIUM_BLOCKS:
            if place in lock:
                continue
            member = scorer.sim._stage_membership[place]
            pts = scorer.scoring[place]
            cur_team = sheet[place]
            base = my_pts - pts * member[scorer.idx[cur_team]]
            best_team, best_obj = cur_team, cur
            for t in all_teams:
                obj = _winprob_over(base + pts * member[scorer.idx[t]], fields)
                if obj > best_obj:
                    best_team, best_obj = t, obj
            if best_team != cur_team:
                sheet[place] = best_team
                my_pts = base + pts * member[scorer.idx[best_team]]
                cur, improved = best_obj, True

        if not improved:
            break

    return sheet, cur


def champion_sweep(scorer: Scorer, base_sheet: dict, opp) -> dict[str, float]:
    """For each team, P(win) when it is the champion pick and the rest of the sheet is
    held at ``base_sheet``. Shows which champion bet maximizes P(win) for this field."""
    fields = _prepare_fields(opp)
    member = scorer.sim._stage_membership["winner"]
    pts = scorer.scoring["winner"]
    base_pts = scorer.sheet_points(base_sheet)
    base = base_pts - pts * member[scorer.idx[base_sheet["winner"]]]
    return {t: _winprob_over(base + pts * member[scorer.idx[t]], fields)
            for t in scorer.sim.teams}


def wildness(scorer: Scorer, sheet: dict, ev_sheet: dict) -> float:
    """Expected points sacrificed vs the EV-max sheet (the "how wild" metric)."""
    return scorer.expected_points(ev_sheet) - scorer.expected_points(sheet)


# ----------------------------------------------------------------- display
def print_sheet(sheet: dict, spec, scorer: Scorer | None = None, opp=None) -> None:
    """Render a full sheet (mirrors :func:`report.print_betsheet`'s layout)."""
    name = spec.names.get
    print("=" * 60)
    header = "PREDICTION SHEET"
    if scorer is not None:
        header += f"   (E[points] = {scorer.expected_points(sheet):.0f}"
        if opp is not None:
            header += f", P(win) = {mean_prob_win(scorer.sheet_points(sheet), opp):.3f}"
        header += ")"
    print(header)
    print("=" * 60)

    print("\n-- Group match scores --")
    for g in T.GROUP_LABELS:
        print(f" Group {g}:")
        for home, away, _ in spec.group_fixtures(g):
            s1, s2 = sheet["scores"][(home, away)]
            print(f"   {name(home):<16} {s1}-{s2} {name(away)}")

    print("\n-- Group standings --")
    for g in T.GROUP_LABELS:
        print(f" {g}: " + " > ".join(name(t) for t in sheet["standings"][g]))

    labels = {"r32": "Round of 32", "r16": "Round of 16", "quarter": "Quarter-finals",
              "semi": "Semi-finals", "final": "Finalists"}
    for stage in STAGE_BLOCKS:
        print(f"\n-- {labels[stage]} --")
        print("   " + ", ".join(name(t) for t in sheet[stage]))

    print("\n-- Podium --")
    for place, lbl in [("winner", "Champion"), ("second", "2nd"), ("third", "3rd")]:
        print(f"   {lbl:<9}: {name(sheet[place])}")


def diff_sheet(ev_sheet: dict, sheet: dict, spec) -> None:
    """Print only the picks where ``sheet`` departs from the EV-max ``ev_sheet``."""
    name = spec.names.get
    print("Changes vs the EV-max sheet (contrarian tilts):")
    any_change = False

    for g in T.GROUP_LABELS:
        for home, away, _ in spec.group_fixtures(g):
            a, b = ev_sheet["scores"][(home, away)], sheet["scores"][(home, away)]
            if a != b:
                any_change = True
                print(f"  score {name(home)} v {name(away)}: "
                      f"{a[0]}-{a[1]} -> {b[0]}-{b[1]}")
        if ev_sheet["standings"][g] != sheet["standings"][g]:
            any_change = True
            print(f"  standings {g}: {' > '.join(name(t) for t in ev_sheet['standings'][g])}"
                  f"   ->   {' > '.join(name(t) for t in sheet['standings'][g])}")

    for stage in STAGE_BLOCKS:
        dropped = [t for t in ev_sheet[stage] if t not in set(sheet[stage])]
        added = [t for t in sheet[stage] if t not in set(ev_sheet[stage])]
        if dropped or added:
            any_change = True
            print(f"  {stage}: -[{', '.join(name(t) for t in dropped)}]"
                  f"  +[{', '.join(name(t) for t in added)}]")

    for place in PODIUM_BLOCKS:
        if ev_sheet[place] != sheet[place]:
            any_change = True
            print(f"  {place}: {name(ev_sheet[place])} -> {name(sheet[place])}")

    if not any_change:
        print("  (none -- the EV-max sheet is already win-prob-optimal for this field)")
