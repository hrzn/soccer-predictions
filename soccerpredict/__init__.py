"""soccerpredict: tools to simulate soccer tournaments and optimize betting picks.

The package factors out the logic that used to live, duplicated, inside each
per-tournament notebook (wc2018/wc2022/euro2020/euro2024). A tournament is now
described declaratively (teams, groups, fixtures, knockout bracket) and the
shared machinery handles:

- ``model``: an Elo -> bivariate-Poisson (Dixon-Coles) scoreline model that
  produces, from two teams' Elo ratings, a full distribution over scorelines
  (and hence 1X2 outcomes and goal totals).
- ``tournament``: group ranking with real tiebreakers, best-thirds selection
  and the 48-team knockout bracket.
- ``simulate``: a Monte-Carlo runner producing per-team and tournament-wide
  statistics.
- ``optimize``: expectation-maximizing pickers for every independent scoring block.
- ``data`` / ``report``: Elo fetching/caching and human-readable output.
"""

from . import model, tournament, simulate, optimize, data, report  # noqa: F401

__all__ = ["model", "tournament", "simulate", "optimize", "data", "report"]
