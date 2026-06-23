# soccer-predictions

Simulates the unfolding of football World/Euro cups and produces
expectation-maximizing predictions for a points-based betting system.

Historically each tournament was one self-contained notebook
(`wc2018.ipynb`, `wc2022.ipynb`, `euro2020-predictions.ipynb`, `euro2024.ipynb`)
that hard-coded per-match probabilities from [kickoff.ai](http://kickoff.ai).
kickoff.ai is no longer maintained, so the common logic now lives in the
`soccerpredict` package and each tournament is a thin notebook on top of it.

## The model

Matches are derived from national-team **Elo ratings** (from
[eloratings.net](https://www.eloratings.net), free and crawlable) instead of
kickoff.ai:

```
Elo ratings  ->  expected goals (mu1, mu2)  ->  bivariate-Poisson / Dixon-Coles
                                                 scoreline distribution
```

One self-consistent scoreline distribution yields everything the sheet needs:
1X2 outcomes, exact scores, and goal totals.

## Package layout (`soccerpredict/`)

| module         | responsibility |
|----------------|----------------|
| `model.py`     | Elo → scoreline distribution, outcomes, knockout resolver |
| `tournament.py`| group ranking + tiebreakers, best-thirds, 48-team WC2026 bracket |
| `simulate.py`  | vectorized Monte-Carlo of the whole tournament |
| `optimize.py`  | expectation-maximizing pickers (top-k, Hungarian standings, exact score) |
| `data.py`      | fetch + dated-snapshot cache of Elo ratings from eloratings.net |
| `report.py`    | assemble + print/plot the EV-max picks |
| `compete.py`   | opponent-aware ("beat the field") picks that maximize P(finishing 1st) |
| `wc2026.py`    | the 2026 World Cup encoded from the official FIFA draw |

## Why the picks can look "inconsistent"

The betting rules make every block of the sheet **independent** (you may put a
team in the final that you eliminated in the quarters, etc.). Expected points is
therefore the sum of each block's expectation, and each block is maximized on its
own — so the EV-max sheet is deliberately not internally consistent.

## Two objectives: maximize points, or maximize *winning*

The pool pays **70 / 20 / 10** to the top three players, so what matters is your
**rank**, not your raw score. `soccerpredict.compete` therefore offers a second
objective alongside the EV-max sheet:

- **`report` (EV-max):** maximize expected points. Optimal in isolation.
- **`compete` (beat-the-field):** maximize the **probability of finishing 1st**
  against a field of `N` rival players.

Both run from the same per-run simulation and the two notebook sections sit side
by side, so you can compare them by flipping `N_RIVALS` / `FIELD_BLEND`.

**Opponent model.** Each rival fills their *entire* sheet from one randomly
imagined tournament (a simulation run) — coherent across every block and matched
to the true outcome distribution (probability-matching). A `blend` knob tunes the
field's *sharpness*: `blend → 0` makes rivals pile onto the EV-max favorites (a
sharp, mutually-agreeing field), `blend = 1` is a diffuse field of varied scenarios.

**The takeaway.** Contrarian ("wild") picks only pay off against a field that is
*concentrated on the favorites* — there the rivals tie each other on the chalk
outcomes, so you must differentiate to get ahead. The optimum stays close to
EV-max for a small field and drifts to lower-probability / higher-payoff picks as
`N` grows. It is computed over **all** blocks (group scorelines and standings
included — the 72-match group block is the single largest scoring component).

> The sheet is locked in before kick-off, so this analysis uses the
> **pre-tournament prior** (no observed results pinned). The `observed` results in
> the notebook only update the conditional probabilities of the remaining phases;
> they cannot change picks you have already submitted.

## Launch

The project uses [uv](https://docs.astral.sh/uv/):

```bash
uv sync                     # core + dev deps
uv sync --group notebook    # also install jupyter/tqdm/pandas for the notebooks
uv run jupyter notebook wc2026.ipynb
```

## Elo data (dated snapshots)

Ratings are cached under `data/elo/` as dated snapshots (`elo_<date>.csv`). A
snapshot for WC2026 is bundled, and `wc2026.build_spec` pins it
(`ELO_VERSION = "2026-06-06"`) so results stay reproducible.

Fetch a fresh snapshot (e.g. for the next tournament) — this **adds** a new dated
file and never overwrites earlier ones:

```bash
uv run fetch-elo            # writes data/elo/elo_<today>.csv
uv run fetch-elo --list     # list cached snapshot versions
```

```python
from soccerpredict import data
data.fetch_elo_ratings()            # today's snapshot (won't clobber existing)
data.load_cache()                   # latest snapshot
data.load_cache("2026-06-06")       # a specific pinned version
```

## Tests

The package is developed test-first:

```bash
uv run pytest
```
