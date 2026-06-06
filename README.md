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
| `report.py`    | assemble + print/plot the recommended picks |
| `wc2026.py`    | the 2026 World Cup encoded from the official FIFA draw |

## Why the picks can look "inconsistent"

The betting rules make every block of the sheet **independent** (you may put a
team in the final that you eliminated in the quarters, etc.). Expected points is
therefore the sum of each block's expectation, and each block is maximized on its
own — so the EV-max sheet is deliberately not internally consistent.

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
