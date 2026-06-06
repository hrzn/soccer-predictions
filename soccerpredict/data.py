"""Fetch and cache national-team Elo ratings from eloratings.net.

This replaces the defunct kickoff.ai feed. eloratings.net publishes plain TSV
that anyone can download:

* ``World.tsv``   - current ranking; the columns we use are the 2-letter team
  code (column 3) and the current Elo rating (column 4).
* ``en.teams.tsv`` - maps each 2-letter code to its country name(s).

Ratings are cached under ``data/elo/`` as **dated snapshots**
(``elo_<version>.csv``, where ``version`` defaults to the fetch date). Snapshots
are never silently overwritten, so re-running the fetch for a future tournament
adds a new file and leaves earlier ones (e.g. the WC2026 ratings) untouched. A
tournament spec can pin the exact snapshot it was built from for reproducibility.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
from pathlib import Path

WORLD_URL = "https://www.eloratings.net/World.tsv"
TEAMS_URL = "https://www.eloratings.net/en.teams.tsv"

#: Directory holding the dated rating snapshots.
ELO_DIR = Path(__file__).resolve().parent.parent / "data" / "elo"


# ----------------------------------------------------------------- parsing
def parse_world_tsv(text: str) -> dict[str, int]:
    """Parse ``World.tsv`` into ``{team_code: current_elo}``."""
    table: dict[str, int] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) < 4:
            continue
        code, elo = cols[2], cols[3]
        try:
            table[code] = int(elo)
        except ValueError:
            continue
    return table


def parse_teams_tsv(text: str) -> dict[str, str]:
    """Parse ``en.teams.tsv`` into ``{team_code: primary_name}``.

    Pseudo-codes ending in ``_loc`` are venue strings ("in the Bahamas"), not
    teams, and are skipped.
    """
    names: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) < 2 or cols[0].endswith("_loc"):
            continue
        names[cols[0]] = cols[1]
    return names


def elos_for(table: dict[str, int], codes) -> dict[str, float]:
    """Return ``{code: elo}`` for the requested codes, raising on any missing."""
    missing = [c for c in codes if c not in table]
    if missing:
        raise KeyError(f"Elo ratings missing for: {missing}")
    return {c: float(table[c]) for c in codes}


# ----------------------------------------------------------------- versioned cache
def _snapshot_path(version: str, elo_dir: Path | str = ELO_DIR) -> Path:
    return Path(elo_dir) / f"elo_{version}.csv"


def available_versions(elo_dir: Path | str = ELO_DIR) -> list[str]:
    """All cached snapshot versions, oldest first (ISO dates sort chronologically)."""
    elo_dir = Path(elo_dir)
    if not elo_dir.exists():
        return []
    return sorted(p.stem[len("elo_"):] for p in elo_dir.glob("elo_*.csv"))


def latest_version(elo_dir: Path | str = ELO_DIR) -> str:
    """The most recent cached snapshot version."""
    versions = available_versions(elo_dir)
    if not versions:
        raise FileNotFoundError(
            f"no Elo snapshots in {elo_dir} - run `fetch-elo` (or data.fetch_elo_ratings) once online."
        )
    return versions[-1]


def save_cache(elos: dict[str, int], names: dict[str, str], version: str,
               elo_dir: Path | str = ELO_DIR, overwrite: bool = False) -> Path:
    """Write a dated snapshot. Refuses to clobber an existing version unless
    ``overwrite`` is set, so previous tournaments' data is preserved."""
    path = _snapshot_path(version, elo_dir)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"{path} already exists; pass overwrite=True to replace this snapshot."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["code", "name", "elo"])
        for code in sorted(elos, key=lambda c: -elos[c]):
            writer.writerow([code, names.get(code, code), elos[code]])
    return path


def load_cache(version: str | None = None, elo_dir: Path | str = ELO_DIR):
    """Load a cached snapshot, returning ``(elos, names)``.

    ``version`` defaults to the most recent snapshot. Pin an explicit version to
    keep a tournament's results reproducible across later re-fetches.
    """
    version = version or latest_version(elo_dir)
    path = _snapshot_path(version, elo_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; available versions: {available_versions(elo_dir)}"
        )
    elos: dict[str, float] = {}
    names: dict[str, str] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            elos[row["code"]] = float(row["elo"])
            names[row["code"]] = row["name"]
    return elos, names


# ----------------------------------------------------------------- network
def fetch_elo_ratings(version: str | None = None, elo_dir: Path | str = ELO_DIR,
                      overwrite: bool = False, write: bool = True):
    """Download current Elo ratings + names from eloratings.net.

    Saves them as a dated snapshot (``version`` defaults to today's date) and
    returns ``(elos, names)``. Will not overwrite an existing snapshot for the
    same version unless ``overwrite`` is set.
    """
    import requests  # imported lazily so the package imports without network deps

    version = version or _dt.date.today().isoformat()
    world = requests.get(WORLD_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    world.raise_for_status()
    teams = requests.get(TEAMS_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    teams.raise_for_status()

    elos = parse_world_tsv(world.text)
    names = parse_teams_tsv(teams.text)
    if write:
        save_cache(elos, names, version, elo_dir, overwrite=overwrite)
    return elos, names


def main(argv=None) -> None:
    """``fetch-elo`` console script: download a new dated Elo snapshot."""
    parser = argparse.ArgumentParser(description="Fetch a dated Elo-ratings snapshot.")
    parser.add_argument("--version", help="snapshot label (default: today's date)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the snapshot if this version already exists")
    parser.add_argument("--list", action="store_true",
                        help="list cached snapshot versions and exit")
    args = parser.parse_args(argv)

    if args.list:
        print("\n".join(available_versions()) or "(no snapshots yet)")
        return
    elos, _ = fetch_elo_ratings(version=args.version, overwrite=args.overwrite)
    version = args.version or _dt.date.today().isoformat()
    print(f"saved {len(elos)} ratings to {_snapshot_path(version)}")
