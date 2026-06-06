"""The 2026 World Cup, encoded for simulation.

Groups follow the **official FIFA final draw** (Washington D.C., 5 Dec 2025) --
deliberately *not* the betting system's reference sheet, which contains transcription errors.
Team codes are eloratings.net 2-letter codes; ratings are read from a pinned dated
Elo snapshot (see :data:`ELO_VERSION`) so results stay reproducible even after a
later ``fetch-elo`` adds newer snapshots for the next tournament.
"""

from __future__ import annotations

from . import data
from .tournament import TournamentSpec

# Official final-draw groups (eloratings.net codes).
GROUPS = {
    "A": ["MX", "ZA", "KR", "CZ"],   # Mexico, South Africa, South Korea, Czechia
    "B": ["CA", "BA", "QA", "CH"],   # Canada, Bosnia-H., Qatar, Switzerland
    "C": ["BR", "MA", "HT", "SQ"],   # Brazil, Morocco, Haiti, Scotland
    "D": ["US", "PY", "AU", "TR"],   # USA, Paraguay, Australia, Turkey
    "E": ["DE", "CW", "CI", "EC"],   # Germany, Curacao, Ivory Coast, Ecuador
    "F": ["NL", "JP", "SE", "TN"],   # Netherlands, Japan, Sweden, Tunisia
    "G": ["BE", "EG", "IR", "NZ"],   # Belgium, Egypt, Iran, New Zealand
    "H": ["ES", "CV", "SA", "UY"],   # Spain, Cape Verde, Saudi Arabia, Uruguay
    "I": ["FR", "SN", "IQ", "NO"],   # France, Senegal, Iraq, Norway
    "J": ["AR", "DZ", "AT", "JO"],   # Argentina, Algeria, Austria, Jordan
    "K": ["PT", "CD", "UZ", "CO"],   # Portugal, DR Congo, Uzbekistan, Colombia
    "L": ["EN", "HR", "GH", "PA"],   # England, Croatia, Ghana, Panama
}

# Clean display names (independent of the CSV's encoding quirks).
NAMES = {
    "MX": "Mexico", "ZA": "South Africa", "KR": "South Korea", "CZ": "Czechia",
    "CA": "Canada", "BA": "Bosnia-Herz.", "QA": "Qatar", "CH": "Switzerland",
    "BR": "Brazil", "MA": "Morocco", "HT": "Haiti", "SQ": "Scotland",
    "US": "USA", "PY": "Paraguay", "AU": "Australia", "TR": "Turkey",
    "DE": "Germany", "CW": "Curacao", "CI": "Ivory Coast", "EC": "Ecuador",
    "NL": "Netherlands", "JP": "Japan", "SE": "Sweden", "TN": "Tunisia",
    "BE": "Belgium", "EG": "Egypt", "IR": "Iran", "NZ": "New Zealand",
    "ES": "Spain", "CV": "Cape Verde", "SA": "Saudi Arabia", "UY": "Uruguay",
    "FR": "France", "SN": "Senegal", "IQ": "Iraq", "NO": "Norway",
    "AR": "Argentina", "DZ": "Algeria", "AT": "Austria", "JO": "Jordan",
    "PT": "Portugal", "CD": "DR Congo", "UZ": "Uzbekistan", "CO": "Colombia",
    "EN": "England", "HR": "Croatia", "GH": "Ghana", "PA": "Panama",
}

# UEFA (European) members - used for the "European teams in the semis" bonus.
EUROPE = {"ES", "FR", "EN", "HR", "DE", "NL", "PT", "BE", "CH", "NO", "SE",
          "AT", "SQ", "CZ", "BA"}

# Co-hosts get a group-stage home-field Elo bonus.
HOSTS = {"US", "MX", "CA"}

# Pinned Elo snapshot this spec is built from (keeps WC2026 results reproducible).
ELO_VERSION = "2026-06-06"


def build_spec(host_bonus: float = 70.0,
               elo_version: str = ELO_VERSION) -> TournamentSpec:
    """Construct the WC2026 :class:`TournamentSpec` from a pinned Elo snapshot."""
    all_elos, _ = data.load_cache(elo_version)
    codes = [c for g in GROUPS.values() for c in g]
    elos = data.elos_for(all_elos, codes)
    continents = {c: ("Europe" if c in EUROPE else "Other") for c in codes}
    home_adv = {c: host_bonus for c in HOSTS}
    return TournamentSpec(
        names=NAMES, elos=elos, groups=GROUPS,
        continents=continents, home_adv=home_adv,
    )
