"""Tests for parsing eloratings.net data (network fetch is not exercised)."""

import pytest

from soccerpredict import data


WORLD_SAMPLE = "\n".join([
    "1\t1\tES\t2155\t1\t2189\t7\t1946",
    "2\t2\tAR\t2113\t1\t2172\t5\t1987",
    "3\t3\tFR\t2062\t1\t2135\t16\t1795",
])

TEAMS_SAMPLE = "\n".join([
    "ES\tSpain",
    "AR\tArgentina",
    "FR\tFrance\tFrance (alt)",
    "BS_loc\tin the Bahamas",
])


def test_parse_world_extracts_code_and_elo():
    table = data.parse_world_tsv(WORLD_SAMPLE)
    assert table["ES"] == 2155
    assert table["AR"] == 2113
    assert table["FR"] == 2062
    assert len(table) == 3


def test_parse_teams_maps_code_to_primary_name():
    names = data.parse_teams_tsv(TEAMS_SAMPLE)
    assert names["ES"] == "Spain"
    assert names["FR"] == "France"  # first/primary name only


def test_parse_teams_skips_location_pseudo_codes():
    names = data.parse_teams_tsv(TEAMS_SAMPLE)
    assert "BS_loc" not in names  # "_loc" entries are venue strings, not teams


def test_elos_for_selected_teams():
    table = data.parse_world_tsv(WORLD_SAMPLE)
    sub = data.elos_for(table, ["ES", "FR"])
    assert sub == {"ES": 2155.0, "FR": 2062.0}


def test_elos_for_raises_on_missing_code():
    table = data.parse_world_tsv(WORLD_SAMPLE)
    try:
        data.elos_for(table, ["XX"])
    except KeyError as e:
        assert "XX" in str(e)
    else:
        raise AssertionError("expected KeyError for unknown code")


# ----------------------------------------------------------------- versioned cache
def test_save_and_load_specific_version(tmp_path):
    data.save_cache({"ES": 2155}, {"ES": "Spain"}, "2026-06-06", elo_dir=tmp_path)
    elos, names = data.load_cache("2026-06-06", elo_dir=tmp_path)
    assert elos["ES"] == 2155.0
    assert names["ES"] == "Spain"


def test_available_versions_sorted_oldest_first(tmp_path):
    for v in ["2027-01-01", "2026-06-06", "2026-12-01"]:
        data.save_cache({"ES": 2155}, {}, v, elo_dir=tmp_path)
    assert data.available_versions(tmp_path) == ["2026-06-06", "2026-12-01", "2027-01-01"]


def test_load_cache_defaults_to_latest_version(tmp_path):
    data.save_cache({"ES": 2155}, {}, "2026-06-06", elo_dir=tmp_path)
    data.save_cache({"ES": 2200}, {}, "2030-01-01", elo_dir=tmp_path)
    assert data.latest_version(tmp_path) == "2030-01-01"
    assert data.load_cache(elo_dir=tmp_path)[0]["ES"] == 2200.0


def test_save_cache_refuses_to_overwrite_existing_version(tmp_path):
    data.save_cache({"ES": 2155}, {}, "2026-06-06", elo_dir=tmp_path)
    with pytest.raises(FileExistsError):
        data.save_cache({"ES": 1}, {}, "2026-06-06", elo_dir=tmp_path)
    # explicit overwrite is allowed
    data.save_cache({"ES": 1}, {}, "2026-06-06", elo_dir=tmp_path, overwrite=True)
    assert data.load_cache("2026-06-06", elo_dir=tmp_path)[0]["ES"] == 1.0


def test_new_fetch_date_preserves_earlier_snapshot(tmp_path):
    # The key guarantee: re-running for a future tournament keeps 2026 intact.
    data.save_cache({"ES": 2155}, {}, "2026-06-06", elo_dir=tmp_path)
    data.save_cache({"ES": 9999}, {}, "2027-09-01", elo_dir=tmp_path)  # next cup
    assert data.load_cache("2026-06-06", elo_dir=tmp_path)[0]["ES"] == 2155.0


def test_load_cache_errors_clearly_for_missing_version(tmp_path):
    data.save_cache({"ES": 2155}, {}, "2026-06-06", elo_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        data.load_cache("1999-01-01", elo_dir=tmp_path)
