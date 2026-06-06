"""Sanity checks on the WC2026 spec (uses the bundled Elo cache)."""

from soccerpredict import wc2026, tournament as T


def test_spec_has_48_teams_in_12_groups_of_4():
    spec = wc2026.build_spec()
    assert set(spec.groups) == set(T.GROUP_LABELS)
    assert all(len(v) == 4 for v in spec.groups.values())
    assert len(spec.teams) == 48
    assert len(set(spec.teams)) == 48  # no duplicates


def test_every_team_has_a_rating_and_a_name():
    spec = wc2026.build_spec()
    for code in spec.teams:
        assert spec.elos[code] > 0
        assert spec.names[code]


def test_hosts_carry_home_advantage():
    spec = wc2026.build_spec(host_bonus=70.0)
    for host in wc2026.HOSTS:
        assert spec.home_adv[host] == 70.0
