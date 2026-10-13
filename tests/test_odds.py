"""Tests for the odds module's offline parts.

No network and no browser: URL construction, the robots guard, slug mapping,
cache freshness and the paste fallback. The scraping itself can't be unit
tested without hitting the site, which is exactly what these tests exist to
avoid needing.
"""

import json
from datetime import datetime, timedelta, timezone

import pytest

from src import odds as odds_mod
from src.odds import (
    OddsBlocked, _looks_like_challenge, assert_robots_allowed, cache_read,
    cache_write, match_url, parse_paste_file, parse_pasted_ladder, team_slug,
)


# ── URL construction ─────────────────────────────────────────────────────

def test_match_url_includes_the_league_segment():
    """Regression: an earlier version omitted the league and 404'd on a page
    that exists. This is the exact URL Jon supplied."""
    assert match_url("West Ham", "QPR", "E1") == (
        "https://www.oddschecker.com/football/english/championship/"
        "west-ham-v-qpr/winner"
    )


def test_match_url_maps_each_league_in_scope():
    assert "/championship/" in match_url("Derby", "Wrexham", "E1")
    assert "/league-1/" in match_url("Mansfield", "Bromley", "E2")
    assert "/league-2/" in match_url("York", "Northampton", "E3")


def test_match_url_rejects_unknown_division():
    """E0 is in the model but not in the betting scope, so no path is mapped.
    Fail loudly rather than build a URL that 404s."""
    with pytest.raises(ValueError, match="no oddschecker league path"):
        match_url("Arsenal", "Chelsea", "E0")


# ── Slugs ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,slug", [
    ("Sheffield United", "sheffield-utd"),
    ("Sheffield Weds", "sheffield-wed"),
    ("Milton Keynes Dons", "mk-dons"),
    ("Bristol Rvs", "bristol-rovers"),
    ("Peterboro", "peterborough"),
    ("Oldham", "oldham"),
    ("Crawley Town", "crawley-town"),
    ("Nott'm Forest", "nottingham-forest"),
])
def test_team_slug(name, slug):
    assert team_slug(name) == slug


def test_team_slug_strips_punctuation_for_unmapped_names():
    """Dots and apostrophes are removed rather than turned into separators, so
    'A.F.C.' collapses to 'afc' the way oddschecker writes it."""
    assert team_slug("A.F.C. Example Town") == "afc-example-town"
    assert team_slug("Nott'm Forest Res") == "nottm-forest-res"


# ── robots guard ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [
    "https://www.oddschecker.com/football/x-v-y/view-all-markets/",
    "https://www.oddschecker.com/ajax-page/something",
    "https://www.oddschecker.com/search?q=corners",
])
def test_robots_guard_refuses_disallowed_paths(bad):
    """These are the cheap bulk routes robots.txt forbids. The guard exists so
    compliance doesn't depend on remembering."""
    with pytest.raises(ValueError, match="robots.txt"):
        assert_robots_allowed(bad)


def test_robots_guard_allows_a_match_page():
    assert_robots_allowed(match_url("West Ham", "QPR", "E1"))


# ── Challenge detection ──────────────────────────────────────────────────

def test_detects_cloudflare_interstitial():
    assert _looks_like_challenge("<html><title>Just a moment...</title>")
    assert _looks_like_challenge('<div id="cf-browser-verification">')


def test_does_not_flag_a_real_page_as_a_challenge():
    assert not _looks_like_challenge(
        "<html><title>West Ham vs QPR Betting Odds | Oddschecker</title>")


# ── Cache ────────────────────────────────────────────────────────────────

def test_cache_round_trip_and_freshness(tmp_path, monkeypatch):
    monkeypatch.setattr(odds_mod, "ODDS_CACHE_DIR", tmp_path)
    url = "https://www.oddschecker.com/football/english/championship/a-v-b/winner"
    cache_write(url, "<html>hello</html>")

    hit = cache_read(url, ttl_minutes=90)
    assert hit is not None
    assert hit["html"] == "<html>hello</html>"
    assert hit["stale"] is False


def test_stale_cache_is_reported_but_kept(tmp_path, monkeypatch):
    """A stale entry is the fallback when a later run is blocked, so it must
    be flagged rather than deleted."""
    monkeypatch.setattr(odds_mod, "ODDS_CACHE_DIR", tmp_path)
    url = "https://www.oddschecker.com/football/english/championship/a-v-b/winner"
    cache_write(url, "<html>old</html>")

    # Backdate the stored timestamp.
    path = next(tmp_path.glob("*.json"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["fetched_at"] = (
        datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
    path.write_text(json.dumps(payload), encoding="utf-8")

    hit = cache_read(url, ttl_minutes=90)
    assert hit["stale"] is True
    assert hit["html"] == "<html>old</html>"
    assert path.exists()


def test_cache_miss_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(odds_mod, "ODDS_CACHE_DIR", tmp_path)
    assert cache_read("https://www.oddschecker.com/nothing/here") is None


# ── Paste fallback ───────────────────────────────────────────────────────

def test_paste_takes_the_best_price_not_the_first():
    """The whole argument for best price: 11/10 beats bet365's 10/11 on the
    identical selection, and the parser must prefer it even when bet365's
    price is listed second."""
    rows = parse_pasted_ladder(
        "West Ham -2 10/11 bet365 11/10 BoyleSports", "West Ham", "QPR")
    assert len(rows) == 1
    assert rows[0]["best_decimal"] == pytest.approx(2.10)
    assert rows[0]["bookmaker"] == "BoyleSports"
    assert rows[0]["n_prices"] == 2


def test_paste_assigns_sides_correctly():
    rows = parse_pasted_ladder(
        "West Ham -2 11/10\nQPR +2 10/11", "West Ham", "QPR")
    sides = {r["side"]: r["line"] for r in rows}
    assert sides == {"home": -2.0, "away": 2.0}


def test_paste_handles_half_lines_and_evens():
    rows = parse_pasted_ladder("West Ham -2.5 evs Coral", "West Ham", "QPR")
    assert rows[0]["line"] == pytest.approx(-2.5)
    assert rows[0]["best_decimal"] == pytest.approx(2.0)


# ── Multi-fixture paste file ─────────────────────────────────────────────

FIXTURES = [("West Ham", "QPR"), ("Derby", "Wrexham"),
            ("Sheffield United", "Lincoln")]


def test_paste_file_maps_both_handicaps_of_a_pair_to_one_row():
    """A pair prints as "home -2" and "away +2"; both belong to row +2, which
    is what lets a single signed ladder show both sides."""
    text = """
West Ham v QPR
West Ham
-2    11/10
QPR
+2    10/11
"""
    odds = parse_paste_file(text, FIXTURES)
    got = odds[("West Ham", "QPR")]
    assert set(got) == {("home", 2.0), ("away", 2.0)}
    assert got[("home", 2.0)][0] == pytest.approx(2.10)
    assert got[("away", 2.0)][0] == pytest.approx(1.909091, abs=1e-5)


def test_paste_file_column_form():
    text = """
West Ham v QPR
West Ham
-2    11/10
-2.5  6/4
"""
    odds = parse_paste_file(text, FIXTURES)
    got = odds[("West Ham", "QPR")]
    assert got[("home", 2.0)][0] == pytest.approx(2.10)
    assert got[("home", 2.5)][0] == pytest.approx(2.50)


def test_paste_file_inline_form():
    text = """
Derby v Wrexham
Derby -1 5/6 bet365
Wrexham +1 11/10 Coral
"""
    odds = parse_paste_file(text, FIXTURES)
    got = odds[("Derby", "Wrexham")]
    assert got[("home", 1.0)] == (pytest.approx(1.833333, abs=1e-5), "bet365")
    assert got[("away", 1.0)] == (pytest.approx(2.10), "Coral")


def test_paste_file_handles_several_fixtures():
    text = """
West Ham v QPR
West Ham -2 11/10

Derby v Wrexham
Derby -1 5/6
"""
    odds = parse_paste_file(text, FIXTURES)
    assert set(odds) == {("West Ham", "QPR"), ("Derby", "Wrexham")}


def test_paste_file_takes_best_of_several_prices_on_one_row():
    """Pasting a whole row of bookmakers must yield the best price, not the
    leftmost -- that is the entire reason for preferring best price."""
    text = """
West Ham v QPR
West Ham -2 10/11 bet365 11/10 BoyleSports 1/1 Coral
"""
    odds = parse_paste_file(text, FIXTURES)
    decimal, book = odds[("West Ham", "QPR")][("home", 2.0)]
    assert decimal == pytest.approx(2.10)
    assert book == "BoyleSports"


def test_paste_file_accepts_oddschecker_team_spellings():
    """'Sheffield Utd' is oddschecker's name; the fixture is football-data's
    'Sheffield United'. Slug comparison must bridge them, inline too."""
    text = """
Sheffield Utd v Lincoln
Sheffield Utd -1 5/6
"""
    odds = parse_paste_file(text, FIXTURES)
    assert set(odds) == {("Sheffield United", "Lincoln")}
    assert ("home", 1.0) in odds[("Sheffield United", "Lincoln")]


def test_paste_file_accepts_decimal_prices():
    text = """
Derby v Wrexham
Derby -1 2.10
"""
    odds = parse_paste_file(text, FIXTURES)
    assert odds[("Derby", "Wrexham")][("home", 1.0)][0] == pytest.approx(2.10)


def test_paste_file_skips_unfilled_template_rows_silently(caplog):
    """A generated sheet has hundreds of bare handicaps. Warning on each would
    bury the real warnings."""
    text = """
West Ham v QPR
West Ham
-3
-2
-1
"""
    with caplog.at_level("WARNING"):
        odds = parse_paste_file(text, FIXTURES)
    assert odds == {("West Ham", "QPR"): {}}
    assert "ignored unrecognised line" not in caplog.text


def test_paste_file_ignores_comments_and_unknown_fixtures():
    text = """
# a comment
Arsenal v Chelsea
Arsenal -1 5/6
West Ham v QPR
West Ham -2 11/10
"""
    odds = parse_paste_file(text, FIXTURES)
    # Arsenal v Chelsea is not in the fixture list, so its block is dropped
    # rather than silently attached to another fixture.
    assert set(odds) == {("West Ham", "QPR")}
    assert len(odds[("West Ham", "QPR")]) == 1


def test_paste_file_empty_input_is_not_an_error():
    assert parse_paste_file("", FIXTURES) == {}
    assert parse_paste_file("# only a comment", FIXTURES) == {}


def test_paste_ignores_unrecognised_lines():
    rows = parse_pasted_ladder(
        "garbage\n\nWest Ham -1 2/1\nTotal Corners 10.5 5/6",
        "West Ham", "QPR")
    assert len(rows) == 1
    assert rows[0]["line"] == -1.0
