"""Tests for handicap pricing.

These are the tests that stop money being lost quietly. Two classes of bug
they exist to catch:

  * treating a push as a loss, which overstates fair odds on whole lines and
    suppresses real value;
  * getting the home/away sign the wrong way round, which bets the opposite
    side of the market while looking perfectly plausible.

The distributions here are hand-built so every expected number can be
verified by arithmetic rather than by trusting the model.
"""

import numpy as np
import pandas as pd
import pytest

from src.betting import (
    Settlement, book_percentage, decimal_to_fractional, fractional_to_decimal,
    monotonicity_violations, price_line, price_ladder, settle_line,
    suspect_lines,
)


def make_table(mass: dict[int, float]) -> pd.DataFrame:
    """Bucket table in predict_match's shape from {diff: probability}."""
    labels = [str(k) if k <= 0 else f"+{k}" for k in sorted(mass)]
    probs = [mass[k] for k in sorted(mass)]
    return pd.DataFrame({"probability": probs}, index=pd.Index(labels, name="bucket"))


# ── Fractional/decimal conversion ────────────────────────────────────────

@pytest.mark.parametrize("frac,dec", [
    ("11/10", 2.10),    # best price on West Ham -2 per the oddschecker page
    ("10/11", 1.909091),  # bet365's price on the same selection
    ("1/1", 2.0),
    ("evs", 2.0),
    ("7/1", 8.0),
    ("2/5", 1.4),
])
def test_fractional_to_decimal(frac, dec):
    assert fractional_to_decimal(frac) == pytest.approx(dec, abs=1e-6)


def test_best_price_is_materially_better_than_one_book():
    """The reason best price is taken rather than bet365's: 11/10 vs 10/11 is
    a 10% better payout on the identical selection."""
    best = fractional_to_decimal("11/10")
    b365 = fractional_to_decimal("10/11")
    assert best / b365 == pytest.approx(1.10, abs=0.005)


def test_decimal_to_fractional_roundtrips():
    for frac in ("11/10", "10/11", "7/1", "2/5"):
        assert fractional_to_decimal(decimal_to_fractional(
            fractional_to_decimal(frac))) == pytest.approx(
                fractional_to_decimal(frac), abs=1e-6)


# ── Settlement invariants ────────────────────────────────────────────────

def test_settlement_rejects_probabilities_not_summing_to_one():
    with pytest.raises(ValueError, match="must sum to 1"):
        Settlement(p_win=0.5, p_push=0.1, p_lose=0.1)


def test_fair_odds_removes_the_push_not_counts_it_as_a_loss():
    """The central piece of maths. With W=0.4, P=0.2, L=0.4 the fair price is
    (0.4+0.4)/0.4 = 2.0, NOT 1/0.4 = 2.5. Treating the push as a loss would
    demand 2.5 and reject a genuinely fair 2.0."""
    s = Settlement(p_win=0.4, p_push=0.2, p_lose=0.4)
    assert s.fair_decimal_odds == pytest.approx(2.0)
    assert s.fair_decimal_odds != pytest.approx(1.0 / 0.4)
    assert s.fair_probability == pytest.approx(0.5)


def test_half_line_fair_odds_is_plain_inverse():
    """With no push, (W+L)/W collapses to 1/W, so half lines need no special
    case and the same code path must give the plain answer."""
    s = Settlement(p_win=0.4, p_push=0.0, p_lose=0.6)
    assert s.fair_decimal_odds == pytest.approx(1.0 / 0.4)


def test_ev_is_zero_at_fair_odds_including_a_push():
    s = Settlement(p_win=0.4, p_push=0.2, p_lose=0.4)
    assert s.expected_value(s.fair_decimal_odds) == pytest.approx(0.0, abs=1e-12)


def test_ev_positive_above_fair_negative_below():
    s = Settlement(p_win=0.4, p_push=0.2, p_lose=0.4)
    assert s.expected_value(s.fair_decimal_odds * 1.1) > 0
    assert s.expected_value(s.fair_decimal_odds * 0.9) < 0


def test_push_returns_the_stake_not_a_loss():
    """A selection that can only push or win must never have negative EV at
    any price above 1.0 -- if pushes were scored as losses it would."""
    s = Settlement(p_win=0.5, p_push=0.5, p_lose=0.0)
    assert s.expected_value(1.01) > 0
    assert s.fair_decimal_odds == pytest.approx(1.0)


# ── Line resolution: whole lines push ────────────────────────────────────

def test_whole_line_pushes_on_exact_diff():
    """Home -2 with diff == 2: stake returned. Hand-checked -- win is diff>=3
    (0.2+0.1), push is diff==2 (0.3), lose is diff<=1 (0.4)."""
    table = make_table({0: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})
    s = settle_line(table, line=-2.0, on_home=True)
    assert s.p_win == pytest.approx(0.3)
    assert s.p_push == pytest.approx(0.3)
    assert s.p_lose == pytest.approx(0.4)
    assert s.is_push_possible


def test_half_line_never_pushes():
    table = make_table({0: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})
    s = settle_line(table, line=-2.5, on_home=True)
    assert s.p_push == 0.0
    assert s.p_win == pytest.approx(0.3)   # diff >= 3
    assert s.p_lose == pytest.approx(0.7)


def test_zero_line_pushes_on_a_draw():
    table = make_table({-1: 0.3, 0: 0.4, 1: 0.3})
    s = settle_line(table, line=0.0, on_home=True)
    assert s.p_win == pytest.approx(0.3)
    assert s.p_push == pytest.approx(0.4)
    assert s.p_lose == pytest.approx(0.3)


# ── Line resolution: the sign convention ─────────────────────────────────

def test_away_side_is_mirrored_not_duplicated():
    """Away +2 must win when the away team loses by fewer than 2 corners, i.e.
    diff < 2. Getting this wrong bets the opposite side of the market."""
    table = make_table({-1: 0.2, 0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2})
    s = settle_line(table, line=+2.0, on_home=False)
    # away margin = -diff + 2 > 0  <=>  diff < 2  -> buckets -1, 0, 1
    assert s.p_win == pytest.approx(0.6)
    assert s.p_push == pytest.approx(0.2)   # diff == 2
    assert s.p_lose == pytest.approx(0.2)   # diff == 3


def test_home_and_away_on_the_same_line_are_complementary():
    """Home -L and Away +L are opposite sides of one market: the winner of one
    is the loser of the other, and they share the same push."""
    table = make_table({-2: 0.1, -1: 0.15, 0: 0.2, 1: 0.2, 2: 0.2, 3: 0.15})
    for line in (1.0, 2.0, 1.5, 2.5):
        home = settle_line(table, line=-line, on_home=True)
        away = settle_line(table, line=+line, on_home=False)
        assert home.p_win == pytest.approx(away.p_lose)
        assert home.p_lose == pytest.approx(away.p_win)
        assert home.p_push == pytest.approx(away.p_push)


def test_every_line_sums_to_one():
    """Required by the plan: selection probabilities for a line sum to 1."""
    table = make_table({-3: 0.05, -2: 0.1, -1: 0.15, 0: 0.2,
                        1: 0.2, 2: 0.15, 3: 0.1, 4: 0.05})
    for line in np.arange(-3.0, 3.5, 0.5):
        for on_home in (True, False):
            s = settle_line(table, line=line, on_home=on_home)
            assert s.p_win + s.p_push + s.p_lose == pytest.approx(1.0)


def test_rejects_table_that_does_not_sum_to_one():
    bad = pd.DataFrame({"probability": [0.3, 0.3]},
                       index=pd.Index(["0", "+1"], name="bucket"))
    with pytest.raises(ValueError, match="sum to"):
        settle_line(bad, line=-1.0, on_home=True)


def test_line_inside_open_tail_bucket_is_refused():
    """A line landing inside '>=+9' cannot be resolved -- the mass there is
    open-ended. Refuse rather than silently approximate."""
    table = pd.DataFrame(
        {"probability": [0.5, 0.5]},
        index=pd.Index(["<=-9", ">=+9"], name="bucket"))
    with pytest.raises(ValueError, match="open-ended"):
        settle_line(table, line=-10.0, on_home=True)


# ── Value flagging direction ─────────────────────────────────────────────

def test_value_fires_when_price_is_longer_than_fair_and_not_the_reverse():
    """The direction Jon confirmed: flag when the available price is LONGER
    than model fair odds. The reverse would surface losing bets."""
    table = make_table({0: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})
    fair = price_line(table, -2.0, on_home=True)["fair_decimal"]

    longer = price_line(table, -2.0, True, best_decimal=fair * 1.2)
    shorter = price_line(table, -2.0, True, best_decimal=fair * 0.8)

    assert longer["value"] is True
    assert longer["ev_per_1"] > 0
    assert longer["edge_pct"] == pytest.approx(20.0, abs=1e-6)

    assert shorter["value"] is False
    assert shorter["ev_per_1"] < 0
    assert shorter["edge_pct"] < 0


def test_worked_example_from_the_oddschecker_page():
    """West Ham -2: best price 11/10 (2.10) vs bet365 10/11 (1.909). Build a
    distribution whose fair price sits between the two, and confirm the same
    selection is value at best price and not at bet365's -- which is the whole
    argument for taking best price."""
    # W=0.45, P=0.10, L=0.45 -> fair = (0.45+0.45)/0.45 = 2.0
    table = make_table({0: 0.45, 2: 0.10, 3: 0.45})
    row_best = price_line(table, -2.0, True,
                          fractional_to_decimal("11/10"), "BoyleSports")
    row_b365 = price_line(table, -2.0, True,
                          fractional_to_decimal("10/11"), "bet365")

    assert row_best["fair_decimal"] == pytest.approx(2.0)
    assert row_best["value"] is True
    assert row_b365["value"] is False
    assert row_best["bookmaker"] == "BoyleSports"


# ── Monotonicity guard ───────────────────────────────────────────────────

def test_monotonic_ladder_has_no_violations():
    """A sane ladder: more generous handicap, shorter price."""
    entries = [
        {"side": "home", "line": -2.0, "best_decimal": 2.60},
        {"side": "home", "line": -1.0, "best_decimal": 2.00},
        {"side": "home", "line": 0.0, "best_decimal": 1.60},
        {"side": "home", "line": 1.0, "best_decimal": 1.30},
    ]
    assert monotonicity_violations(entries) == []
    assert suspect_lines(entries) == set()


def test_detects_the_real_inversion_found_on_2026_10_09():
    """These are the actual scraped QPR prices that produced a fictional +30%
    flag: +3 longer than +2.5, and +4 longer than +3.5. A bigger head start
    cannot pay more, so the line/price pairing must be wrong."""
    entries = [
        {"side": "away", "line": 5.0, "best_decimal": 1.350},
        {"side": "away", "line": 3.5, "best_decimal": 1.455},
        {"side": "away", "line": 4.0, "best_decimal": 1.533},
        {"side": "away", "line": 2.5, "best_decimal": 1.727},
        {"side": "away", "line": 3.0, "best_decimal": 1.833},
    ]
    violations = monotonicity_violations(entries)
    assert len(violations) == 2
    # Both members of each inverted pair are distrusted: the inversion says
    # one is wrong without saying which.
    assert suspect_lines(entries) == {
        ("away", 2.5), ("away", 3.0), ("away", 3.5), ("away", 4.0)}


def test_sides_are_checked_independently():
    """A clean home ladder must not be condemned by a broken away one."""
    entries = [
        {"side": "home", "line": -1.0, "best_decimal": 2.00},
        {"side": "home", "line": 0.0, "best_decimal": 1.60},
        {"side": "away", "line": 2.5, "best_decimal": 1.70},
        {"side": "away", "line": 3.0, "best_decimal": 1.90},
    ]
    assert suspect_lines(entries) == {("away", 2.5), ("away", 3.0)}


def test_equal_prices_are_not_a_violation():
    """Adjacent lines can legitimately share a price."""
    entries = [
        {"side": "home", "line": -1.0, "best_decimal": 1.80},
        {"side": "home", "line": 0.0, "best_decimal": 1.80},
    ]
    assert monotonicity_violations(entries) == []


def test_unpriced_entries_are_ignored():
    entries = [
        {"side": "home", "line": -1.0, "best_decimal": 2.00},
        {"side": "home", "line": 0.0, "best_decimal": None},
        {"side": "home", "line": 1.0, "best_decimal": 1.30},
    ]
    assert monotonicity_violations(entries) == []


# ── Book percentage ──────────────────────────────────────────────────────

def test_book_percentage_detects_margin_and_arbitrage():
    assert book_percentage([2.0, 2.0]) == pytest.approx(1.0)
    assert book_percentage([1.8, 1.8]) > 1.0          # bookmaker margin
    assert book_percentage([2.2, 2.2]) < 1.0          # arbitrage


# ── Ladder ───────────────────────────────────────────────────────────────

def test_price_ladder_covers_both_sides_and_skips_unresolvable():
    table = make_table({-3: 0.05, -2: 0.1, -1: 0.15, 0: 0.2,
                        1: 0.2, 2: 0.15, 3: 0.1, 4: 0.05})
    lines = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    df = price_ladder(table, lines)
    assert set(df["side"]) == {"home", "away"}
    assert len(df) == 2 * len(lines)
    assert (df["p_win"] + df["p_push"] + df["p_lose"]).apply(
        lambda v: abs(v - 1.0) < 1e-9).all()


def test_price_ladder_attaches_prices_to_the_right_selection():
    table = make_table({0: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})
    prices = {("home", -2.0): (2.10, "BoyleSports")}
    df = price_ladder(table, [-2.0, -1.0], prices=prices)
    hit = df[(df["side"] == "home") & (df["line"] == -2.0)].iloc[0]
    assert hit["bookmaker"] == "BoyleSports"
    assert hit["best_decimal"] == pytest.approx(2.10)
    # Everything else has no price attached.
    assert df["bookmaker"].fillna("").eq("").sum() == len(df) - 1
