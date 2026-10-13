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
    price_line, price_ladder, settle_line,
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


# ── Book percentage ──────────────────────────────────────────────────────

def test_book_percentage_detects_margin_and_arbitrage():
    assert book_percentage([2.0, 2.0]) == pytest.approx(1.0)
    assert book_percentage([1.8, 1.8]) > 1.0          # bookmaker margin
    assert book_percentage([2.2, 2.2]) < 1.0          # arbitrage


# ── Ladder ───────────────────────────────────────────────────────────────

def test_ladder_has_one_row_per_line_with_both_sides():
    """No side column: each row carries both selections of that line."""
    table = make_table({-3: 0.05, -2: 0.1, -1: 0.15, 0: 0.2,
                        1: 0.2, 2: 0.15, 3: 0.1, 4: 0.05})
    lines = [-2.0, -1.0, 0.0, 1.0, 2.0]
    df = price_ladder(table, lines)
    assert len(df) == len(lines)
    assert "side" not in df.columns
    assert {"line", "p_home", "p_push", "p_away",
            "fair_home", "fair_away"} <= set(df.columns)
    # Every row is a complete 2-way market plus its push.
    total = df["p_home"] + df["p_push"] + df["p_away"]
    assert (total - 1.0).abs().max() == pytest.approx(0.0, abs=1e-9)


def test_ladder_rows_are_descending_and_whole_lines_push():
    table = make_table({-3: 0.05, -2: 0.1, -1: 0.15, 0: 0.2,
                        1: 0.2, 2: 0.15, 3: 0.1, 4: 0.05})
    df = price_ladder(table, [-1.0, -0.5, 0.0, 0.5, 1.0])
    assert list(df["line"]) == [1.0, 0.5, 0.0, -0.5, -1.0]
    whole = df[df["line"] % 1 == 0]
    half = df[df["line"] % 1 != 0]
    assert (whole["p_push"] > 0).all()
    assert (half["p_push"] == 0).all()


def test_ladder_home_side_shortens_as_the_line_falls():
    """A lower line is easier for the home side, so its price must not rise."""
    table = make_table({-3: 0.05, -2: 0.1, -1: 0.15, 0: 0.2,
                        1: 0.2, 2: 0.15, 3: 0.1, 4: 0.05})
    df = price_ladder(table, [-2.0, -1.0, 0.0, 1.0, 2.0])
    fair = list(df.sort_values("line")["fair_home"])
    assert fair == sorted(fair)      # ascending with the line


def test_ladder_attaches_prices_to_the_right_side_of_the_right_row():
    """Keys are (side, row). 'home -2' and 'away +2' are both row +2."""
    table = make_table({0: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})
    prices = {("home", 2.0): (2.10, "BoyleSports"),
              ("away", 2.0): (1.80, "Coral")}
    df = price_ladder(table, [2.0, 1.0], prices=prices)
    row = df[df["line"] == 2.0].iloc[0]
    assert row["best_home"] == pytest.approx(2.10)
    assert row["book_home"] == "BoyleSports"
    assert row["best_away"] == pytest.approx(1.80)
    assert row["book_away"] == "Coral"
    # The unpriced row carries no price columns populated.
    other = df[df["line"] == 1.0].iloc[0]
    assert pd.isna(other.get("best_home"))


def test_ladder_value_direction_is_longer_than_fair():
    table = make_table({0: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})
    fair = price_ladder(table, [2.0]).iloc[0]["fair_home"]
    longer = price_ladder(table, [2.0],
                          prices={("home", 2.0): (fair * 1.2, "X")}).iloc[0]
    shorter = price_ladder(table, [2.0],
                           prices={("home", 2.0): (fair * 0.8, "X")}).iloc[0]
    assert bool(longer["value_home"]) is True
    assert longer["edge_home"] == pytest.approx(20.0, abs=1e-6)
    assert bool(shorter["value_home"]) is False
