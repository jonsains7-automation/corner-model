"""Corner-handicap pricing: line resolution, push-aware fair odds, value flags.

The whole module exists to get two things right, both of which are easy to get
wrong in ways that lose money silently.

**1. A tie returns the stake** (Jon's confirmed convention), so this is a 2-way
Asian handicap, not the 3-way European kind. A whole-number line can PUSH:

    line type           example        settlement
    half (-2.5, +1.5)   Home -2.5      no push. win iff diff >= 3
    whole (-2, +1, 0)   Home -2        diff == 2 pushes, stake returned

Fair odds must therefore be computed with the push removed from the book:

    fair_decimal = (P(win) + P(lose)) / P(win)   ==   1 / P(win | not push)

Using the naive `1 / P(win)` treats every push as a loss. That overstates fair
odds on exactly the whole lines being priced, which makes the model look
harder to beat than it is and *suppresses genuine value*. Half lines, having
no push, keep the plain `1 / P(win)`.

**2. The sign convention.** The model's difference is always HC - AC, home
minus away (confirmed in NOTES.md). So:

    "Home -L" wins when  diff >  L     (home must win by more than L)
    "Away +L" wins when  diff < -L  ... no:
    "Away -L" wins when -diff >  L, i.e. diff < -L

Both sides are expressed as the handicap applied to *that* team, so a single
helper handles both and the caller says which team the line belongs to.
Conflating the two is the classic way to bet the wrong side of a market.

Nothing here scrapes or fetches. It takes a bucket table from `predict_match`
and a price, and returns the comparison.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Model bucket labels that absorb the tails, from predict.py.
TAIL_LOW = "<=-9"
TAIL_HIGH = ">=+9"


def fractional_to_decimal(price: str) -> float:
    """'11/10' -> 2.10, '10/11' -> 1.909, 'evs'/'1/1' -> 2.0.

    Oddschecker publishes fractional UK prices. Decimal = stake returned
    including the stake, so 11/10 pays 1.1 profit on 1 staked -> 2.10.
    """
    text = str(price).strip().lower()
    if text in {"evs", "even", "evens", "1/1"}:
        return 2.0
    if "/" not in text:
        # Already decimal, or a bare integer like '3' meaning 3/1.
        value = float(text)
        return value if value > 1.0 else 1.0 + value
    frac = Fraction(text.replace(" ", ""))
    return 1.0 + float(frac)


def decimal_to_fractional(decimal: float) -> str:
    """Inverse, for display. Approximated to a readable denominator."""
    frac = Fraction(decimal - 1.0).limit_denominator(100)
    return f"{frac.numerator}/{frac.denominator}"


def implied_probability(decimal_odds: float) -> float:
    return 1.0 / decimal_odds


def book_percentage(decimal_odds: list[float]) -> float:
    """Sum of implied probabilities across a market's selections.

    >100% is the bookmaker's margin (the overround). <100% across best prices
    from different books is an arbitrage. Shown next to every flag because a
    flag that ignores the vig fires constantly and means nothing.
    """
    return float(sum(implied_probability(d) for d in decimal_odds))


@dataclass(frozen=True)
class Settlement:
    """Outcome probabilities for one handicap selection."""

    p_win: float
    p_push: float
    p_lose: float

    def __post_init__(self) -> None:
        total = self.p_win + self.p_push + self.p_lose
        if not np.isclose(total, 1.0, atol=1e-9):
            raise ValueError(
                f"settlement probabilities must sum to 1, got {total:.12f} "
                f"(win={self.p_win}, push={self.p_push}, lose={self.p_lose})"
            )

    @property
    def is_push_possible(self) -> bool:
        return self.p_push > 0.0

    @property
    def fair_decimal_odds(self) -> float:
        """Push-removed fair price: (W + L) / W, i.e. 1 / P(win | not push)."""
        if self.p_win <= 0.0:
            return float("inf")
        return (self.p_win + self.p_lose) / self.p_win

    @property
    def fair_probability(self) -> float:
        """P(win | not a push) — what the fair price inverts."""
        denom = self.p_win + self.p_lose
        return self.p_win / denom if denom > 0 else 0.0

    def expected_value(self, decimal_odds: float) -> float:
        """EV per 1 staked. A push returns the stake, contributing 0."""
        return self.p_win * (decimal_odds - 1.0) - self.p_lose


def monotonicity_violations(
    entries: list[dict],
) -> list[tuple[dict, dict]]:
    """Adjacent handicap lines on one side whose prices are inverted.

    On a given team, a larger (more generous) handicap must be at least as
    likely to win, so its price must be no longer. A ladder where it is longer
    is internally inconsistent, and the usual cause is a line label paired
    with the wrong price -- a parsing fault, not an inefficiency.

    This matters because such a pair produces a large, entirely fictional
    "edge" against the model, which is precisely the shape of a flag that
    loses money. Found in the wild on 2026-10-09: a scraped ladder showed
    QPR +3 at 1.833 against +2.5 at 1.727 and generated a +30% flag.

    Returns the offending (lower_line, higher_line) pairs.
    """
    out: list[tuple[dict, dict]] = []
    for side in ("home", "away"):
        ladder = sorted(
            (e for e in entries
             if e.get("side") == side and e.get("best_decimal")),
            key=lambda e: float(e["line"]),
        )
        for lower, higher in zip(ladder, ladder[1:]):
            if float(higher["best_decimal"]) > float(lower["best_decimal"]):
                out.append((lower, higher))
    return out


def suspect_lines(entries: list[dict]) -> set[tuple[str, float]]:
    """(side, line) keys implicated in a monotonicity violation.

    Both members of an inverted pair are returned: the inversion says one of
    them is wrong without saying which, so neither should be trusted to flag
    value.
    """
    keys: set[tuple[str, float]] = set()
    for lower, higher in monotonicity_violations(entries):
        for e in (lower, higher):
            keys.add((e["side"], float(e["line"])))
    return keys


def _bucket_to_bounds(label: str) -> tuple[float, float]:
    """Inclusive (low, high) diff range a bucket label covers.

    The two tail buckets are open-ended, so they get infinite bounds -- a line
    inside a tail bucket cannot be resolved exactly, which `settle_line`
    detects and refuses rather than silently approximating.
    """
    if label == TAIL_LOW:
        return (-np.inf, -9.0)
    if label == TAIL_HIGH:
        return (9.0, np.inf)
    value = float(label)
    return (value, value)


def settle_line(
    table: pd.DataFrame,
    line: float,
    on_home: bool,
) -> Settlement:
    """Win / push / lose probabilities for one handicap line.

    Args:
        table: `predict_match` output — indexed by bucket label, with a
            `probability` column summing to 1.
        line: the handicap applied to the team in question, e.g. -2.0 for
            "Home -2", +1.5 for "Away +1.5".
        on_home: True if the line belongs to the home team.

    A handicap of `line` on a team means that team's score is adjusted by
    `line` before settling. In home-minus-away terms the team's effective
    margin is `diff + line` for the home side and `-diff + line` for the away
    side. The bet wins when that margin is > 0, pushes at exactly 0.
    """
    if "probability" not in table.columns:
        raise ValueError("table must have a 'probability' column")

    probs = table["probability"]
    total = float(probs.sum())
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"table probabilities sum to {total:.8f}, not 1.0")

    p_win = p_push = p_lose = 0.0
    for label, p in probs.items():
        lo, hi = _bucket_to_bounds(str(label))
        # Effective margin from this team's perspective.
        if on_home:
            m_lo, m_hi = lo + line, hi + line
        else:
            m_lo, m_hi = -hi + line, -lo + line

        if m_lo > 0 and m_hi > 0:
            p_win += float(p)
        elif m_lo < 0 and m_hi < 0:
            p_lose += float(p)
        elif m_lo == 0 and m_hi == 0:
            p_push += float(p)
        else:
            # The bucket straddles the line. Only possible for the open-ended
            # tail buckets; refuse rather than guess how the mass splits.
            raise ValueError(
                f"line {line:+g} falls inside open-ended bucket {label!r}; "
                "the model cannot resolve it exactly. Restrict the line range "
                "or widen DIFF_SUPPORT."
            )

    return Settlement(p_win=p_win, p_push=p_push, p_lose=p_lose)


def price_line(
    table: pd.DataFrame,
    line: float,
    on_home: bool,
    best_decimal: float | None = None,
    bookmaker: str | None = None,
) -> dict:
    """Model price for one line, and the comparison against a market price.

    `value` is True when the available price is LONGER than the model's fair
    odds -- that is where edge lives. The reverse (price shorter than fair)
    means the market is charging more than the model thinks the bet is worth,
    and flagging those would systematically surface losing bets.
    """
    s = settle_line(table, line, on_home)
    row = {
        "line": line,
        "side": "home" if on_home else "away",
        "p_win": s.p_win,
        "p_push": s.p_push,
        "p_lose": s.p_lose,
        "push_possible": s.is_push_possible,
        "fair_prob": s.fair_probability,
        "fair_decimal": s.fair_decimal_odds,
        "fair_fractional": (decimal_to_fractional(s.fair_decimal_odds)
                            if np.isfinite(s.fair_decimal_odds) else "-"),
    }
    if best_decimal is None:
        return row

    row.update({
        "best_decimal": best_decimal,
        "best_fractional": decimal_to_fractional(best_decimal),
        "bookmaker": bookmaker or "",
        "ev_per_1": s.expected_value(best_decimal),
        "edge_pct": 100.0 * (best_decimal / s.fair_decimal_odds - 1.0),
        "value": best_decimal > s.fair_decimal_odds,
    })
    return row


def price_ladder(
    table: pd.DataFrame,
    lines: list[float],
    prices: dict[tuple[str, float], tuple[float, str]] | None = None,
) -> pd.DataFrame:
    """Price every line on both sides.

    Args:
        table: `predict_match` output.
        lines: handicaps to price, e.g. [-3, -2.5, ..., +3].
        prices: optional {(side, line): (decimal_odds, bookmaker)} where side
            is 'home' or 'away'.

    Lines the model cannot resolve (those landing in an open-ended tail
    bucket) are skipped with a warning rather than failing the whole ladder --
    one unresolvable line should not deny a price on the other twenty.
    """
    prices = prices or {}
    rows = []
    for on_home in (True, False):
        side = "home" if on_home else "away"
        for line in lines:
            best = prices.get((side, line))
            try:
                rows.append(price_line(
                    table, line, on_home,
                    best_decimal=best[0] if best else None,
                    bookmaker=best[1] if best else None,
                ))
            except ValueError as exc:
                log.warning("skipping %s %+g: %s", side, line, exc)
    return pd.DataFrame(rows)
