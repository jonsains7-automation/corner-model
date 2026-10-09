"""Leakage check for features.parquet.

Picks 5 random rows and recomputes corners_for_r10_h by hand from raw
team_matches data filtered to strictly earlier dates. Asserts that the
stored value matches the manual computation to floating-point tolerance.

Why corners_for_r10_h?
  - It uses the shortest window (10) so the manual recompute is cheapest.
  - The home team identifier is unambiguous in matches.parquet (HomeTeam col).
  - r10 has min_periods=3 (max(3, 10//3)), so all sampled rows should
    have a non-null stored value (null rows were dropped by Stage 3).
"""

import logging

import pandas as pd

from src.config import FEATURES_PARQUET, TEAM_MATCHES_PARQUET
from src.features import _min_periods

log = logging.getLogger(__name__)

WINDOW = 10
FEATURE_COL = "corners_for_r10_h"  # stored feature to verify
RAW_COL = "corners_for"             # source column in team_matches
N_CHECKS = 5
SEED = 42
TOL = 1e-9


def run_leakage_check() -> None:
    features = pd.read_parquet(FEATURES_PARQUET)
    team_matches = pd.read_parquet(TEAM_MATCHES_PARQUET)

    if FEATURE_COL not in features.columns:
        raise RuntimeError(f"{FEATURE_COL!r} not found in features.parquet")

    # Restrict to rows where the stored feature is not null
    valid = features.dropna(subset=[FEATURE_COL])
    sample = valid.sample(N_CHECKS, random_state=SEED)

    log.info("Leakage check: verifying %s for %d random rows", FEATURE_COL, N_CHECKS)
    log.info("Window=%d, min_periods=%d, tolerance=%.0e", WINDOW, _min_periods(WINDOW), TOL)
    log.info("-" * 60)

    mp = _min_periods(WINDOW)
    failures = []

    for i, (_, row) in enumerate(sample.iterrows(), 1):
        match_date: pd.Timestamp = row["Date"]
        home_team: str = row["HomeTeam"]
        stored: float = row[FEATURE_COL]

        # Manual recompute: all team rows strictly before this match date
        history = (
            team_matches[
                (team_matches["team"] == home_team)
                & (team_matches["date"] < match_date)
            ]
            .sort_values("date")
        )

        n_hist = len(history)
        if n_hist < mp:
            # Should not happen — null rows were dropped in Stage 3
            msg = (
                f"Row {i}: {home_team} vs {match_date.date()} — "
                f"only {n_hist} prior rows, expected >= {mp}. "
                f"Stored value is {stored} but null would be expected."
            )
            log.error(msg)
            failures.append(msg)
            continue

        # Take last WINDOW rows (the rolling window)
        window_rows = history.tail(WINDOW)
        expected = float(window_rows[RAW_COL].mean())
        delta = abs(stored - expected)

        status = "PASS" if delta < TOL else "FAIL"
        log.info(
            "  [%s] %s | %s | n_prior=%d | window=%d rows | "
            "stored=%.6f | manual=%.6f | delta=%.2e",
            status, home_team, match_date.date(), n_hist,
            len(window_rows), stored, expected, delta,
        )

        if delta >= TOL:
            failures.append(
                f"Row {i}: {home_team} {match_date.date()} "
                f"stored={stored} expected={expected} delta={delta}"
            )

    log.info("-" * 60)
    if failures:
        raise AssertionError(
            f"Leakage check FAILED ({len(failures)} / {N_CHECKS}):\n"
            + "\n".join(failures)
        )

    log.info("All %d leakage checks PASSED — no look-ahead detected.", N_CHECKS)


def run() -> None:
    run_leakage_check()
