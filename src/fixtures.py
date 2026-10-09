"""Upcoming fixtures for the betting layer.

football-data.co.uk publishes a single rolling fixtures file covering ~4 days
across 22 divisions. It is the same publisher as the historical season CSVs,
which matters more than convenience: team-name spellings agree with the
training data, so fixtures join to history without a mapping table. A
third-party fixtures feed would need one, and every unmapped name is a fixture
the model silently cannot price.

Nothing here scrapes. Odds live in the (separate) oddschecker module; this
module only answers "which matches, and can the model price them".
"""

from __future__ import annotations

import io
import logging
from datetime import datetime

import pandas as pd
import requests

from src.config import (
    BETTING_LEAGUES, FIXTURES_CSV, FIXTURES_URL, RAW_DIR, TEAM_MATCHES_PARQUET,
)

log = logging.getLogger(__name__)

# predict_match needs this many prior matches for its r20 rolling features
# (the min_periods on the rolling window). Fewer and it raises rather than
# guessing, which is the behaviour we want -- but we would rather find out
# here, before a scrape spends page loads on a fixture that cannot be priced.
MIN_PRIOR_MATCHES = 6

FIXTURE_COLS = ["Div", "Date", "Time", "HomeTeam", "AwayTeam", "Referee"]


def download_fixtures(force: bool = True) -> bytes:
    """Fetch the fixtures CSV. Always re-fetched by default: the horizon rolls
    daily, so a cached copy is wrong almost immediately."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if FIXTURES_CSV.exists() and not force:
        log.info("fixtures: using cached %s", FIXTURES_CSV.name)
        return FIXTURES_CSV.read_bytes()

    log.info("fixtures: downloading %s", FIXTURES_URL)
    resp = requests.get(FIXTURES_URL, timeout=60)
    resp.raise_for_status()
    body = resp.content
    # Write only after a clean response, so a failed fetch can't truncate the
    # copy already on disk.
    FIXTURES_CSV.write_bytes(body)
    return body


def parse_fixtures(body: bytes) -> pd.DataFrame:
    """Parse the fixtures CSV into Div/Date/Time/HomeTeam/AwayTeam/Referee.

    Decoded as utf-8-sig, not latin-1 like the season files: this one carries a
    UTF-8 BOM on its first column header, which silently turns `Div` into
    `\\ufeffDiv` and makes every lookup of it fail with a KeyError.
    """
    df = pd.read_csv(io.StringIO(body.decode("utf-8-sig", errors="replace")))

    missing = [c for c in FIXTURE_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"fixtures.csv is missing expected columns {missing}; "
            f"got {list(df.columns)[:12]}"
        )

    df = df[FIXTURE_COLS].copy()
    stamps = df["Date"].astype(str) + " " + df["Time"].fillna("00:00").astype(str)
    # Parse twice: coerce first to find *which* rows are bad. A strict parse
    # raises DateParseError naming only the first offender, with none of the
    # surrounding context needed to see what the feed actually sent.
    coerced = pd.to_datetime(stamps, dayfirst=True, errors="coerce")
    if coerced.isna().any():
        bad = df.loc[coerced.isna(), ["Div", "Date", "Time", "HomeTeam", "AwayTeam"]]
        raise RuntimeError(
            f"unparseable fixture kickoff times in {len(bad)} row(s):\n"
            f"{bad.to_string(index=False)}"
        )
    df["kickoff"] = coerced

    return df.sort_values(["kickoff", "Div", "HomeTeam"]).reset_index(drop=True)


def _history_counts() -> pd.Series:
    """Matches played per team, from the reshaped team-match table."""
    tm = pd.read_parquet(TEAM_MATCHES_PARQUET, columns=["team"])
    return tm["team"].value_counts()


def load_fixtures(
    leagues: list[str] | None = None,
    force: bool = True,
) -> pd.DataFrame:
    """Fixtures for `leagues`, annotated with whether the model can price them.

    Adds a `priceable` column rather than dropping anything: a fixture the
    model cannot price is still worth showing, so the reason is visible instead
    of the row quietly vanishing from the interface.
    """
    leagues = leagues if leagues is not None else BETTING_LEAGUES
    df = parse_fixtures(download_fixtures(force=force))

    df = df[df["Div"].isin(leagues)].reset_index(drop=True)
    if df.empty:
        log.warning("no upcoming fixtures for leagues %s", leagues)
        return df

    counts = _history_counts()
    home_n = df["HomeTeam"].map(counts).fillna(0).astype(int)
    away_n = df["AwayTeam"].map(counts).fillna(0).astype(int)

    df["home_prior"] = home_n
    df["away_prior"] = away_n
    df["priceable"] = (home_n >= MIN_PRIOR_MATCHES) & (away_n >= MIN_PRIOR_MATCHES)

    reasons = []
    for _, row in df.iterrows():
        if row["priceable"]:
            reasons.append("")
            continue
        short = [
            f"{team} has {n} prior match(es)"
            for team, n in ((row["HomeTeam"], row["home_prior"]),
                            (row["AwayTeam"], row["away_prior"]))
            if n < MIN_PRIOR_MATCHES
        ]
        reasons.append("; ".join(short))
    df["unpriceable_reason"] = reasons

    log.info(
        "fixtures: %d in %s, %d priceable, %d not",
        len(df), ",".join(leagues), int(df["priceable"].sum()),
        int((~df["priceable"]).sum()),
    )
    for _, row in df[~df["priceable"]].iterrows():
        log.warning(
            "  cannot price %s v %s (%s): %s",
            row["HomeTeam"], row["AwayTeam"], row["Div"],
            row["unpriceable_reason"],
        )
    return df


def run() -> None:
    """Stage: report upcoming fixtures in the betting scope."""
    df = load_fixtures()
    if df.empty:
        return

    log.info("=" * 72)
    log.info("UPCOMING FIXTURES  (%s)", datetime.now().strftime("%Y-%m-%d %H:%M"))
    log.info("=" * 72)
    log.info("%-4s %-16s %-22s %-22s %s", "div", "kickoff", "home", "away", "ok")
    for _, r in df.iterrows():
        log.info(
            "%-4s %-16s %-22s %-22s %s",
            r["Div"], r["kickoff"].strftime("%a %d %b %H:%M"),
            r["HomeTeam"][:22], r["AwayTeam"][:22],
            "y" if r["priceable"] else "NO",
        )
    log.info("=" * 72)
    log.info("total %d | priceable %d", len(df), int(df["priceable"].sum()))
