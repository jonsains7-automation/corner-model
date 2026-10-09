"""Stage 2 — Convert match-level parquet to team-match long format.

Two rows per match, one per team.
Output: data/processed/team_matches.parquet
"""

import logging

import pandas as pd

from src.config import MATCHES_PARQUET, PROCESSED_DIR, TEAM_MATCHES_PARQUET

log = logging.getLogger(__name__)


def _points(goals_for: pd.Series, goals_against: pd.Series) -> pd.Series:
    pts = pd.Series(0, index=goals_for.index, dtype="int8")
    pts[goals_for > goals_against] = 3
    pts[goals_for == goals_against] = 1
    return pts


def build_team_matches() -> pd.DataFrame:
    df = pd.read_parquet(MATCHES_PARQUET)
    log.info("loaded %d matches", len(df))

    required = {"Date", "HomeTeam", "AwayTeam", "HC", "AC",
                "HS", "AS", "HST", "AST", "FTHG", "FTAG"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"matches.parquet missing columns: {missing}")

    home = pd.DataFrame({
        "date":             df["Date"].values,
        "league":           df["league"].values,
        "season":           df["season"].values,
        "team":             df["HomeTeam"].values,
        "opp":              df["AwayTeam"].values,
        "is_home":          True,
        "corners_for":      df["HC"].values,
        "corners_against":  df["AC"].values,
        "shots_for":        df["HS"].values,
        "shots_against":    df["AS"].values,
        "sot_for":          df["HST"].values,
        "sot_against":      df["AST"].values,
        "goals_for":        df["FTHG"].values,
        "goals_against":    df["FTAG"].values,
    })
    home["points"] = _points(home["goals_for"], home["goals_against"])

    away = pd.DataFrame({
        "date":             df["Date"].values,
        "league":           df["league"].values,
        "season":           df["season"].values,
        "team":             df["AwayTeam"].values,
        "opp":              df["HomeTeam"].values,
        "is_home":          False,
        "corners_for":      df["AC"].values,
        "corners_against":  df["HC"].values,
        "shots_for":        df["AS"].values,
        "shots_against":    df["HS"].values,
        "sot_for":          df["AST"].values,
        "sot_against":      df["HST"].values,
        "goals_for":        df["FTAG"].values,
        "goals_against":    df["FTHG"].values,
    })
    away["points"] = _points(away["goals_for"], away["goals_against"])

    long = (
        pd.concat([home, away], ignore_index=True)
        .sort_values(["date", "team"])
        .reset_index(drop=True)
    )

    expected_rows = 2 * len(df)
    if len(long) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} rows in long format, got {len(long)}"
        )
    log.info("long format: %d rows (%d matches x 2)", len(long), len(df))
    return long


def run() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tm = build_team_matches()
    tm.to_parquet(TEAM_MATCHES_PARQUET, index=False)
    log.info("wrote %s", TEAM_MATCHES_PARQUET)
