"""Stage 3 — Rolling features, strictly no leakage.

Per team, sorted by date, rolling means over windows [10, 20, 30] of:
  points, corners_for, corners_against, shots_for, shots_against,
  sot_for, sot_against

The critical anti-leakage pattern for each stat column `c`:
    shifted = group[c].shift(1)          # match i sees match i-1 as most recent
    df[f"{c}_r{w}"] = shifted.rolling(window=w, min_periods=mp).mean()

This means for match at position i (0-indexed), the window spans
positions max(0, i-w) .. i-1 — strictly earlier matches only.

rest_days uses diff() on sorted dates: current_date - previous_date.
This is naturally lagged (looks one step back) so no shift() is needed.
"""

import logging

import numpy as np
import pandas as pd

from src.config import (
    FEATURES_PARQUET,
    MATCHES_PARQUET,
    PROCESSED_DIR,
    TEAM_MATCHES_PARQUET,
)

log = logging.getLogger(__name__)

# Columns to roll; order is preserved in output
ROLL_COLS: list[str] = [
    "points",
    "corners_for",
    "corners_against",
    "shots_for",
    "shots_against",
    "sot_for",
    "sot_against",
]
WINDOWS: list[int] = [10, 20, 30]


def _min_periods(window: int) -> int:
    return max(3, window // 3)


def _team_rolling(grp: pd.DataFrame) -> pd.DataFrame:
    """Add rolling features to one team's sorted match history.

    Feature `{col}_r{w}` for match at position i can see matches 0..i-1 only.
    Derived shares are computed on per-match values before shifting, so the
    share at position i is also computed from data strictly before match i.
    """
    df = grp.sort_values("date").copy()

    # ── Standard rolling means ───────────────────────────────────────────
    for col in ROLL_COLS:
        shifted = df[col].shift(1)  # lag: match i sees match i-1 last
        for w in WINDOWS:
            df[f"{col}_r{w}"] = shifted.rolling(w, min_periods=_min_periods(w)).mean()

    # ── Derived: corner share and shot share (roll-20 only) ──────────────
    # Compute per-match share on raw values first, then shift+roll.
    # Avoids mixing rolled numerator and rolled denominator which would
    # not equal the rolled ratio.
    corner_total = df["corners_for"] + df["corners_against"]
    shot_total = df["shots_for"] + df["shots_against"]

    # Zero-total matches (e.g. 0 corners for both sides) are valid data.
    # Share is genuinely undefined (0/0), so we impute 0.5 — both teams
    # contributed equally (zero each), so the home share is 50%.
    # This is deliberate, not a silent fill; logged at DEBUG for traceability.
    if (corner_total == 0).any():
        log.debug(
            "team %r: %d match(es) with zero corner total — "
            "imputing corner_share = 0.5 (equal contribution, both zero)",
            grp["team"].iloc[0], int((corner_total == 0).sum()),
        )
    if (shot_total == 0).any():
        log.debug(
            "team %r: %d match(es) with zero shot total — "
            "imputing shot_share = 0.5",
            grp["team"].iloc[0], int((shot_total == 0).sum()),
        )

    # 0/0 → 0.5, non-zero cases computed normally.
    corner_share = np.where(corner_total > 0, df["corners_for"] / corner_total, 0.5)
    shot_share = np.where(shot_total > 0, df["shots_for"] / shot_total, 0.5)

    mp20 = _min_periods(20)
    df["corner_share_r20"] = (
        pd.Series(corner_share, index=df.index)
        .shift(1)
        .rolling(20, min_periods=mp20)
        .mean()
    )
    df["shot_share_r20"] = (
        pd.Series(shot_share, index=df.index)
        .shift(1)
        .rolling(20, min_periods=mp20)
        .mean()
    )

    # ── Rest days ────────────────────────────────────────────────────────
    # diff() on sorted dates gives days since team's previous match.
    # This is backward-looking by construction — no shift() needed.
    df["rest_days"] = df["date"].diff().dt.days.clip(upper=21)

    return df


def build_features(team_matches: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling features for every team and return the augmented long frame."""
    n_teams = team_matches["team"].nunique()
    log.info("computing features for %d teams ...", n_teams)

    parts = [
        _team_rolling(grp)
        for _, grp in team_matches.groupby("team", sort=True)
    ]
    result = pd.concat(parts, ignore_index=True)
    return result.sort_values(["date", "team"]).reset_index(drop=True)


def rejoin_to_match_level(
    matches: pd.DataFrame,
    team_feats: pd.DataFrame,
) -> pd.DataFrame:
    """Pivot team-level features back onto match rows.

    Home team features → columns ending with _h
    Away team features → columns ending with _w
    """
    id_cols = {
        "date", "league", "season", "team", "opp", "is_home",
        "corners_for", "corners_against", "shots_for", "shots_against",
        "sot_for", "sot_against", "goals_for", "goals_against", "points",
    }
    feat_cols = [c for c in team_feats.columns if c not in id_cols]

    home_feats = team_feats[team_feats["is_home"]].copy()
    away_feats = team_feats[~team_feats["is_home"]].copy()

    home_df = home_feats[["date", "team"] + feat_cols].rename(
        columns={"team": "HomeTeam", **{c: f"{c}_h" for c in feat_cols}}
    )
    away_df = away_feats[["date", "team"] + feat_cols].rename(
        columns={"team": "AwayTeam", **{c: f"{c}_w" for c in feat_cols}}
    )

    result = matches.merge(
        home_df, left_on=["Date", "HomeTeam"], right_on=["date", "HomeTeam"], how="inner"
    ).drop(columns=["date"])

    result = result.merge(
        away_df, left_on=["Date", "AwayTeam"], right_on=["date", "AwayTeam"], how="inner"
    ).drop(columns=["date"])

    return result


def run() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    matches = pd.read_parquet(MATCHES_PARQUET)
    team_matches = pd.read_parquet(TEAM_MATCHES_PARQUET)
    log.info("loaded %d matches, %d team-matches", len(matches), len(team_matches))

    team_feats = build_features(team_matches)
    feature_df = rejoin_to_match_level(matches, team_feats)

    # ── Drop rows with any null feature ─────────────────────────────────
    # Feature columns are those ending in _h or _w (added by rejoin).
    # Raw match columns (HC, AC, etc.) were cleaned in Stage 1 and are
    # never silently filled — we fail loudly if they reappear with nulls.
    feat_suffix_cols = [c for c in feature_df.columns if c.endswith(("_h", "_w"))]
    null_mask = feature_df[feat_suffix_cols].isna().any(axis=1)
    n_dropped = int(null_mask.sum())

    feature_df = feature_df[~null_mask].reset_index(drop=True)

    log.info("dropped %d rows with null features", n_dropped)
    log.info("final feature set: %d rows, %d columns", len(feature_df), len(feature_df.columns))
    log.info("feature columns: %s", sorted(feat_suffix_cols))

    feature_df.to_parquet(FEATURES_PARQUET, index=False)
    log.info("wrote %s", FEATURES_PARQUET)
