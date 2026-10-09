"""Stage 8 — Single-fixture prediction.

predict_match(home_team, away_team, as_of_date) -> pd.DataFrame

Builds home/away r20 rolling features and rest_days as of a given date,
using only matches strictly before that date. Feature construction reuses
src.features.build_features on the team's real history plus one
hypothetical future row — this is exactly the shift(1)-before-rolling
pattern used at training time (see src/features.py), so a hypothetical
row can only ever see the real matches that precede it.

Scores the fixture with the current best model — NegBin GLM marginals +
Gaussian copula (output/metrics.json: negbin_copula) — fit on
TRAIN_SEASONS, matching the configuration already validated in
src/models.py. The fit is cached at module level; it is done once per
process, not once per call.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEATURES_PARQUET, OUTPUT_DIR, TEAM_MATCHES_PARQUET, TRAIN_SEASONS
from src.distribution import diff_dist_copula, estimate_rho
from src.features import _min_periods, build_features
from src.models import fit_negbin

log = logging.getLogger(__name__)

_R20_REQUIRED = ["points_r20", "corners_for_r20", "corners_against_r20",
                  "shots_for_r20", "sot_for_r20", "rest_days"]
_R20_MIN_PERIODS = _min_periods(20)


class _FittedState:
    """NegBin GLM + copula params, fit once and reused for every call."""

    def __init__(self) -> None:
        features = pd.read_parquet(FEATURES_PARQUET)
        train = features[features["season"].isin(TRAIN_SEASONS)].copy()
        if train.empty:
            raise RuntimeError(
                f"No rows for TRAIN_SEASONS={TRAIN_SEASONS} in {FEATURES_PARQUET}"
            )

        log.info("predict.py: fitting negbin_copula on %d training rows ...", len(train))
        self.model = fit_negbin(train)

        mu_h, mu_a = self.model.predict_rates(train)
        self.rho = estimate_rho(
            mu_h, mu_a,
            train["HC"].to_numpy(dtype=float), train["AC"].to_numpy(dtype=float),
        )
        self.alpha = self.model.alpha
        self.team_matches = pd.read_parquet(TEAM_MATCHES_PARQUET)
        log.info("predict.py: ready (alpha=%.6f rho=%.6f)", self.alpha, self.rho)


_state: _FittedState | None = None


def _get_state() -> _FittedState:
    global _state
    if _state is None:
        _state = _FittedState()
    return _state


def _team_features_as_of(
    team_matches: pd.DataFrame, team: str, as_of_date: pd.Timestamp
) -> pd.Series:
    """r20 rolling features + rest_days for `team` going into as_of_date.

    Only matches with date < as_of_date are used. A hypothetical row dated
    as_of_date is appended to the team's real history and run through the
    same rolling pipeline as training, so it can only see real matches
    strictly before it.
    """
    hist = team_matches[
        (team_matches["team"] == team) & (team_matches["date"] < as_of_date)
    ].sort_values("date")

    if hist.empty:
        raise ValueError(
            f"No history found for team {team!r} before {as_of_date.date()}. "
            "Check spelling, or that as_of_date isn't earlier than the data."
        )

    future_row = {c: np.nan for c in hist.columns}
    future_row.update({
        "date": as_of_date,
        "team": team,
        "league": hist["league"].iloc[-1],
        "season": hist["season"].iloc[-1],
        "is_home": False,  # unused by rolling features; avoids a bool/NaN concat warning
    })
    combined = pd.concat([hist, pd.DataFrame([future_row])], ignore_index=True)
    rolled = build_features(combined)
    last = rolled.sort_values("date").iloc[-1]

    missing = [c for c in _R20_REQUIRED if pd.isna(last[c])]
    if missing:
        raise ValueError(
            f"Insufficient history for team {team!r} as of {as_of_date.date()}: "
            f"{len(hist)} prior match(es) found, need at least "
            f"{_R20_MIN_PERIODS} for r20 features. Missing: {missing}"
        )

    return last


# Individual handicap lines shown; everything beyond them is folded into
# one tail row per side so the table always accounts for the full
# distribution (rows sum to 1.0).
_CENTRAL_LINES: list[int] = list(range(-8, 9))  # -8..+8 inclusive
_TAIL_LOW_LABEL = "<=-9"
_TAIL_HIGH_LABEL = ">=+9"


def _bucket_label(diff: int) -> str:
    if diff == 0:
        return "0"
    return f"{diff:+d}"


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _plot_distribution(
    result: pd.DataFrame,
    home_team: str,
    away_team: str,
    as_of_date: pd.Timestamp,
    mu_h: float,
    mu_a: float,
    save_path: Path,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(result)
    colors = ["#999999"] + ["#4C72B0"] * (n - 2) + ["#999999"]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = range(n)
    ax.bar(x, result["probability"], color=colors, width=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(result.index, rotation=0)
    ax.set_xlabel("Corner difference bucket (home − away)")
    ax.set_ylabel("Probability")
    ax.set_title(
        f"{home_team} vs {away_team} — {as_of_date.date()}\n"
        f"mu_h={mu_h:.2f}  mu_a={mu_a:.2f}  (negbin_copula)"
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path


def predict_match(
    home_team: str,
    away_team: str,
    as_of_date: str | pd.Timestamp,
    plot: bool = True,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """Corner-difference distribution for a single fixture.

    Args:
        home_team, away_team: team names as they appear in team_matches.parquet.
        as_of_date: date of the fixture; only matches strictly before this
            date are used to build features.
        plot: if True (default), also save a bar chart of the distribution.
        save_path: where to save the chart. Defaults to
            output/predict_<home>_vs_<away>_<date>.png.

    Returns:
        DataFrame indexed by `bucket` — "-8".."+8" individually, plus
        "<=-9" and ">=+9" tail rows absorbing everything beyond that
        range — with `probability` (P(home_corners - away_corners falls
        in this bucket)) and `fair_decimal_odds` (1 / probability, no
        overround). Probabilities sum to 1.0 across the whole table:
        home_corners - away_corners = -1 means the home team took one
        FEWER corners than the away team.

    Raises:
        ValueError: either team has insufficient history, or the teams'
            most recent leagues don't match (cross-league fixtures aren't
            supported by this model).
    """
    as_of_date = pd.Timestamp(as_of_date)
    state = _get_state()

    home_feat = _team_features_as_of(state.team_matches, home_team, as_of_date)
    away_feat = _team_features_as_of(state.team_matches, away_team, as_of_date)

    if home_feat["league"] != away_feat["league"]:
        raise ValueError(
            f"League mismatch: {home_team!r} last played in "
            f"{home_feat['league']!r}, {away_team!r} last played in "
            f"{away_feat['league']!r}. Cross-league fixtures are not "
            "supported by this model."
        )

    row = pd.DataFrame([{
        "league":                 home_feat["league"],
        "points_r20_h":           home_feat["points_r20"],
        "points_r20_w":           away_feat["points_r20"],
        "corners_for_r20_h":      home_feat["corners_for_r20"],
        "corners_for_r20_w":      away_feat["corners_for_r20"],
        "corners_against_r20_h":  home_feat["corners_against_r20"],
        "corners_against_r20_w":  away_feat["corners_against_r20"],
        "shots_for_r20_h":        home_feat["shots_for_r20"],
        "shots_for_r20_w":        away_feat["shots_for_r20"],
        "sot_for_r20_h":          home_feat["sot_for_r20"],
        "sot_for_r20_w":          away_feat["sot_for_r20"],
        "rest_days_h":            home_feat["rest_days"],
        "rest_days_w":            away_feat["rest_days"],
    }])

    mu_h_arr, mu_a_arr = state.model.predict_rates(row)
    mu_h, mu_a = float(mu_h_arr[0]), float(mu_a_arr[0])

    diffs, probs = diff_dist_copula(
        mu_h, mu_a, alpha=state.alpha, rho=state.rho, n_sim=50_000
    )

    lo_mask = diffs <= _CENTRAL_LINES[0] - 1
    hi_mask = diffs >= _CENTRAL_LINES[-1] + 1
    mid_mask = ~lo_mask & ~hi_mask

    labels = (
        [_TAIL_LOW_LABEL]
        + [_bucket_label(int(d)) for d in diffs[mid_mask]]
        + [_TAIL_HIGH_LABEL]
    )
    bucket_probs = np.concatenate([
        [probs[lo_mask].sum()],
        probs[mid_mask],
        [probs[hi_mask].sum()],
    ])

    result = pd.DataFrame({
        "bucket":             labels,
        "probability":        bucket_probs,
        "fair_decimal_odds":  1.0 / bucket_probs,
    }).set_index("bucket")
    result.attrs["mu_h"] = mu_h
    result.attrs["mu_a"] = mu_a
    result.attrs["chart_path"] = None

    log.info(
        "predict_match(%s vs %s, as_of=%s): mu_h=%.3f mu_a=%.3f  (table sums to %.5f)",
        home_team, away_team, as_of_date.date(), mu_h, mu_a, bucket_probs.sum(),
    )

    if plot:
        if save_path is None:
            fname = (
                f"predict_{_slugify(home_team)}_vs_{_slugify(away_team)}"
                f"_{as_of_date.date()}.png"
            )
            save_path = OUTPUT_DIR / fname
        else:
            save_path = Path(save_path)
        saved = _plot_distribution(
            result, home_team, away_team, as_of_date, mu_h, mu_a, save_path
        )
        result.attrs["chart_path"] = str(saved)
        log.info("saved distribution chart -> %s", saved)

    return result
