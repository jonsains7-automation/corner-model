"""Is the >=+5 miss caused by COVID seasons in the training set?

The investigation so far has ruled out the obvious copula explanations:

  * `tail_diagnostics`: rho is near-constant across predicted rate and gap, so
    holding it global is defensible. alpha_h and alpha_a diverge along the gap
    axis, but
  * `tail_fix`: giving each marginal its own alpha moved the tail by 0.0001pp.
  * `tail_sweep`: the miss is roughly uniform across gap bins (-1.3 to -4.6pp),
    not concentrated where the gap is large. And the observed diff is not
    skewed at all (skew +0.06 train, -0.04 val), so the asymmetry between the
    tails (P>=5 = 0.219 vs P<=-5 = 0.104) is a *shift*, not skew.

What the diagnosis actually is: the model is unbiased on train by construction
(gap bias +0.0000) but biased on validation (predicted gap 0.8655 vs actual
1.0992, bias -0.2337 corners). Home corner dominance per season:

    1718 0.978   1819 1.001   1920 0.896
    2021 0.459  <- played behind closed doors
    2122 0.781  <- partial crowds
    2223 0.966   2324 1.099 (val)   2425 0.959   2526 1.041

TRAIN_SEASONS is 1718-2223, which includes both COVID seasons. Empty stadiums
removed most of the home advantage, and those two seasons are a third of the
training data, pulling the fitted home effect down by roughly the observed
validation bias. P(diff>=5) tracks the gap across seasons almost exactly
(0.159 in 2020-21, 0.219 in 2023-24), which is what makes the tail the bucket
that shows the damage.

This module refits on restricted training windows and scores each on the same
validation season. Excluding a season from the *fit* is not a leakage or
split-ordering question -- every window remains strictly earlier than
validation, and rule 2's time ordering is untouched. It is a judgement about
which history is representative of the conditions being predicted.

Diagnostic. Logs nothing to metrics.json; TRAIN_SEASONS is not modified.
"""

from __future__ import annotations

import logging
from functools import partial

import numpy as np
import pandas as pd

from src.config import FEATURES_PARQUET, OUTPUT_DIR, TRAIN_SEASONS, VAL_SEASONS
from src.distribution import (
    DIFF_SUPPORT, diff_dist_copula_batch, estimate_rho,
)
from src.evaluate import rps
from src.models import fit_negbin

log = logging.getLogger(__name__)

TAIL = 5

# Each candidate training window, with the reasoning for it.
WINDOWS: dict[str, list[str]] = {
    "all (current)":      ["1718", "1819", "1920", "2021", "2122", "2223"],
    "drop 2021":          ["1718", "1819", "1920", "2122", "2223"],
    "drop 2021+2122":     ["1718", "1819", "1920", "2223"],
    "post-COVID only":    ["2223"],
}


def _tail_prob(probs: np.ndarray) -> np.ndarray:
    return probs[:, DIFF_SUPPORT >= TAIL].sum(axis=1)


def _mean_rps(probs: np.ndarray, actuals: np.ndarray) -> float:
    lo, hi = int(DIFF_SUPPORT[0]), int(DIFF_SUPPORT[-1])
    idx = np.clip(actuals.astype(int), lo, hi) - lo
    return float(np.mean([rps(probs[i], int(idx[i]))
                          for i in range(probs.shape[0])]))


def run() -> None:
    features = pd.read_parquet(FEATURES_PARQUET)
    val = features[features["season"].isin(VAL_SEASONS)].copy()
    actual_h = val["HC"].to_numpy(dtype=float)
    actual_a = val["AC"].to_numpy(dtype=float)
    actuals = actual_h - actual_a
    obs_tail = float((actuals >= TAIL).mean())
    obs_gap = float(actuals.mean())

    log.info("val %s: n=%d | actual gap %.4f | observed P(diff>=%d) %.4f",
             ",".join(VAL_SEASONS), len(val), obs_gap, TAIL, obs_tail)
    log.info("")
    log.info("=" * 104)
    log.info("%-20s %7s %9s %9s %9s %9s %10s", "train window", "n",
             "pred_gap", "gap_bias", "pred>=5", "tail_miss", "mean_rps")
    log.info("=" * 104)

    rows = []
    for name, seasons in WINDOWS.items():
        train = features[features["season"].isin(seasons)].copy()
        nb = fit_negbin(train)

        mu_h_tr, mu_a_tr = nb.predict_rates(train)
        rho = estimate_rho(
            mu_h_tr, mu_a_tr,
            train["HC"].to_numpy(dtype=float),
            train["AC"].to_numpy(dtype=float),
        )
        mu_h, mu_a = nb.predict_rates(val)
        probs = diff_dist_copula_batch(
            mu_h, mu_a, alpha=nb.alpha_h, rho=rho, alpha_a=nb.alpha_a)

        pred_gap = float((mu_h - mu_a).mean())
        pred_tail = float(_tail_prob(probs).mean())
        r = _mean_rps(probs, actuals)

        rows.append({
            "window": name, "seasons": " ".join(seasons), "n_train": len(train),
            "alpha_h": nb.alpha_h, "alpha_a": nb.alpha_a, "rho": rho,
            "pred_gap": pred_gap, "gap_bias": pred_gap - obs_gap,
            "pred_ge5": pred_tail, "tail_miss": pred_tail - obs_tail,
            "mean_rps": r,
        })
        log.info("%-20s %7d %9.4f %+9.4f %9.4f %+9.4f %10.6f",
                 name, len(train), pred_gap, pred_gap - obs_gap,
                 pred_tail, pred_tail - obs_tail, r)

    df = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "train_window_comparison.csv", index=False)

    base = df.iloc[0]
    best = df.loc[df["mean_rps"].idxmin()]
    log.info("")
    log.info("baseline window '%s': gap bias %+.4f, tail miss %+.4f, RPS %.6f",
             base["window"], base["gap_bias"], base["tail_miss"], base["mean_rps"])
    log.info("best RPS window '%s': gap bias %+.4f, tail miss %+.4f, RPS %.6f",
             best["window"], best["gap_bias"], best["tail_miss"], best["mean_rps"])
    log.info("")
    log.info("If dropping the COVID seasons shrinks both the gap bias and the")
    log.info("tail miss, the tail was never a distribution problem -- it was a")
    log.info("training-set composition problem, and the copula is exonerated.")
