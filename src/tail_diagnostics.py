"""Why the >=+5 bucket is underestimated: measurement before modelling.

`negbin_copula` is well calibrated everywhere except the top bucket, where it
has been predicting materially less probability than observed. The structural
suspicion is that both copula parameters are global constants: one `alpha` and
one `rho` are reused for every match regardless of its predicted rates, so a
blowout fixture and a tight one get identical dispersion and identical
dependence.

This module tests that suspicion rather than assuming it. It bins matches by
predicted total rate (`mu_h + mu_a`) and, separately, by predicted gap
(`mu_h - mu_a`), then re-estimates alpha and rho *within each bin*. If either
parameter trends across bins, a rate-dependent parameter is the fix. If
neither does, the thin tail is in the NB2 marginal itself and the answer is a
heavier-tailed marginal instead -- a different piece of work. Ruling that in or
out is the deliverable here.

Leakage discipline (rule 1/2): every alpha and rho reported as a *parameter
estimate* is computed on TRAIN only. Validation is used solely to show where
the calibration miss lives, never to fit anything. The two are reported side
by side but never mixed.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import (
    FEATURES_PARQUET, OUTPUT_DIR, TRAIN_SEASONS, VAL_SEASONS,
)
from src.distribution import estimate_rho
from src.models import _estimate_alpha, fit_negbin

log = logging.getLogger(__name__)

N_BINS = 5

# Bucket edges matching evaluate._CAL_LABELS, so the ">=+5" figure here is the
# same quantity as the one recorded in QUESTIONS.md.
TAIL_THRESHOLD = 5


def _bin_frame(
    df: pd.DataFrame,
    mu_h: np.ndarray,
    mu_a: np.ndarray,
    by: str,
) -> pd.DataFrame:
    """Attach mu columns and a quantile bin on `by` ('total' or 'gap')."""
    out = df.copy()
    out["mu_h"] = mu_h
    out["mu_a"] = mu_a
    out["total"] = mu_h + mu_a
    out["gap"] = mu_h - mu_a
    # qcut, not cut: the rates are tightly clustered, so equal-width bins put
    # almost every match in one or two of them and the trend disappears into
    # sampling noise at the edges.
    out["bin"] = pd.qcut(out[by], N_BINS, labels=False, duplicates="drop")
    return out


def _params_per_bin(binned: pd.DataFrame, by: str) -> pd.DataFrame:
    """Re-estimate alpha and rho inside each bin. TRAIN data only."""
    rows = []
    for b, grp in binned.groupby("bin", observed=True):
        mu_h = grp["mu_h"].to_numpy(dtype=float)
        mu_a = grp["mu_a"].to_numpy(dtype=float)
        y_h = grp["HC"].to_numpy(dtype=float)
        y_a = grp["AC"].to_numpy(dtype=float)

        alpha_h = _estimate_alpha(y_h, mu_h)
        alpha_a = _estimate_alpha(y_a, mu_a)
        rho_b = estimate_rho(mu_h, mu_a, y_h, y_a)

        diff = y_h - y_a
        rows.append({
            "bin": int(b),
            f"{by}_lo": float(grp[by].min()),
            f"{by}_hi": float(grp[by].max()),
            "n": len(grp),
            "mu_h": float(mu_h.mean()),
            "mu_a": float(mu_a.mean()),
            "alpha_h": alpha_h,
            "alpha_a": alpha_a,
            "alpha": (alpha_h + alpha_a) / 2.0,
            "rho": rho_b,
            "var_diff": float(np.var(diff, ddof=1)),
            f"obs_ge_{TAIL_THRESHOLD}": float((diff >= TAIL_THRESHOLD).mean()),
        })
    return pd.DataFrame(rows)


def _log_table(df: pd.DataFrame, title: str) -> None:
    log.info("")
    log.info("=" * 108)
    log.info(title)
    log.info("=" * 108)
    for line in df.to_string(index=False, float_format=lambda v: f"{v:.4f}").split("\n"):
        log.info("  %s", line)


def _trend(df: pd.DataFrame, col: str, by: str) -> tuple[float, float]:
    """Spread of `col` across bins, and its correlation with the binning
    variable's bin-mean. Correlation on 5 points is indicative, not a test --
    the spread is what decides whether a constant is defensible."""
    mid = (df[f"{by}_lo"] + df[f"{by}_hi"]) / 2.0
    spread = float(df[col].max() - df[col].min())
    corr = float(np.corrcoef(mid, df[col])[0, 1]) if len(df) > 2 else float("nan")
    return spread, corr


def run() -> None:
    features = pd.read_parquet(FEATURES_PARQUET)
    train = features[features["season"].isin(TRAIN_SEASONS)].copy()
    val = features[features["season"].isin(VAL_SEASONS)].copy()
    log.info("train: %d rows | val: %d rows", len(train), len(val))

    log.info("fitting NegBin GLM on TRAIN ...")
    nb = fit_negbin(train)

    mu_h_tr, mu_a_tr = nb.predict_rates(train)
    mu_h_va, mu_a_va = nb.predict_rates(val)

    rho_global = estimate_rho(
        mu_h_tr, mu_a_tr,
        train["HC"].to_numpy(dtype=float), train["AC"].to_numpy(dtype=float),
    )
    log.info("")
    log.info("GLOBAL (what the model uses today): alpha = %.6f  rho = %.6f",
             nb.alpha, rho_global)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: list[str] = []

    for by in ("total", "gap"):
        binned_tr = _bin_frame(train, mu_h_tr, mu_a_tr, by)
        tbl = _params_per_bin(binned_tr, by)
        _log_table(
            tbl,
            f"TRAIN: alpha / rho re-estimated within bins of predicted "
            f"{'TOTAL rate (mu_h+mu_a)' if by == 'total' else 'GAP (mu_h-mu_a)'}",
        )

        # Validation-side view: where does the tail miss actually sit?
        binned_va = _bin_frame(val, mu_h_va, mu_a_va, by)
        va_rows = []
        for b, grp in binned_va.groupby("bin", observed=True):
            diff = grp["HC"].to_numpy(dtype=float) - grp["AC"].to_numpy(dtype=float)
            va_rows.append({
                "bin": int(b),
                "n": len(grp),
                f"{by}_mean": float(grp[by].mean()),
                f"obs_ge_{TAIL_THRESHOLD}": float((diff >= TAIL_THRESHOLD).mean()),
                "var_diff": float(np.var(diff, ddof=1)),
            })
        _log_table(pd.DataFrame(va_rows), f"VAL: observed tail rate by {by} bin")

        for col in ("alpha", "rho"):
            spread, corr = _trend(tbl, col, by)
            rel = spread / abs(float(tbl[col].mean())) if tbl[col].mean() else float("nan")
            summary.append(
                f"{by:>5} | {col:>5} | spread {spread: .6f} "
                f"({rel * 100:5.1f}% of mean) | corr vs {by} {corr: .3f}"
            )

        path = OUTPUT_DIR / f"tail_params_by_{by}.csv"
        tbl.to_csv(path, index=False)
        log.info("  wrote %s", path.name)

    log.info("")
    log.info("=" * 108)
    log.info("TREND SUMMARY  (does a global constant hold?)")
    log.info("=" * 108)
    for line in summary:
        log.info("  %s", line)
    log.info("")
    log.info("Read it this way: a large spread relative to the mean means the")
    log.info("parameter genuinely varies with the predicted rate, and holding it")
    log.info("constant is what thins the tail. A small spread exonerates the")
    log.info("parameter and points at the NB2 marginal instead.")
