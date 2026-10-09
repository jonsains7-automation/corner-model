"""Stage 6 — Evaluation metrics and metrics logging.

Primary metric: Ranked Probability Score (RPS).
  RPS rewards forecasts that concentrate probability near the true outcome.
  It respects the ordering of the corner-difference categories, unlike
  accuracy-based metrics.  Lower is better.

  Formulation (Epstein 1969):
    RPS = (1 / (K−1)) * sum_{k=0}^{K-2} (CDF_pred[k] − CDF_obs[k])²

  where K = number of categories (31 for the −15..+15 support),
  CDF_pred[k] = sum of predicted probs up to and including category k,
  CDF_obs[k]  = 0 if true outcome > k-th category, 1 otherwise.

Secondary metric: log loss on the bucketed difference.
  −log P(true_bucket) where the bucket is the true diff clipped to the
  fixed support.  Penalises near-zero probability assignments severely.

Tertiary metric: MAE on the predicted rates (mu_h, mu_a).
  Direct regression accuracy; less informative than RPS for pricing
  but useful for diagnosing systematic bias.
"""

import json
import logging
from typing import Callable

import numpy as np
import pandas as pd

from src.config import METRICS_JSON, OUTPUT_DIR
from src.distribution import DIFF_SUPPORT

log = logging.getLogger(__name__)

# Calibration buckets used in calibration_table.
# Outer bins absorb all diffs outside the inner range: -5 and below,
# -4..+4 individually, +5 and above.
_CAL_EDGES = [-np.inf, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, np.inf]
_CAL_LABELS = ["≤-5", "-4", "-3", "-2", "-1", "0", "+1", "+2", "+3", "+4", "≥+5"]


# ── Core metrics ─────────────────────────────────────────────────────────

def rps(probs: np.ndarray, outcome_idx: int) -> float:
    """Ranked Probability Score for a single match forecast.

    Args:
        probs:       Predicted probability for each ordered category (sums to 1).
        outcome_idx: Index of the true outcome within probs.

    Returns:
        RPS in [0, 1].  0 = perfect point-mass on true outcome.
    """
    K = len(probs)
    cdf_pred = np.cumsum(probs)          # CDF of forecast, shape (K,)
    cdf_obs = np.zeros(K, dtype=float)
    cdf_obs[outcome_idx:] = 1.0          # step function: 0 before outcome, 1 after
    # Use K-1 terms; the K-th term is always (1-1)²=0 so can be dropped.
    return float(np.mean((cdf_pred[:-1] - cdf_obs[:-1]) ** 2))


def _outcome_idx(true_diff: int) -> int:
    """Map a true corner difference to its index in DIFF_SUPPORT.

    Values outside [-15, +15] are clipped to the nearest endpoint.
    This is deliberate: the boundary bins absorb extreme outcomes.
    """
    clipped = int(np.clip(true_diff, DIFF_SUPPORT[0], DIFF_SUPPORT[-1]))
    return int(np.searchsorted(DIFF_SUPPORT, clipped))


# ── Evaluation loop ───────────────────────────────────────────────────────

def evaluate(
    model,
    df: pd.DataFrame,
    dist_fn: Callable,
    label: str = "",
) -> dict:
    """Score a model on df, return a metrics dict.

    Args:
        model:   Object with predict_rates(df) -> (mu_h_arr, mu_a_arr).
        df:      DataFrame with at least HC, AC, league columns.
        dist_fn: Callable (mu_h, mu_a) -> (diffs, probs).
        label:   Run label, appended to the returned dict.

    Returns dict with: mean_rps, mean_log_loss, mae_hc, mae_ac, n, label.
    """
    mu_h_arr, mu_a_arr = model.predict_rates(df)

    actual_h = df["HC"].to_numpy(dtype=float)
    actual_a = df["AC"].to_numpy(dtype=float)
    true_diffs = (actual_h - actual_a).astype(int)

    rps_scores: list[float] = []
    ll_scores: list[float] = []

    for i in range(len(df)):
        mu_h = float(mu_h_arr[i])
        mu_a = float(mu_a_arr[i])

        _, probs = dist_fn(mu_h, mu_a)

        idx = _outcome_idx(int(true_diffs[i]))
        rps_scores.append(rps(probs, idx))
        ll_scores.append(-np.log(max(probs[idx], 1e-15)))

    metrics: dict = {
        "mean_rps":       round(float(np.mean(rps_scores)), 8),
        "mean_log_loss":  round(float(np.mean(ll_scores)), 8),
        "mae_hc":         round(float(np.mean(np.abs(mu_h_arr - actual_h))), 6),
        "mae_ac":         round(float(np.mean(np.abs(mu_a_arr - actual_a))), 6),
        "n":              len(df),
    }
    if label:
        metrics["label"] = label
    return metrics


def evaluate_batch(
    model,
    df: pd.DataFrame,
    batch_dist_fn: Callable,
    label: str = "",
) -> dict:
    """Vectorised evaluation — fast path for GLM / LightGBM models.

    Args:
        model:         Object with predict_rates(df) -> (mu_h_arr, mu_a_arr).
        df:            DataFrame with HC, AC columns.
        batch_dist_fn: Callable (mu_h_arr, mu_a_arr) -> probs (N, 31).
                       The 31 columns correspond to DIFF_SUPPORT (-15..+15).
        label:         Run label appended to the returned dict.

    All computation is in numpy — no Python-level per-row loop.
    """
    mu_h_arr, mu_a_arr = model.predict_rates(df)

    actual_h = df["HC"].to_numpy(dtype=float)
    actual_a = df["AC"].to_numpy(dtype=float)
    true_diffs = (actual_h - actual_a).astype(int)

    # outcome index: clip to [-15,+15] support then offset by 15
    outcome_idx = np.clip(true_diffs, int(DIFF_SUPPORT[0]), int(DIFF_SUPPORT[-1])) - int(DIFF_SUPPORT[0])

    # probs: (N, 31)
    probs = batch_dist_fn(mu_h_arr, mu_a_arr)

    N, K = probs.shape

    # ── Vectorised RPS ───────────────────────────────────────────────────
    # cdf_pred[n, k] = sum of probs[n, 0..k]
    cdf_pred = np.cumsum(probs, axis=1)[:, :-1]          # (N, K-1)
    # cdf_obs[n, k] = 1 if outcome_idx[n] <= k else 0
    k_range = np.arange(K - 1)[None, :]                  # (1, K-1)
    cdf_obs = (outcome_idx[:, None] <= k_range).astype(float)  # (N, K-1)
    rps_scores = np.mean((cdf_pred - cdf_obs) ** 2, axis=1)   # (N,)

    # ── Log loss ─────────────────────────────────────────────────────────
    outcome_probs = probs[np.arange(N), outcome_idx]
    ll_scores = -np.log(np.maximum(outcome_probs, 1e-15))

    metrics: dict = {
        "mean_rps":      round(float(rps_scores.mean()), 8),
        "mean_log_loss": round(float(ll_scores.mean()), 8),
        "mae_hc":        round(float(np.mean(np.abs(mu_h_arr - actual_h))), 6),
        "mae_ac":        round(float(np.mean(np.abs(mu_a_arr - actual_a))), 6),
        "n":             N,
    }
    if label:
        metrics["label"] = label
    return metrics



# ── Calibration ───────────────────────────────────────────────────────────

def calibration_table(
    dist_list: list[tuple[np.ndarray, np.ndarray]],
    actuals: np.ndarray,
) -> pd.DataFrame:
    """Observed vs predicted frequency per diff bucket.

    Args:
        dist_list: List of (diffs_support, probs) tuples, one per match.
        actuals:   Actual corner diffs, one per match.

    Returns DataFrame indexed by bucket label with columns:
        predicted_prob, observed_freq, count.
    """
    n = len(dist_list)
    if len(actuals) != n:
        raise ValueError(f"len(dist_list)={n} != len(actuals)={len(actuals)}")

    buckets = pd.cut(actuals, bins=_CAL_EDGES, labels=_CAL_LABELS, right=True)

    pred_probs_by_bucket: dict[str, list[float]] = {b: [] for b in _CAL_LABELS}
    for diffs, probs in dist_list:
        # Aggregate predicted probability for this match into the correct bucket
        for label_i, (lo, hi) in zip(
            _CAL_LABELS,
            zip(_CAL_EDGES[:-1], _CAL_EDGES[1:]),
        ):
            mask = (diffs > lo) & (diffs <= hi)
            pred_probs_by_bucket[label_i].append(float(probs[mask].sum()))

    rows = []
    for label_i in _CAL_LABELS:
        bucket_mask = buckets == label_i
        rows.append({
            "bucket":         label_i,
            "predicted_prob": round(float(np.mean(pred_probs_by_bucket[label_i])), 5),
            "observed_freq":  round(float(bucket_mask.mean()), 5),
            "count":          int(bucket_mask.sum()),
        })

    return pd.DataFrame(rows).set_index("bucket")


# ── Metrics persistence ───────────────────────────────────────────────────

def log_metrics(metrics: dict, run_label: str) -> None:
    """Append metrics to output/metrics.json under run_label, overwriting
    any existing entry with the same label."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing: dict = {}
    if METRICS_JSON.exists():
        with METRICS_JSON.open(encoding="utf-8") as f:
            existing = json.load(f)

    existing[run_label] = metrics

    with METRICS_JSON.open("w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

    log.info("metrics saved -> %s  [%s]", METRICS_JSON, run_label)
