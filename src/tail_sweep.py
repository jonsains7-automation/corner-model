"""Can alpha or rho close the >=+5 tail at all? A lever test.

Two things are already established:

  * `tail_diagnostics`: rho barely moves across predicted rate or gap, while
    alpha_h and alpha_a move in opposite directions along the gap axis.
  * `tail_fix`: giving each marginal its own alpha changes the tail miss by
    0.0001pp (-0.0267 -> -0.0268). The 17.5% gap between alpha_h and alpha_a
    is simply too small a perturbation to matter.

That negative result raises the prior question this module answers: is
dispersion the right lever *at all*? Rather than guess at a better alpha, sweep
alpha and rho over a wide range and watch what happens to the >=+5 miss and to
mean RPS together. Three outcomes, each of which decides the next step:

  1. Some setting closes the tail and holds RPS -> tune the parameter.
  2. Settings that close the tail wreck RPS -> the lever exists but costs more
     than it earns, so the shape of the distribution is wrong, not its width.
  3. Nothing closes the tail -> the NB2 marginal cannot produce this much right
     skew, and the fix is a different marginal or a rate-heterogeneity term.

It also localises the miss: predicted vs observed P(diff >= 5) binned by
predicted gap. A miss concentrated in high-gap fixtures means the spread of
mu_h - mu_a is too narrow; a uniform miss means the conditional shape is wrong
everywhere.

Diagnostic only. Nothing here is logged to metrics.json.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import FEATURES_PARQUET, OUTPUT_DIR, TRAIN_SEASONS, VAL_SEASONS
from src.distribution import DIFF_SUPPORT, diff_dist_copula_batch, estimate_rho
from src.evaluate import rps
from src.models import fit_negbin

log = logging.getLogger(__name__)

TAIL = 5
N_BINS = 5

ALPHA_MULTS = [0.5, 1.0, 2.0, 4.0, 8.0]
RHO_VALUES = [-0.60, -0.40, -0.188445, 0.0]


def _tail_prob(probs: np.ndarray) -> np.ndarray:
    """P(diff >= TAIL) per match from a (N, 31) prob matrix."""
    mask = DIFF_SUPPORT >= TAIL
    return probs[:, mask].sum(axis=1)


def _mean_rps(probs: np.ndarray, actuals: np.ndarray) -> float:
    """rps() takes the index of the true outcome within the support, so the
    actual diff is clipped into DIFF_SUPPORT and shifted -- the same treatment
    the simulation gives it, so a diff beyond +/-15 scores against the end
    bucket rather than being dropped."""
    lo, hi = int(DIFF_SUPPORT[0]), int(DIFF_SUPPORT[-1])
    idx = np.clip(actuals.astype(int), lo, hi) - lo
    return float(np.mean([
        rps(probs[i], int(idx[i])) for i in range(probs.shape[0])
    ]))


def run() -> None:
    features = pd.read_parquet(FEATURES_PARQUET)
    train = features[features["season"].isin(TRAIN_SEASONS)].copy()
    val = features[features["season"].isin(VAL_SEASONS)].copy()

    nb = fit_negbin(train)
    mu_h_tr, mu_a_tr = nb.predict_rates(train)
    rho0 = estimate_rho(
        mu_h_tr, mu_a_tr,
        train["HC"].to_numpy(dtype=float), train["AC"].to_numpy(dtype=float),
    )
    mu_h, mu_a = nb.predict_rates(val)
    actuals = (val["HC"].to_numpy(dtype=float)
               - val["AC"].to_numpy(dtype=float))
    obs_tail = float((actuals >= TAIL).mean())

    log.info("val n=%d | observed P(diff>=%d) = %.4f", len(val), TAIL, obs_tail)
    log.info("alpha (avg) = %.6f | rho = %.6f", nb.alpha, rho0)

    # ── Where does the miss live? ────────────────────────────────────────
    base = diff_dist_copula_batch(mu_h, mu_a, alpha=nb.alpha, rho=rho0)
    pred_tail = _tail_prob(base)

    gap = mu_h - mu_a
    bins = pd.qcut(gap, N_BINS, labels=False, duplicates="drop")
    rows = []
    for b in sorted(pd.unique(bins)):
        m = bins == b
        rows.append({
            "bin": int(b),
            "n": int(m.sum()),
            "gap_mean": float(gap[m].mean()),
            "pred_ge5": float(pred_tail[m].mean()),
            "obs_ge5": float((actuals[m] >= TAIL).mean()),
        })
    loc = pd.DataFrame(rows)
    loc["miss"] = loc["pred_ge5"] - loc["obs_ge5"]

    log.info("")
    log.info("=" * 78)
    log.info("WHERE THE MISS LIVES  (predicted vs observed P(diff>=%d) by gap bin)", TAIL)
    log.info("=" * 78)
    for line in loc.to_string(index=False,
                              float_format=lambda v: f"{v: .4f}").split("\n"):
        log.info("  %s", line)

    # ── Can alpha or rho close it? ───────────────────────────────────────
    log.info("")
    log.info("=" * 78)
    log.info("LEVER SWEEP  (alpha multiplier x rho; miss and RPS together)")
    log.info("=" * 78)
    log.info("  %-10s %-10s %10s %10s %10s", "alpha_x", "rho", "pred>=5", "miss", "mean_rps")

    sweep = []
    for mult in ALPHA_MULTS:
        for rho_v in RHO_VALUES:
            probs = diff_dist_copula_batch(
                mu_h, mu_a, alpha=nb.alpha * mult, rho=rho_v)
            pt = float(_tail_prob(probs).mean())
            r = _mean_rps(probs, actuals)
            sweep.append({"alpha_mult": mult, "alpha": nb.alpha * mult,
                          "rho": rho_v, "pred_ge5": pt,
                          "miss": pt - obs_tail, "mean_rps": r})
            flag = ""
            if abs(pt - obs_tail) < 0.005:
                flag += "  tail-closed"
            if r <= 0.078778:
                flag += "  rps-ok"
            log.info("  %-10.2f %-10.3f %10.4f %10.4f %10.6f%s",
                     mult, rho_v, pt, pt - obs_tail, r, flag)

    df = pd.DataFrame(sweep)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    loc.to_csv(OUTPUT_DIR / "tail_miss_by_gap.csv", index=False)
    df.to_csv(OUTPUT_DIR / "tail_lever_sweep.csv", index=False)

    best_tail = df.loc[df["miss"].abs().idxmin()]
    best_rps = df.loc[df["mean_rps"].idxmin()]
    log.info("")
    log.info("closest tail : alpha_x=%.2f rho=%.3f -> miss %+.4f, RPS %.6f",
             best_tail["alpha_mult"], best_tail["rho"],
             best_tail["miss"], best_tail["mean_rps"])
    log.info("best RPS     : alpha_x=%.2f rho=%.3f -> miss %+.4f, RPS %.6f",
             best_rps["alpha_mult"], best_rps["rho"],
             best_rps["miss"], best_rps["mean_rps"])
    log.info("")
    log.info("If the closest-tail and best-RPS rows are far apart, width is not")
    log.info("the problem: the distribution's shape is, and no alpha/rho setting")
    log.info("buys the tail without paying for it everywhere else.")
