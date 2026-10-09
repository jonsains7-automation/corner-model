"""A/B the >=+5 tail fix: one shared alpha vs a separate alpha per marginal.

`src/tail_diagnostics.py` established the diagnosis:

  * rho is effectively constant across predicted rate and gap (spread 9-19%
    of its mean, non-monotone, |corr| <= 0.42). Holding it global is
    defensible -- the original suspicion about rho does not survive contact
    with the data.
  * alpha does NOT behave like one parameter. alpha_a rises monotonically and
    steeply with the predicted gap (0.0675 -> 0.1083, corr +0.954) while
    alpha_h falls with the predicted total (corr -0.915). They move in
    opposite directions.

NegBinGLM already estimates alpha_h and alpha_a separately, then averages them
into `self.alpha` for the copula. Globally those two differ by ~19% (0.0697 vs
0.0830), so the average is under-dispersed for the away marginal and
over-dispersed for the home one. That matters most in high-gap fixtures, which
is exactly where diff >= +5 outcomes concentrate (observed rate 0.088 in the
lowest gap bin, 0.340 in the highest).

So the first fix is not a new model: it is to stop throwing away a parameter
the model has already estimated. This module measures whether that closes the
tail, against the acceptance bar from the plan -- the tail must close without
raising mean RPS or pushing another bucket past ~2pp.

Logs under the label `negbin_copula_split_alpha`; never overwrites
`negbin_copula`.
"""

from __future__ import annotations

import logging
from functools import partial

import numpy as np
import pandas as pd

from src.config import (
    FEATURES_PARQUET, OUTPUT_DIR, TRAIN_SEASONS, VAL_SEASONS,
)
from src.distribution import diff_dist_copula_batch, estimate_rho
from src.evaluate import calibration_table, evaluate_batch, log_metrics
from src.models import fit_negbin

log = logging.getLogger(__name__)

BASE_LABEL = "negbin_copula"
NEW_LABEL = "negbin_copula_split_alpha"


def _calibration_for(
    nb, val: pd.DataFrame, probs: np.ndarray,
) -> pd.DataFrame:
    """Wrap a (N, 31) prob matrix into the (support, probs) list the
    calibration helper expects."""
    from src.distribution import DIFF_SUPPORT

    support = DIFF_SUPPORT.astype(np.int16)
    dist_list = [(support, probs[i]) for i in range(probs.shape[0])]
    actuals = (val["HC"].to_numpy(dtype=float)
               - val["AC"].to_numpy(dtype=float))
    return calibration_table(dist_list, actuals)


def run() -> None:
    features = pd.read_parquet(FEATURES_PARQUET)
    train = features[features["season"].isin(TRAIN_SEASONS)].copy()
    val = features[features["season"].isin(VAL_SEASONS)].copy()
    log.info("train: %d rows | val: %d rows", len(train), len(val))

    nb = fit_negbin(train)
    mu_h_tr, mu_a_tr = nb.predict_rates(train)
    rho = estimate_rho(
        mu_h_tr, mu_a_tr,
        train["HC"].to_numpy(dtype=float), train["AC"].to_numpy(dtype=float),
    )

    log.info("")
    log.info("alpha_h = %.6f | alpha_a = %.6f | averaged = %.6f  (%.1f%% apart)",
             nb.alpha_h, nb.alpha_a, nb.alpha,
             100.0 * abs(nb.alpha_a - nb.alpha_h) / nb.alpha)
    log.info("rho = %.6f", rho)

    shared_fn = partial(diff_dist_copula_batch, alpha=nb.alpha, rho=rho)
    split_fn = partial(diff_dist_copula_batch,
                       alpha=nb.alpha_h, rho=rho, alpha_a=nb.alpha_a)

    log.info("")
    log.info("scoring shared-alpha (current production config) ...")
    m_shared = evaluate_batch(nb, val, shared_fn, label=BASE_LABEL)

    log.info("scoring split-alpha ...")
    m_split = evaluate_batch(nb, val, split_fn, label=NEW_LABEL)

    # Calibration for both, on identical matches.
    mu_h_va, mu_a_va = nb.predict_rates(val)
    cal_shared = _calibration_for(nb, val, shared_fn(mu_h_va, mu_a_va))
    cal_split = _calibration_for(nb, val, split_fn(mu_h_va, mu_a_va))

    cmp = pd.DataFrame({
        "observed": cal_shared["observed_freq"],
        "pred_shared": cal_shared["predicted_prob"],
        "pred_split": cal_split["predicted_prob"],
    })
    cmp["err_shared"] = cmp["pred_shared"] - cmp["observed"]
    cmp["err_split"] = cmp["pred_split"] - cmp["observed"]
    cmp["improved"] = np.where(
        cmp["err_split"].abs() < cmp["err_shared"].abs(), "yes", "")

    log.info("")
    log.info("=" * 92)
    log.info("CALIBRATION: shared alpha vs split alpha  (val %s, n=%d)",
             ",".join(VAL_SEASONS), len(val))
    log.info("=" * 92)
    for line in cmp.to_string(float_format=lambda v: f"{v: .4f}").split("\n"):
        log.info("  %s", line)

    log.info("")
    log.info("=" * 92)
    log.info("ACCEPTANCE")
    log.info("=" * 92)
    log.info("  mean RPS   shared %.6f  ->  split %.6f   (%+.6f)",
             m_shared["mean_rps"], m_split["mean_rps"],
             m_split["mean_rps"] - m_shared["mean_rps"])
    log.info("  mean LL    shared %.6f  ->  split %.6f   (%+.6f)",
             m_shared["mean_log_loss"], m_split["mean_log_loss"],
             m_split["mean_log_loss"] - m_shared["mean_log_loss"])

    tail = cmp.index[-1]
    log.info("  %-10s miss %+.4f  ->  %+.4f", f"'{tail}'",
             cmp.loc[tail, "err_shared"], cmp.loc[tail, "err_split"])
    worst_shared = cmp["err_shared"].abs().max()
    worst_split = cmp["err_split"].abs().max()
    log.info("  worst bucket miss  %.4f  ->  %.4f", worst_shared, worst_split)

    rps_ok = m_split["mean_rps"] <= m_shared["mean_rps"]
    tail_ok = abs(cmp.loc[tail, "err_split"]) < abs(cmp.loc[tail, "err_shared"])
    others_ok = worst_split <= max(0.02, worst_shared)
    log.info("")
    log.info("  RPS not regressed        : %s", "PASS" if rps_ok else "FAIL")
    log.info("  tail miss reduced        : %s", "PASS" if tail_ok else "FAIL")
    log.info("  no bucket worse than 2pp : %s", "PASS" if others_ok else "FAIL")

    if rps_ok and tail_ok and others_ok:
        log_metrics(m_split, NEW_LABEL)
        log.info("  -> logged as %s", NEW_LABEL)
    else:
        log.warning("  -> NOT logged: acceptance bar not met, %s unchanged",
                    BASE_LABEL)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "tail_fix_calibration.csv"
    cmp.to_csv(out)
    log.info("  wrote %s", out.name)
