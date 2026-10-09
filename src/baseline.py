"""Stage 7 — Naive baseline model.

NaiveLeagueMean predicts mu_h = league mean HC, mu_a = league mean AC
for every match, using only the training seasons.  No features, no team
identity — just the overall rate for that competition.

This is the floor every subsequent model must beat on mean RPS.
"""

import logging

import numpy as np
import pandas as pd

from src.config import MATCHES_PARQUET, TRAIN_SEASONS, VAL_SEASONS
from src.distribution import diff_dist_independent
from src.evaluate import evaluate, log_metrics

log = logging.getLogger(__name__)

RUN_LABEL = "baseline_naive"


class NaiveLeagueMean:
    """Predict the training-set league mean HC/AC for every match.

    predict_rates() accepts any DataFrame with a 'league' column
    and returns (mu_h_array, mu_a_array) of the same length.
    """

    def fit(self, df: pd.DataFrame) -> "NaiveLeagueMean":
        self._means: pd.DataFrame = (
            df.groupby("league")[["HC", "AC"]]
            .mean()
            .rename(columns={"HC": "mu_h", "AC": "mu_a"})
        )
        log.info("league means (train):")
        for league, row in self._means.sort_index().iterrows():
            log.info("  %-5s  mu_h=%.4f  mu_a=%.4f  diff=%.4f",
                     league, row["mu_h"], row["mu_a"], row["mu_h"] - row["mu_a"])
        return self

    def predict_rates(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        mu_h = df["league"].map(self._means["mu_h"])
        mu_a = df["league"].map(self._means["mu_a"])

        null_h = mu_h.isna().sum()
        null_a = mu_a.isna().sum()
        if null_h or null_a:
            unseen = df.loc[mu_h.isna(), "league"].unique().tolist()
            raise ValueError(
                f"Leagues in eval set not seen during training: {unseen}"
            )

        return mu_h.to_numpy(dtype=float), mu_a.to_numpy(dtype=float)


def run() -> None:
    matches = pd.read_parquet(MATCHES_PARQUET)

    train = matches[matches["season"].isin(TRAIN_SEASONS)].copy()
    val   = matches[matches["season"].isin(VAL_SEASONS)].copy()

    log.info("train: %d matches (%s)", len(train), TRAIN_SEASONS)
    log.info("val  : %d matches (%s)", len(val),   VAL_SEASONS)

    model = NaiveLeagueMean().fit(train)

    log.info("scoring on validation season ...")
    metrics = evaluate(model, val, diff_dist_independent, label=RUN_LABEL)
    log_metrics(metrics, RUN_LABEL)

    log.info("=" * 60)
    log.info("BASELINE — %s", RUN_LABEL)
    log.info("  mean RPS      : %.6f", metrics["mean_rps"])
    log.info("  mean log loss : %.6f", metrics["mean_log_loss"])
    log.info("  MAE HC        : %.4f", metrics["mae_hc"])
    log.info("  MAE AC        : %.4f", metrics["mae_ac"])
    log.info("  n val matches : %d",   metrics["n"])
    log.info("=" * 60)
    log.info("All subsequent models must beat RPS %.6f", metrics["mean_rps"])
