"""Stage 4 — Fitted count models.

Each model class exposes:
    fit(train_df: pd.DataFrame) -> self
    predict_rates(df: pd.DataFrame) -> (mu_h: np.ndarray, mu_a: np.ndarray)

    .coef_table  -> pd.DataFrame  (coefficients for both the HC and AC model)

Module-level helpers follow the spec naming:
    fit_poisson(train_df) -> PoissonGLM
    fit_negbin(train_df)  -> NegBinGLM
    fit_lgbm(train_df)    -> LGBMModel     (implemented in a later stage)

Two separate GLMs share one feature matrix X.  The home model predicts
mu_h = E[HC] and the away model predicts mu_a = E[AC].  Using a shared
feature matrix means every predictor that affects home corners also enters
the away model with a separately estimated coefficient, which is exactly
what we want: the same attack/defence statistics carry different weight
depending on which side we are predicting.
"""

import logging

import numpy as np
import pandas as pd
import json
from functools import partial

import statsmodels.formula.api as smf
from statsmodels.genmod.families import NegativeBinomial as NB_family
from statsmodels.genmod.families import Poisson

from src.config import (
    FEATURES_PARQUET,
    METRICS_JSON,
    TRAIN_SEASONS,
    VAL_SEASONS,
)
from src.distribution import (
    diff_dist_copula_batch,
    diff_dist_independent_batch,
    estimate_rho,
)
from src.evaluate import evaluate_batch, log_metrics

log = logging.getLogger(__name__)

# ── Feature set ───────────────────────────────────────────────────────────
# As specified: r20 rolling stats for both sides + rest days.
# League enters as C(league) categorical in the formula; reference level
# is whichever league sorts first alphabetically (D1), so all other
# league coefficients are differences from D1.
POISSON_FEATURES: list[str] = [
    "points_r20_h",          "points_r20_w",
    "corners_for_r20_h",     "corners_for_r20_w",
    "corners_against_r20_h", "corners_against_r20_w",
    "shots_for_r20_h",       "shots_for_r20_w",
    "sot_for_r20_h",         "sot_for_r20_w",
    "rest_days_h",            "rest_days_w",
]

_FORMULA_HC = (
    "HC ~ "
    + " + ".join(POISSON_FEATURES)
    + " + C(league)"
)
_FORMULA_AC = (
    "AC ~ "
    + " + ".join(POISSON_FEATURES)
    + " + C(league)"
)




# ── Model class ───────────────────────────────────────────────────────────

class PoissonGLM:
    """Two Poisson GLMs (HC, AC) sharing one feature matrix.

    Fitted via IRLS (statsmodels default).  Both models see the same
    14 numeric features plus a league fixed effect.
    """

    def fit(self, train_df: pd.DataFrame) -> "PoissonGLM":
        required = set(POISSON_FEATURES) | {"HC", "AC", "league"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"Training data missing columns: {sorted(missing)}")

        log.info("fitting Poisson GLM for HC (%d rows) ...", len(train_df))
        self._glm_h = smf.glm(
            _FORMULA_HC, data=train_df, family=Poisson()
        ).fit(disp=False)

        log.info("fitting Poisson GLM for AC (%d rows) ...", len(train_df))
        self._glm_a = smf.glm(
            _FORMULA_AC, data=train_df, family=Poisson()
        ).fit(disp=False)

        if not self._glm_h.converged:
            log.warning("HC Poisson GLM did not converge")
        if not self._glm_a.converged:
            log.warning("AC Poisson GLM did not converge")

        log.info(
            "HC model: deviance=%.4f  df=%d  AIC=%.1f",
            self._glm_h.deviance, self._glm_h.df_resid, self._glm_h.aic,
        )
        log.info(
            "AC model: deviance=%.4f  df=%d  AIC=%.1f",
            self._glm_a.deviance, self._glm_a.df_resid, self._glm_a.aic,
        )
        return self

    def predict_rates(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        mu_h = self._glm_h.predict(df).to_numpy(dtype=float)
        mu_a = self._glm_a.predict(df).to_numpy(dtype=float)
        return mu_h, mu_a

    @property
    def coef_table(self) -> pd.DataFrame:
        """Combined coefficient table for both models.

        Columns: coef_h, exp_h, pval_h, coef_a, exp_a, pval_a
        exp(coef) is the multiplicative effect on the predicted rate —
        the natural scale for interpreting a log-link GLM.
        """
        params_h = self._glm_h.params.rename("coef_h")
        params_a = self._glm_a.params.rename("coef_a")
        pval_h   = self._glm_h.pvalues.rename("pval_h")
        pval_a   = self._glm_a.pvalues.rename("pval_a")

        tbl = pd.concat([params_h, params_a, pval_h, pval_a], axis=1)
        tbl.insert(1, "exp_h", np.exp(tbl["coef_h"]))
        tbl.insert(4, "exp_a", np.exp(tbl["coef_a"]))
        return tbl.round(5)


# ── Convenience constructor ────────────────────────────────────────────────

def fit_poisson(train_df: pd.DataFrame) -> PoissonGLM:
    """Fit and return a PoissonGLM on train_df."""
    return PoissonGLM().fit(train_df)


# ── NegBin helpers ────────────────────────────────────────────────────────

def _estimate_alpha(y: np.ndarray, mu_hat: np.ndarray) -> float:
    """Moment estimator for NB2 dispersion, conditional on fitted values.

    From the NB2 variance equation Var(y) = mu + alpha*mu^2:
        E[(y - mu)^2 - mu] = alpha * mu^2
    Summing over training observations and solving:
        alpha_hat = sum((y - mu)^2 - mu) / sum(mu^2)

    This is the standard Cameron-Trivedi OLS auxiliary estimate —
    it conditions on the covariate-fitted mu, NOT on raw marginal counts,
    so it correctly measures the residual (within-cell) overdispersion.
    Clamped to [1e-4, 2.0] to keep the NB family numerically stable.
    """
    resid_sq = (y - mu_hat) ** 2
    alpha = float(np.sum(resid_sq - mu_hat) / np.sum(mu_hat ** 2))
    return float(np.clip(alpha, 1e-4, 2.0))


class NegBinGLM:
    """Two NegBin-2 GLMs (HC, AC) sharing one feature matrix.

    Estimation strategy — alpha estimated after covariates:
      1. Fit Poisson GLM to obtain fitted values mu_hat.
      2. Apply the Cameron-Trivedi moment estimator to get alpha from
         Poisson residuals (this conditions alpha on the covariates).
      3. Refit as GLM with NB2(alpha) family — coefficients then adjust
         for the overdispersion while holding alpha fixed.

    This is one step of the alternating algorithm; a single iteration
    is sufficient for large samples (16k+ rows).

    Exposes: .alpha_h, .alpha_a  (dispersion for each marginal)
             .alpha              (average, used for shared copula calls)
    """

    alpha_h: float
    alpha_a: float
    alpha: float

    def fit(self, train_df: pd.DataFrame) -> "NegBinGLM":
        required = set(POISSON_FEATURES) | {"HC", "AC", "league"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"Training data missing columns: {sorted(missing)}")

        y_h = train_df["HC"].to_numpy(dtype=float)
        y_a = train_df["AC"].to_numpy(dtype=float)

        # Step 1: Poisson fit to get initial mu estimates
        log.info("Step 1/2 — Poisson fits for alpha initialisation ...")
        pois_h = smf.glm(_FORMULA_HC, data=train_df, family=Poisson()).fit(disp=False)
        pois_a = smf.glm(_FORMULA_AC, data=train_df, family=Poisson()).fit(disp=False)

        mu_h0 = pois_h.fittedvalues.to_numpy(dtype=float)
        mu_a0 = pois_a.fittedvalues.to_numpy(dtype=float)

        # Step 2: Moment estimate of alpha from Poisson residuals
        self.alpha_h = _estimate_alpha(y_h, mu_h0)
        self.alpha_a = _estimate_alpha(y_a, mu_a0)
        self.alpha   = (self.alpha_h + self.alpha_a) / 2.0
        log.info(
            "alpha estimates: alpha_h=%.6f  alpha_a=%.6f  alpha_avg=%.6f",
            self.alpha_h, self.alpha_a, self.alpha,
        )

        # Step 3: Refit with NB2 family
        log.info("Step 2/2 — NB2 GLM fits (alpha fixed from step 1) ...")
        self._glm_h = smf.glm(
            _FORMULA_HC, data=train_df, family=NB_family(alpha=self.alpha_h)
        ).fit(disp=False)
        self._glm_a = smf.glm(
            _FORMULA_AC, data=train_df, family=NB_family(alpha=self.alpha_a)
        ).fit(disp=False)

        if not self._glm_h.converged:
            log.warning("HC NegBin GLM did not converge")
        if not self._glm_a.converged:
            log.warning("AC NegBin GLM did not converge")

        log.info(
            "HC NB2: deviance=%.4f  df=%d  AIC=%.1f",
            self._glm_h.deviance, self._glm_h.df_resid, self._glm_h.aic,
        )
        log.info(
            "AC NB2: deviance=%.4f  df=%d  AIC=%.1f",
            self._glm_a.deviance, self._glm_a.df_resid, self._glm_a.aic,
        )
        return self

    def predict_rates(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        mu_h = self._glm_h.predict(df).to_numpy(dtype=float)
        mu_a = self._glm_a.predict(df).to_numpy(dtype=float)
        return mu_h, mu_a

    @property
    def coef_table(self) -> pd.DataFrame:
        params_h = self._glm_h.params.rename("coef_h")
        params_a = self._glm_a.params.rename("coef_a")
        pval_h   = self._glm_h.pvalues.rename("pval_h")
        pval_a   = self._glm_a.pvalues.rename("pval_a")
        tbl = pd.concat([params_h, params_a, pval_h, pval_a], axis=1)
        tbl.insert(1, "exp_h", np.exp(tbl["coef_h"]))
        tbl.insert(4, "exp_a", np.exp(tbl["coef_a"]))
        return tbl.round(5)


def fit_negbin(train_df: pd.DataFrame) -> NegBinGLM:
    """Fit and return a NegBinGLM on train_df."""
    return NegBinGLM().fit(train_df)


# ── LightGBM model ────────────────────────────────────────────────────────

# League as a one-hot to keep the same feature set as the GLMs.
# LightGBM can handle categoricals natively but producing an explicit
# dummy set makes feature names unambiguous for importance reporting.

LGBM_PARAMS: dict = {
    "objective":        "poisson",      # Poisson log-likelihood, exp link
    "metric":           "poisson",
    "num_leaves":       15,             # spec: heavy regularisation
    "min_data_in_leaf": 200,            # spec
    "lambda_l2":        5.0,            # spec
    # Additional sensible defaults for small-data stability
    "learning_rate":    0.05,
    "n_estimators":     500,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "verbose":          -1,
    "n_jobs":           -1,
    "random_state":     42,
}


class LGBMModel:
    """Two LightGBM regressors (HC, AC) with Poisson objective.

    Feature matrix: the 12 POISSON_FEATURES + league one-hot dummies.
    Using league dummies instead of native categorical gives stable
    feature names and makes importance comparison fair against GLMs.

    Regularisation is spec-mandated: num_leaves=15, min_data_in_leaf=200,
    lambda_l2=5 — deliberately aggressive to prevent the boosted model
    from memorising league/season patterns that the GLM already captures.
    """

    def _build_X(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        """Build feature matrix from a match-level DataFrame.

        One-hot encodes league using the levels seen at fit time.
        During fit (fit=True) stores the league dummy column names.
        """
        X_num = df[POISSON_FEATURES].to_numpy(dtype=np.float64)

        league_dummies = pd.get_dummies(df["league"], prefix="league", dtype=float)
        if fit:
            self._league_cols = list(league_dummies.columns)
        else:
            # Align to training columns — fill missing levels with 0
            for col in self._league_cols:
                if col not in league_dummies.columns:
                    league_dummies[col] = 0.0
            league_dummies = league_dummies[self._league_cols]

        X_league = league_dummies.to_numpy(dtype=np.float64)
        return np.hstack([X_num, X_league])

    @property
    def feature_names(self) -> list[str]:
        return POISSON_FEATURES + self._league_cols

    def fit(self, train_df: pd.DataFrame) -> "LGBMModel":
        import lightgbm as lgb

        required = set(POISSON_FEATURES) | {"HC", "AC", "league"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"Training data missing columns: {sorted(missing)}")

        X = self._build_X(train_df, fit=True)
        y_h = train_df["HC"].to_numpy(dtype=float)
        y_a = train_df["AC"].to_numpy(dtype=float)

        log.info(
            "fitting LightGBM for HC (%d rows, %d features) ...",
            len(train_df), X.shape[1],
        )
        self._model_h = lgb.LGBMRegressor(**LGBM_PARAMS)
        self._model_h.fit(X, y_h, feature_name=self.feature_names)

        log.info("fitting LightGBM for AC ...")
        self._model_a = lgb.LGBMRegressor(**LGBM_PARAMS)
        self._model_a.fit(X, y_a, feature_name=self.feature_names)

        log.info(
            "HC: %d trees  best_iteration=%s",
            self._model_h.n_estimators_,
            getattr(self._model_h, "best_iteration_", "n/a"),
        )
        log.info(
            "AC: %d trees  best_iteration=%s",
            self._model_a.n_estimators_,
            getattr(self._model_a, "best_iteration_", "n/a"),
        )
        return self

    def predict_rates(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        X = self._build_X(df, fit=False)
        mu_h = self._model_h.predict(X).astype(float)
        mu_a = self._model_a.predict(X).astype(float)
        # Clamp to strictly positive (Poisson objective already ensures this
        # in practice, but guard against any tiny negative edge case)
        mu_h = np.maximum(mu_h, 1e-6)
        mu_a = np.maximum(mu_a, 1e-6)
        return mu_h, mu_a

    def gain_importance(self, top_n: int = 15) -> pd.DataFrame:
        """Feature importance by gain for both models, side by side.

        'gain' = total reduction in Poisson log-likelihood from splits on
        this feature, normalised to sum to 1.  More interpretable than
        split count because it weights informative splits higher.
        """
        names = self.feature_names

        gain_h = self._model_h.booster_.feature_importance(importance_type="gain")
        gain_a = self._model_a.booster_.feature_importance(importance_type="gain")

        tbl = pd.DataFrame({
            "feature": names,
            "gain_h":  gain_h / gain_h.sum(),
            "gain_a":  gain_a / gain_a.sum(),
        })
        # Rank by average gain across both models
        tbl["gain_avg"] = (tbl["gain_h"] + tbl["gain_a"]) / 2
        return (
            tbl.sort_values("gain_avg", ascending=False)
               .head(top_n)
               .reset_index(drop=True)
        )


def fit_lgbm(train_df: pd.DataFrame) -> LGBMModel:
    """Fit and return an LGBMModel on train_df."""
    return LGBMModel().fit(train_df)


def run_lgbm() -> None:
    """CLI runner: fit LightGBM, score with NB copula, log as lgbm_negbin_copula."""
    features = pd.read_parquet(FEATURES_PARQUET)
    log.info("loaded features.parquet: %d rows", len(features))

    train = features[features["season"].isin(TRAIN_SEASONS)].copy()
    val   = features[features["season"].isin(VAL_SEASONS)].copy()
    log.info("train: %d rows | val: %d rows", len(train), len(val))

    # ── Fit LightGBM ─────────────────────────────────────────────────────
    lgbm_model = fit_lgbm(train)

    # ── Reuse NB alpha + rho from NB training fit ─────────────────────────
    # The marginal overdispersion (alpha) and within-match correlation (rho)
    # are properties of the data, not of the rate model. We estimate them
    # from the NB GLM residuals on the same training set and reuse them
    # for the copula regardless of which rate model feeds in mu_h/mu_a.
    log.info("fitting NegBin GLM to estimate alpha and rho ...")
    nb_model = fit_negbin(train)

    mu_h_train_nb, mu_a_train_nb = nb_model.predict_rates(train)
    rho = estimate_rho(
        mu_h_train_nb, mu_a_train_nb,
        train["HC"].to_numpy(dtype=float),
        train["AC"].to_numpy(dtype=float),
    )
    alpha = nb_model.alpha

    log.info("alpha = %.6f  rho = %.6f", alpha, rho)

    # ── Evaluate ──────────────────────────────────────────────────────────
    lgbm_copula_fn = partial(diff_dist_copula_batch, alpha=alpha, rho=rho)

    log.info("evaluating lgbm_negbin_copula ...")
    m_lgbm = evaluate_batch(
        lgbm_model, val, lgbm_copula_fn, label="lgbm_negbin_copula"
    )
    log_metrics(m_lgbm, "lgbm_negbin_copula")

    # ── RPS comparison table ──────────────────────────────────────────────
    all_metrics = _load_all_metrics()
    run_order = [
        "baseline_naive",
        "poisson_glm_no_share",
        "negbin_independent",
        "negbin_copula",
        "poisson_copula",
        "lgbm_negbin_copula",
    ]
    log.info("")
    log.info("=" * 65)
    log.info("RPS COMPARISON TABLE (validation season %s)", VAL_SEASONS)
    log.info("=" * 65)
    log.info("%-26s  %10s  %12s  %8s  %8s",
             "run", "mean_rps", "mean_ll", "mae_hc", "mae_ac")
    log.info("-" * 65)
    baseline_rps = all_metrics.get("baseline_naive", {}).get("mean_rps")
    for label in run_order:
        if label not in all_metrics:
            continue
        m = all_metrics[label]
        delta = ""
        if baseline_rps and label != "baseline_naive":
            d = m["mean_rps"] - baseline_rps
            delta = f"  ({'+' if d >= 0 else ''}{d:.6f})"
        log.info("%-26s  %10.6f  %12.6f  %8.4f  %8.4f%s",
                 label, m["mean_rps"], m["mean_log_loss"],
                 m["mae_hc"], m["mae_ac"], delta)
    log.info("=" * 65)

    # ── Feature importance ────────────────────────────────────────────────
    top15 = lgbm_model.gain_importance(top_n=15)
    log.info("")
    log.info("TOP 15 FEATURES BY GAIN (normalised to sum=1)")
    log.info("%-36s  %10s  %10s  %10s",
             "feature", "gain_h", "gain_a", "gain_avg")
    log.info("-" * 70)
    for _, row in top15.iterrows():
        log.info("%-36s  %10.4f  %10.4f  %10.4f",
                 row["feature"], row["gain_h"], row["gain_a"], row["gain_avg"])



def _load_all_metrics() -> dict:
    if not METRICS_JSON.exists():
        return {}
    with METRICS_JSON.open(encoding="utf-8") as f:
        return json.load(f)


def _log_coef_table(model, title: str) -> None:
    tbl = model.coef_table
    log.info("")
    log.info("%s", title)
    log.info(
        "%-36s  %8s %8s %7s    %8s %8s %7s",
        "parameter", "coef_h", "exp_h", "pval_h",
                     "coef_a", "exp_a", "pval_a",
    )
    log.info("-" * 85)
    for name, row in tbl.iterrows():
        log.info(
            "%-36s  %8.4f %8.4f %7.4f    %8.4f %8.4f %7.4f",
            name,
            row["coef_h"], row["exp_h"], row["pval_h"],
            row["coef_a"], row["exp_a"], row["pval_a"],
        )


def run() -> None:
    features = pd.read_parquet(FEATURES_PARQUET)
    log.info("loaded features.parquet: %d rows", len(features))

    train = features[features["season"].isin(TRAIN_SEASONS)].copy()
    val   = features[features["season"].isin(VAL_SEASONS)].copy()
    log.info("train: %d rows | val: %d rows", len(train), len(val))

    # ── Fit both GLMs ────────────────────────────────────────────────────
    log.info("=" * 65)
    log.info("Fitting Poisson GLM ...")
    poisson_model = fit_poisson(train)

    log.info("")
    log.info("Fitting NegBin GLM ...")
    nb_model = fit_negbin(train)

    # ── Estimate rho from NB training residuals ──────────────────────────
    mu_h_train, mu_a_train = nb_model.predict_rates(train)
    rho = estimate_rho(
        mu_h_train, mu_a_train,
        train["HC"].to_numpy(dtype=float),
        train["AC"].to_numpy(dtype=float),
    )
    log.info("")
    log.info("Pearson residual correlation rho = %.6f", rho)
    log.info("(negative rho confirms the zero-sum corner pressure effect)")

    # ── Copula batch functions (alpha and rho fixed for all matches) ──────
    copula_fn = partial(diff_dist_copula_batch, alpha=nb_model.alpha, rho=rho)

    # ── Evaluate all three new configurations ────────────────────────────
    log.info("")
    log.info("Evaluating negbin_independent ...")
    m_nb_ind = evaluate_batch(
        nb_model, val, diff_dist_independent_batch, label="negbin_independent"
    )
    log_metrics(m_nb_ind, "negbin_independent")

    log.info("Evaluating negbin_copula (n_sim=20000, may take ~30s) ...")
    m_nb_cop = evaluate_batch(
        nb_model, val, copula_fn, label="negbin_copula"
    )
    log_metrics(m_nb_cop, "negbin_copula")

    log.info("Evaluating poisson_copula ...")
    m_po_cop = evaluate_batch(
        poisson_model, val, copula_fn, label="poisson_copula"
    )
    log_metrics(m_po_cop, "poisson_copula")

    # ── Full RPS comparison table ─────────────────────────────────────────
    all_metrics = _load_all_metrics()
    run_order = [
        "baseline_naive",
        "poisson_glm_no_share",
        "negbin_independent",
        "negbin_copula",
        "poisson_copula",
    ]
    log.info("")
    log.info("=" * 65)
    log.info("RPS COMPARISON TABLE (validation season %s)", VAL_SEASONS)
    log.info("=" * 65)
    log.info("%-26s  %10s  %12s  %8s  %8s",
             "run", "mean_rps", "mean_ll", "mae_hc", "mae_ac")
    log.info("-" * 65)
    baseline_rps = all_metrics.get("baseline_naive", {}).get("mean_rps")
    for run_label in run_order:
        if run_label not in all_metrics:
            continue
        m = all_metrics[run_label]
        delta = ""
        if baseline_rps and run_label != "baseline_naive":
            d = m["mean_rps"] - baseline_rps
            delta = f"  ({'+' if d >= 0 else ''}{d:.6f})"
        log.info("%-26s  %10.6f  %12.6f  %8.4f  %8.4f%s",
                 run_label,
                 m["mean_rps"], m["mean_log_loss"],
                 m["mae_hc"], m["mae_ac"],
                 delta)
    log.info("=" * 65)

    # ── Key parameters ───────────────────────────────────────────────────
    log.info("")
    log.info("KEY PARAMETERS")
    log.info("  NB alpha_h = %.6f  (HC model dispersion)", nb_model.alpha_h)
    log.info("  NB alpha_a = %.6f  (AC model dispersion)", nb_model.alpha_a)
    log.info("  NB alpha   = %.6f  (shared, used in copula)", nb_model.alpha)
    log.info("  rho        = %.6f  (Pearson residual corr)", rho)
    log.info("  Overdispersion: VMR_HC = %.3f, VMR_AC = %.3f",
             1 + nb_model.alpha_h * mu_h_train.mean(),
             1 + nb_model.alpha_a * mu_a_train.mean())

    # ── NegBin coefficient table ─────────────────────────────────────────
    _log_coef_table(
        nb_model,
        "NEGBIN COEFFICIENT TABLE (log scale; exp = rate multiplier)"
    )
    log.info("")
    log.info("Intercept is the log-rate for D1 with all features at zero.")
    log.info("League coefficients are offsets from D1 (reference category).")
