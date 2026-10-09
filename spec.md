# Pipeline Spec

## Stage 1 — ingest
`src/ingest.py`
Download all league/season CSVs to `data/raw/`. Skip files already present.
Concatenate, add `league` and `season` columns, parse dates, drop rows with
null HC or AC. Output `data/processed/matches.parquet`.
Expect roughly 18,000 rows after cleaning.

## Stage 2 — long format
`src/reshape.py`
Convert match-level to team-match long format: two rows per match, one per
team. Columns: date, league, season, team, opp, is_home, corners_for,
corners_against, shots_for, shots_against, sot_for, sot_against, goals_for,
goals_against, points.
Output `data/processed/team_matches.parquet`.

## Stage 3 — features
`src/features.py`
Per team, sorted by date, rolling means over windows (10, 20, 30) of:
points, corners_for, corners_against, shots_for, shots_against, sot_for,
sot_against. Must use `.shift(1)` before `.rolling()`.
`min_periods = max(3, window // 3)`.

Derived: corner_share_r20, shot_share_r20, rest_days (capped at 21).

Rejoin to match level with `_h` and `_w` suffixes. Drop rows with null
features. Output `data/processed/features.parquet`.

## Stage 4 — models
`src/models.py`
- `fit_poisson(train_df)` → two statsmodels GLMs
- `fit_negbin(train_df)` → two NB GLMs, α estimated after covariates
- `fit_lgbm(train_df)` → two LightGBM regressors, Poisson objective,
  heavy regularisation (num_leaves 15, min_data_in_leaf 200, lambda_l2 5)

Each returns an object exposing `predict_rates(df) -> (mu_h, mu_a)`.

## Stage 5 — distribution
`src/distribution.py`
- `diff_dist_independent(mu_h, mu_a, kmax=20)` — outer product, diagonal sums
- `diff_dist_copula(mu_h, mu_a, alpha, rho, n_sim=20000)` — Gaussian copula
  over NB marginals
- `estimate_rho(fitted_h, fitted_a, actual_h, actual_a)` — Pearson residual
  correlation

Both return `(diffs: np.ndarray, probs: np.ndarray)` over a fixed support
of -15..+15 so outputs are directly comparable.

## Stage 6 — evaluation
`src/evaluate.py`
- `rps(probs, outcome_idx)` — ranked probability score
- `evaluate(model, df, dist_fn) -> dict` — mean RPS, log loss, MAE on rates
- `calibration_table(preds, actuals)` — observed vs predicted per bucket
- Append results to `output/metrics.json` keyed by run label

## Stage 7 — baseline
`src/baseline.py`
Naive: league mean corners for home and away, no features. Score it. This
is the number every model must beat.
