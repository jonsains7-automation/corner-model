# Notes — Open Questions & Resolutions

Log of open questions raised during development, and how/when they were resolved.
Update this file whenever a question is opened or closed — do not let it drift from the conversation.

## Open

- **≥+5 bucket underestimated by negbin_copula.** Predicted 19.60% vs
  observed 22.77% (3.16pp off) on validation — the only miscalibrated
  bucket. Possibly a too-thin tail from constant rho/alpha across all
  match rates. Needs investigation before trusting the model on extreme
  handicap lines. See resolved item below for the full calibration run.

  **Those two figures are now stale** (2026-10-09): they were measured on the
  pre-E3 dataset at n=2798, and validation is now n=3368 with League 2
  included. `alpha` moved 0.077394 → 0.076336 and `rho` −0.193258 →
  −0.188445, so the tail must be re-measured before it is fixed, and the
  0.07911 acceptance bar rebaselines to **0.078778**. The binned alpha/rho
  investigation is unaffected in design — only its inputs change.

- **`metrics.json` holds two unrefreshable pre-E3 entries.** `poisson_glm` and
  `poisson_glm_no_share` are written by no code path in the current `src/` —
  orphans from a deleted earlier model, scored on n=2798 before League 2
  existed. Every other label has been re-scored on n=3368. They still print
  in the leaderboard, where their deltas against the new baseline are
  meaningless. Left in place rather than deleted (the full pre-E3 set is
  snapshotted at `output/pre_e3_baseline/`); decide whether to prune them or
  resurrect the model that produced them.

- **`lgbm_negbin_copula` now edges `negbin_copula`** — 0.078771 vs 0.078778
  post-E3, having *lost* 0.079253 vs 0.079112 pre-E3. The gap is 7e-6, which
  is noise, not a result, and is not grounds for switching the production
  model. Noted only so the flip isn't mistaken for a finding later.

- **Fouls / cards / referee are ingested but unused.** `HF`/`AF`, `HY`/`AY`
  and `Referee` now land in `matches.parquet` and are deliberately absent from
  the feature matrix (confirmed in the `features` stage output). Whether they
  earn a place is an open, measured question; rule 1 requires a leakage
  comment on each before it goes in. `Referee` is NaN for D1/F1/I1/SP1 by
  design — only the English divisions publish it.

- **Q6/Q7 notebook outputs are now stale.** The 2025/26 season data
  addition (see resolved item below) changed team histories materially
  (e.g. Southampton relegated to E1) — the executed outputs currently in
  `notebooks/explore.ipynb` for Q6 and Q7 were computed before this
  update and no longer reflect current form or league membership. Rerun
  those cells to refresh.

## Resolved

- **Project isolated, environment rebuilt, data refreshed.** (2026-10-09)
  Three things that all had to happen before anything else could.

  *Isolation.* The project lived in `.gemini/antigravity/scratch/corner-model`
  — inside another tool's scratch directory, with **zero git commits**, so
  every file was one cleanup away from gone. Now at
  `OneDrive/Documents/code/corner-model`, OneDrive-backed, history intact, and
  the parent golf repo's `.gitignore` excludes it (verified with
  `git check-ignore -v`) so it can't be swept into that repo's history.

  *Environment.* Nothing ran at all. The project used the shared Miniconda
  base env: Python 3.9.7 (claude.md specifies 3.11+) with numpy 2.0.2 against
  pandas/statsmodels/lightgbm/matplotlib built for numpy 1.x — all four died
  on import with "numpy.dtype size changed". Now a dedicated conda env
  `corner-model` on **Python 3.11.17**, with `requirements.txt` pinning the
  stack. Full pipeline re-runs end to end: ingest → reshape → features →
  check → baseline → negbin → lgbm.

  *Data.* Added `E3` (League 2) to `LEAGUES` and `"2627"` to `SEASONS`, plus a
  new `LIVE_SEASONS` list that `download_csvs()` re-fetches every run.
  Previously any file already on disk was skipped, which is right for a
  finished season and wrong for one in progress: current form would freeze at
  whenever the file first landed, and current form is exactly what the fixture
  predictions are built from. Verified — a second ingest re-downloads the 8
  live files and leaves the finished seasons' mtimes untouched.

  `matches.parquet` went from 7 leagues to 8 and now holds **31,286 matches to
  2026-10-03** (E3 contributes 4,958). Leakage check passes, including on an
  E3 row. Post-refresh validation leaderboard (n=3368, was n=2798):

  | label | pre-E3 | post-E3 |
  |---|---|---|
  | baseline_naive | 0.085962 | 0.085015 *(n=3408)* |
  | negbin_independent | 0.080490 | 0.080100 |
  | negbin_copula | 0.079112 | **0.078778** |
  | poisson_copula | 0.079112 | 0.078778 |
  | lgbm_negbin_copula | 0.079253 | 0.078771 |

  Pre-E3 numbers and the old calibration table are preserved under
  `output/pre_e3_baseline/` — `evaluate.log_metrics` overwrites each label in
  place, so without that copy they would have been unrecoverable.

  E3 was a hard prerequisite, not a nice-to-have: **7 of the 72 teams** in the
  current E1/E2/E3 fixture round (Barnet, Chesterfield, Colchester, Grimsby,
  Newport County, Salford, York) have no history in any other division, so
  `predict_match` would have raised on every fixture involving them. Its
  league coefficient is insignificant (p=0.11/0.11) — League 2 corner rates
  aren't distinguishable from the D1 reference, which is a finding, not a
  problem.

  Side effects worth knowing: **`scikit-learn` had to be installed.**
  `models.py` uses `lgb.LGBMRegressor`, and lightgbm's sklearn API raises
  `LightGBMError` without it, so it was always a real requirement of
  committed code — merely absent from the stack list in claude.md and from
  `requirements.txt`. The `lgbm` stage was dead until it was added. Also
  removed the deprecated `infer_datetime_format` argument from `ingest.py`.
  Date integrity checked per season: zero nulls, every season inside its own
  window bar 1920, which genuinely ran to 2020-08-02 (COVID).

- **Upcoming fixtures feed.** (2026-10-09) New `src/fixtures.py` and a
  `python -m src fixtures` stage. Source is
  `https://www.football-data.co.uk/fixtures.csv` — same publisher as the
  historical season CSVs, which is the point: team-name spellings agree with
  the training data, so fixtures join to history with **zero unmatched across
  all 72 teams** and no mapping table is needed. 199 fixtures across 22
  divisions on a rolling ~4-day horizon; 36 in the E1/E2/E3 betting scope, all
  36 priceable.

  Gotcha, now covered by a regression test: the file ships a **UTF-8 BOM on
  its first column header**, so decoded as anything but `utf-8-sig` the `Div`
  column becomes `﻿Div` and every reference to it raises `KeyError`.

  `load_fixtures()` annotates rather than filters — a fixture the model can't
  price keeps its row and gains an `unpriceable_reason`, so it stays visible
  in the interface instead of silently disappearing. Spot-checked
  `predict_match` across all three divisions (West Ham v QPR E1, Mansfield v
  Bromley E2, York v Northampton E3): all return distributions summing to
  exactly 1.000000.

  First tests in the project: `tests/test_fixtures.py`, 6 passing, all
  offline. One caught a real defect while being written — the
  unparseable-date guard was dead code, because pandas raises
  `DateParseError` rather than yielding `NaT`, so a bad feed surfaced an
  opaque pandas error naming only the first bad row. It now coerces first and
  reports every offending row with its division and teams.

- **Added 2025/26 season data.** (2026-07-22) `SEASONS` in `src/config.py`
  now includes `"2526"` (was capped at `"2425"`). Ran `ingest` → `reshape`
  → `features` to rebuild the pipeline; football-data.co.uk already has
  the full 2025/26 season (380 E0 matches — a complete 38-round season,
  data now runs to 2026-05-24). `TRAIN_SEASONS`/`VAL_SEASONS`/`TEST_SEASONS`
  were deliberately left unchanged (still end at 2223/2324/2425
  respectively) — 2526 is not used for fitting or evaluation, only for
  building "as of today" features in `predict.py`/`predict_match`, which
  was the actual goal (predictions were previously frozen at end-of-
  2024-25 form).

  Noted in passing: Southampton's most recent league is now `E1`
  (Championship) — they were relegated at the end of 2024-25. Any
  "current Premier League teams" list (e.g. the Q7 strength ranking)
  needs to be re-derived now that league membership has changed; see
  the open item above.

- **How much does predicted corner outcome vary with team strength?**
  (2026-07-22) Added "Q7 — Strength Contrast" to `notebooks/explore.ipynb`.
  Ranked current EPL (`E0`) teams by `points_r20` as of today (data ends
  2025-05-25, so this is end-of-2024-25-season form — no 2025-26 data
  exists yet). Strongest 2: Man City, Liverpool. Weakest 2: Southampton,
  Ipswich. Paired by rank and predicted both venues each (4 fixtures),
  bucketing each into P(home more), P(away more), P(equal), against
  observed head-to-head frequency in the same venue direction.

  Model tracks the strength gap clearly and home advantage shows through:
  Man City (H) vs Southampton (A): model 0.838/0.106/0.055 (home/away/equal)
  vs observed 0.714/0.000/0.286 (n=7). Southampton (H) vs Man City (A):
  model 0.202/0.716/0.082 vs observed 0.000/0.857/0.143 (n=7) — the model
  correctly flips favorite when venue flips, and observed data never once
  has Southampton out-cornering City in either direction. Liverpool vs
  Ipswich pair has only n=1 per direction (Ipswich promoted for 2024-25)
  — model still shows the same directional swing (0.901/0.062 home vs
  0.148/0.786 away) but the "observed" comparison there is a single-match
  anecdote, not a real base rate; flagged explicitly in the notebook.

- **Single-fixture prediction interface.** (2026-07-22) Added
  `src/predict.py` with `predict_match(home_team, away_team, as_of_date)`.
  Builds r20 rolling features + rest_days as of the given date by
  appending a hypothetical row to the team's real history and running it
  through `src.features.build_features` — reuses the exact
  shift(1)-before-rolling logic from training, so predict-time features
  can't drift from training-time features. Scores with `negbin_copula`
  (fit on TRAIN_SEASONS, cached at module level). Raises `ValueError` for
  unknown/insufficient team history (fewer than 6 prior matches, the r20
  min_periods) or a home/away league mismatch.

  Sign convention confirmed against `evaluate.py`/`reshape.py`: the
  difference is always HC − AC (home minus away), so e.g. bucket "-1"
  means the home team took **one fewer** corner than the away team.

  Table returns individual buckets "-8".."+8" plus two tail rows,
  "<=-9" and ">=+9", that absorb everything beyond ±8 — probabilities
  always sum to exactly 1.0 across the table, so "the full distribution"
  is genuinely complete rather than truncated. `plot=True` (default)
  also saves a bar chart to
  `output/predict_<home>_vs_<away>_<date>.png` (tail buckets shown in
  grey to distinguish them from individual lines).

  Verified against Arsenal vs Chelsea (2025-08-16): mu_h=5.68, mu_a=4.05,
  mode at bucket "+1" (p=0.1055, fair odds 9.48), table sums to 1.00000.

  `predict_match` now also stashes `mu_h`/`mu_a`/`chart_path` on the
  returned DataFrame's `.attrs`, so callers (notebook or otherwise) don't
  need to re-derive the chart filename themselves.

  Added a "Q6 — Single-Fixture Prediction" section to
  `notebooks/explore.ipynb`: one cell sets `HOME_TEAM`/`AWAY_TEAM`/
  `AS_OF_DATE` and displays the styled table, a second cell shows a
  dynamic markdown heading ("{home} vs {away} — {date}") followed by the
  saved chart. Editing the three variables and rerunning those two cells
  is now the whole workflow for a new prediction. Executed in place —
  both cells hold live output.

- **Is negbin_copula calibrated per bucket?** (2026-07-22)
  Implemented `calibration_table` bucketing as ≤-5, -4..+4 individually,
  ≥+5 (`src/evaluate.py` — fixed `_CAL_EDGES`/`_CAL_LABELS`, and removed a
  dead/unused `bucket` variable left in the per-match loop). Ran it for
  `negbin_copula` (current best model, mean_rps=0.07911) on the validation
  season (2023-24, n=2798).

  All 11 buckets are within 2 percentage points of observed frequency
  **except ≥+5**: predicted 19.60% vs observed 22.77% (off by 3.16pp) —
  the model underestimates the probability of large home-corner blowouts.
  Every other bucket calibrates well (worst of the rest is ≤-5 at 0.25pp).

  Plot (`output/calibration_negbin_copula.png`) and table
  (`output/calibration_negbin_copula.csv`) saved; same analysis added as
  live cells (Q5) in `notebooks/explore.ipynb`, executed in place.

  Open follow-up: the ≥+5 underestimate suggests the NB2 marginal or the
  copula's constant rho may be too thin-tailed for blowout matches —
  worth checking if rho or alpha varies with the predicted rate before
  trusting the model for extreme handicap lines.

- **Copula effect on distribution width vs. sign of rho.** (2026-07-22)
  Fitted rho (Pearson residual correlation between HC/AC, estimated on the
  NB2 training residuals per `estimate_rho`) is **rho = -0.193258** —
  negative, as `models.py` already asserted ("zero-sum corner pressure
  effect": a match with a strong home corner rate tends to have a
  suppressed away corner rate, and vice versa). NB alpha (shared,
  used in the copula) = 0.077394.

  Diagnostic fixture: Sheffield Weds vs Southampton, 2023-08-04
  (mu_h=7.00, mu_a=3.13). Plotted `diff_dist_independent` vs
  `diff_dist_copula` on the same axes → saved to
  `output/rho_diagnostic_fixture.png`.

  Result: the copula distribution is **wider** than the independent one
  (Var = 16.69 vs 10.08, delta +6.61).

  Reconciliation: Var(H−A) = Var(H) + Var(A) − 2·Cov(H,A). With rho < 0,
  Cov(H,A) < 0, so −2·Cov(H,A) is positive and adds variance relative to
  the independent case. A negative correlation between home and away
  corners means the two counts don't offset each other as much as
  independence would suggest — extreme differences become more likely,
  not less — so the wider copula distribution is exactly what the sign
  of rho predicts. No inconsistency.
