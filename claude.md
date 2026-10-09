# Corner Handicap Model

## Objective
Pre-match model producing a probability distribution over corner difference
(home corners − away corners) for football matches. Output feeds handicap
betting decisions. No in-play, no player-level data.

## Owner context
Experienced Python developer, strong maths background, prior work on
count-based sports models (golf scoring). Do not explain basic statistics
or Python idioms. Do explain non-obvious modelling choices.

## Tech stack
- Python 3.11+
- pandas, numpy, scipy, statsmodels, lightgbm, matplotlib
- No notebooks in src/ — plain .py modules, importable and testable
- pytest for tests

## Project structure
```
data/raw/         downloaded CSVs, never modified
data/processed/   parquet outputs of each pipeline stage
src/              pipeline modules
notebooks/        exploration only, never load-bearing
output/           plots, metrics, model artefacts
```

## Non-negotiable rules

1. **No leakage.** Every feature must derive only from matches with a
   strictly earlier date than the match it describes. Rolling windows must
   use `.shift(1)` before `.rolling()`. If you write a feature, state in a
   comment which matches it can see.

2. **Time-based splits only.** Never `train_test_split` with shuffle.
   Train ≤ 2022-23, validate 2023-24, test 2024-25 held out.

3. **Do not touch the test season** until explicitly instructed.

4. **Baseline first.** No model gets built before the naive baseline is
   scored and logged.

5. **Ask before adding dependencies** beyond the stack above.

6. **Write the pipeline stage-by-stage to parquet.** Each stage must be
   re-runnable independently without re-downloading data.

## Data source
football-data.co.uk season CSVs.
URL pattern: `https://www.football-data.co.uk/mmz4281/{season}/{league}.csv`
Leagues: E0, E1, E2, D1, SP1, I1, F1
Seasons: 1718 through 2425

Key columns: Date, HomeTeam, AwayTeam, FTHG, FTAG, HC, AC, HS, AS, HST, AST
`HC`/`AC` are home/away corners — these are the targets.
Encoding is `latin-1`. Dates are `dayfirst=True`.

## Modelling approach
Two count models (home corners, away corners) sharing one feature matrix.
Each predicts a rate μ. Attach a count distribution (Poisson, then negative
binomial). Combine into a joint distribution respecting the correlation
between the two counts. Read the difference distribution off the joint.

Convolution assumes independence — that is wrong here and the copula step
corrects it. Do not skip it without checking the residual correlation.

## Metrics
- Ranked probability score (primary — respects ordering of the difference)
- Log loss on bucketed difference
- Calibration: predicted vs observed frequency per bucket
Log every model's metrics to `output/metrics.json` with a run label.

## Style
- Type hints on function signatures
- Docstrings only where the intent isn't obvious from the name
- No `print` in modules — use `logging`
- Fail loudly on unexpected data shapes; no silent `.fillna(0)`
