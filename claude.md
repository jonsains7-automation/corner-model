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
- duckdb, jupyterlab (added 2026-12-22)
- Environment: uv (`pyproject.toml` + `uv.lock`, venv in `.venv/`). Run
  everything as `uv run python -m src <stage>`; tests as `uv run pytest`.
  Replaces the conda env and `requirements.txt` (2026-12-22); pandas is
  held below 3 to match what the conda env ran.
- Dev tools: ruff (lint) via pre-commit on every commit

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

   Exception, measured and deliberate (2026-10-09): **2020-21 and 2021-22 are
   excluded from training.** They were played behind closed doors / with
   partial crowds, which removes most of the home advantage (mean home-minus-
   away corners 0.459 and 0.781, against ~0.98 in a normal season). Keeping
   them biased predicted home dominance down by ~0.23 corners and was the
   cause of the ≥+5 calibration miss. Dropping them improves calibration and
   RPS together. Time ordering is untouched — every training season is still
   strictly earlier than validation. `src/train_window.py` measures the
   alternatives; re-run it before revisiting.

3. **Do not touch the test season** until explicitly instructed.

4. **Baseline first.** No model gets built before the naive baseline is
   scored and logged.

5. **Ask before adding dependencies** beyond the stack above.

6. **Write the pipeline stage-by-stage to parquet.** Each stage must be
   re-runnable independently without re-downloading data.

## Data source
football-data.co.uk season CSVs.
URL pattern: `https://www.football-data.co.uk/mmz4281/{season}/{league}.csv`
Leagues: E0, E1, E2, E3, D1, SP1, I1, F1
Seasons: 1718 through 2627

Key columns: Date, HomeTeam, AwayTeam, FTHG, FTAG, HC, AC, HS, AS, HST, AST
`HC`/`AC` are home/away corners — these are the targets.
Encoding is `latin-1`. Dates are `dayfirst=True`.

Also carried into the parquet but **not** used as features: HF/AF (fouls),
HY/AY (yellows), Referee. They are game-state proxies worth testing, but
rule 1 requires a leakage comment and a measured result before any of them
earns a place in the feature matrix. Referee is absent from D1/F1/I1/SP1 —
only the English divisions publish it, so expect NaNs there by design.

Seasons still in progress are listed in `LIVE_SEASONS` and re-downloaded on
every ingest; finished seasons are skipped once on disk.

Upcoming fixtures: `https://www.football-data.co.uk/fixtures.csv` — a rolling
~4-day horizon across 22 divisions. Note its first column header carries a
UTF-8 BOM, so read it with `utf-8-sig` or `Div` silently won't resolve.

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

## Session start
Before any work, read: the latest section of `NOTES.md`, the Open section of
`QUESTIONS.md`, and any `LEARNING_LOG.md` entry whose Actual is still blank.
Don't read the full history unless the task needs it.

`MY_NOTES.md` is Jon's own file. Read it freely, but never edit, rewrite,
reformat, move or delete it, even when asked to tidy or update "the notes".
If something there looks wrong or out of date, say so in chat.

## Learning mode (added 2026-10-13)
I am using this project to become an expert, not just to get output. These
rules sit alongside the rules above; where they conflict, these win.

1. Before writing any modelling or data code, state in 3–6 bullets what you
   are about to do, the alternatives you considered, and why this choice.
   Wait for my OK.
2. Before running any experiment, ask me for my predicted result (metric and
   direction). Record my prediction and the actual result in
   `LEARNING_LOG.md`, one numbered entry per experiment, alongside the run
   label used in `output/metrics.json`. The prediction and the run may fall
   in different sessions; `NOTES.md` refers to experiments by number only.
3. After each stage, write a 10-line "What I did and why" in plain English,
   then ask me two questions that test whether I understood the key decision.
4. Flag every place where leakage, train/serve skew or a silent assumption
   could enter — in addition to the leakage comments rule 1 already requires.
5. Never silently change a metric, a split strategy, the training window or a
   hyperparameter. Say so first.
6. When I ask "explain", explain the maths, not just the code — this
   overrides "do not explain basic statistics" for that answer.
7. Keep `DECISIONS.md`: one line per modelling decision, dated, with the
   reason. Back-fill it from this file's dated exceptions on first use.
