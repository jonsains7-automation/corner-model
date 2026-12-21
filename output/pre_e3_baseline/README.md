# Pre-E3 baseline snapshot (2026-10-09)

The leaderboard and calibration table as they stood *before* League 2 (E3) was
added to `LEAGUES` and the live 2026/27 season was ingested. Training data grew
from 7 leagues to 8 (+4,958 E3 matches), so every number in `output/metrics.json`
was recomputed on a different dataset and is no longer comparable to the figures
quoted in `QUESTIONS.md` or in earlier analysis.

Kept because `evaluate.log_metrics` overwrites each label in place: without this
copy the original numbers would be unrecoverable.

Baseline figures as of this snapshot (validation = 2023-24):

| label | mean RPS |
|---|---|
| baseline_naive | 0.08596166 |
| poisson_glm | 0.08049638 |
| poisson_glm_no_share | 0.08048887 |
| negbin_independent | 0.08048969 |
| negbin_copula | 0.07911176 |
| poisson_copula | 0.07911209 |
| lgbm_negbin_copula | 0.07925327 |

The >=+5 calibration miss recorded in QUESTIONS.md (19.60% predicted vs 22.77%
observed) belongs to THIS snapshot. Phase 3 of the tail investigation must
re-measure against the post-E3 numbers, not these.
