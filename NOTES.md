# Notes — Open Questions & Resolutions

Log of open questions raised during development, and how/when they were resolved.
Update this file whenever a question is opened or closed — do not let it drift from the conversation.

## Open

- **≥+5 tail: residual of about −2.1pp accepted, not closed.** (2026-10-09,
  updated 2026-10-13) The cause was **two behind-closed-doors COVID seasons
  inside `TRAIN_SEASONS`**, not the copula — full chain of evidence in the
  Resolved section below. Jon chose hard exclusion, which is applied:
  `TRAIN_SEASONS` is now 1718/1819/1920/2223. Recency weighting and an
  explicit crowd term were the alternatives considered and not taken.

  Residual after that window: tail miss −0.0213, gap bias −0.1445 (from
  −0.2337). Not closed. Part of the remainder is that the
  validation season itself is an outlier — 2023-24's gap of 1.099 is the
  highest of any season in the dataset, so a model fit on anything else is
  biased low against it almost by definition. Chasing that last piece by
  inflating variance is specifically rejected (see `tail_sweep` below).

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

- **Cloudflare hardened after ~10 page loads in an hour; the −2 line is
  unverified.** (2026-10-09) The scraper works: it read the Corner Handicap
  ladder twice, correctly assigning both columns. But the ladder opens showing
  only the five shortest prices per side (all *positive* handicaps), and the
  "Show More" scoping bug was only fixed on the last attempt — by which point
  the challenge no longer self-clears within 25s and wants human interaction.
  Scraping was stopped for the day rather than retried, per the design.

  So the plan's verification case — **West Ham −2 at best 11/10 vs bet365's
  10/11** — is still unconfirmed. What *is* confirmed: the grid is best-price
  (class `ExpanderBestOddsColumn`), the positive half of the ladder parses
  correctly, and the fractional→decimal conversion is right.

  To finish it: open the fixture page once in the headed profile at
  `data/browser_profile/`, clear the challenge by hand (the cookie persists),
  then run `fetch_corner_ladder(..., use_cache=False)` and check the −2 line.
  Expect the negative lines to appear only after the scoped `_show_more` runs.

- **Scraped away-side prices are not yet trustworthy; cause unresolved.**
  (2026-10-13) The scraped QPR column does not price monotonically under the
  confirmed push convention: +4 at 1.533 against +3.5 at 1.455, and +3 at
  1.833 against +2.5 at 1.727. Under push a whole line strictly dominates the
  half line below it (identical wins, some losses become pushes), so it must
  be the shorter price, and it is not.

  The parse is *not* at fault -- the raw markup pairs each
  `MarketExpanderBetName` with the button immediately following it inside one
  `MarketExpanderBetWrapper`, and the home column (which renders in line
  order) has no inversions at all. So either that grid labels its lines by a
  different convention than the one in use here, or its half-lines are drawn
  from a neighbouring market. The cached expanded page holds the markup needed
  to settle it, so diagnosing costs no further requests.

  A monotonicity guard was added and then **removed**: its first form compared
  raw adjacent lines, which is wrong because two lines can share a win set,
  and it fired on a coherent ladder. A correct check must compare by (win set,
  whether the line can push), which was not worth carrying half-built. Until
  the grid is understood, prefer the paste path -- a human reads the line and
  its price off the same row, so the ambiguity cannot arise.

- **Bookmaker name is not captured by the scraper.** The best-odds grid shows
  the price but not who offers it; that needs the per-selection panel, a click
  per line, which is a tenfold increase in interactions for a field that is
  nice to have. `bookmaker` therefore comes back empty from
  `parse_corner_ladder` while the price is still the best available. The
  manual paste path does capture it. Worth revisiting only if a flagged price
  turns out to be hard to locate in practice.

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

- **Handicap convention settled, and the ladder rebuilt around it.**
  (2026-10-13) Jon's convention, worked through on his own example: a team at
  `+L` has an L-corner head start, so backing QPR +2 wins if the home side
  wins the corner count by 1 or fewer (or QPR lead), the **stake is returned**
  if the home side wins it by exactly 2, and it loses at 3 or more. Whole
  lines push, half lines cannot.

  Two wrong turns on the way, both reverted: an earlier reading mirrored the
  direction, and the market's own prices briefly suggested a 3-way market
  where the tie is a separate backable selection (bet365 does list "Tie +2" at
  7/1). Jon confirmed push twice, so push stands, recorded in
  `CORNER_HANDICAP_PUSHES_ON_TIE`. The price-coherence oddity that prompted
  the detour is logged as an open item against the *scraper*, not the maths.

  Fair odds take the push out of the book: `(W+L)/W`, i.e.
  `1/P(win | not a push)`. The naive `1/P(win)` counts a stake return as a
  loss, overstates fair odds on every whole line and would suppress real
  value. Worked example, QPR +2 off the live model: W=55.13%, push=9.70%,
  L=35.17%, so fair = 0.9030/0.5513 = **1.64**, not 1.81.

  `price_ladder` now returns **one row per line with both sides on it**, and
  the interface has no side column: a pair prints as "home -L" and "away +L",
  the two halves of row L. Paste entry still takes the handicap as the
  bookmaker writes it, per team, and maps it onto the row (home's sign
  flipped, away's kept), so nothing needs converting by hand.

  Verified end to end on the real West Ham v QPR prices: QPR +2 at 10/11 flags
  at +16.6% against fair 1.64, while West Ham -2 at 11/10 correctly does not
  flag against fair 2.57. 71 tests pass.

- **Rolling form ignores division, which distorts promoted and relegated
  sides.** (2026-10-13) `_team_rolling` groups by team only, so a form window
  crosses a division change untouched, and the `C(league)` fixed effect only
  shifts the overall corner rate by about 1% (E0 +0.046 vs E1 +0.036). It does
  nothing about a relegated side's strength *relative to weaker opposition*,
  which is the part that matters.

  West Ham, worst affected this round: 342 of their 350 matches are Premier
  League, so their r20 window is 12 PL plus 8 Championship. Net corner
  difference was **-1.17** across those PL games and **+1.88** across the
  Championship ones; the model works from the blend, about **0**. It therefore
  understates them by roughly 1.8 corners of net difference, and the predicted
  distribution should sit further right than it does.

  17 of the 72 teams in the round have a mixed-league window (worst: Bromley,
  Lincoln, Oxford, Cardiff, Wolves, Burnley). It self-corrects as the season
  runs -- by about match 20 the window is single-division -- so the bias is
  transient but at its maximum now.

  Not fixed, deliberately: a league-transition adjustment is a feature change,
  and rule 1 wants a leakage comment and a measured RPS result first. The
  interface marks affected fixtures "mixed division" and
  `interface.mixed_league_teams()` identifies them, so they can be skipped.

- **Current per-bucket calibration.** (2026-10-13) Validation 2023-24,
  n=3368, post-COVID-exclusion training window:

  | bucket | predicted | observed | miss |
  |---|---|---|---|
  | <=-5 | 9.80% | 10.36% | -0.57pp |
  | -4 | 4.55% | 4.19% | +0.37pp |
  | -3 | 5.95% | 5.61% | +0.34pp |
  | -2 | 7.30% | 6.83% | +0.47pp |
  | -1 | 8.62% | 8.08% | +0.54pp |
  | 0 | 9.46% | 8.79% | +0.67pp |
  | +1 | 9.80% | 9.80% | 0.00pp |
  | +2 | 9.36% | 9.20% | +0.16pp |
  | +3 | 8.34% | 8.46% | -0.12pp |
  | +4 | 7.05% | 6.77% | +0.28pp |
  | >=+5 | 19.78% | 21.91% | **-2.13pp** |

  Both tails are light and the centre-left heavy: the model is slightly too
  narrow and too conservative about large home-corner wins. Practical reading
  -- push the >=+5 region up, take it out of the -1/0 middle, leave the rest.
  The tail figures are aggregates, so how the 2.13pp distributes across
  +5..>=+9 individually is unmeasured.

- **ingest crashed on any non-season file in data/raw/.** (2026-10-13)
  `build_matches` globbed `*.csv` and split the stem on `_` for league and
  season, so `fixtures.csv` -- which the fixtures feed writes into the same
  directory -- raised "not enough values to unpack" and killed the stage.
  Latent since the fixtures feed was added; it would have broken every future
  data refresh. Non-season files are now skipped.


- **How to read the oddschecker corner handicap ladder.** (2026-10-09)
  Established against the live West Ham v QPR page at a cost of ~8 page loads
  spread over an hour. Written down because every fact here was expensive and
  none of it is guessable.

  *The URL needs the league segment.* `/football/english/west-ham-v-qpr/winner`
  404s; the real path is
  `/football/english/championship/west-ham-v-qpr/winner`. `LEAGUE_PATHS` maps
  E1→championship, E2→league-1, E3→league-2.

  *The prices are not in the document.* The page ships a market **catalogue**
  (`"ocMarketId":…,"marketTypeName":"Corner Handicap"` → id 3587562170 for
  this fixture) but the market's odds container arrives **empty**
  (`"3587562170":{}`), and `#market_header_<id>` is not in the DOM at all on
  the default view. `market_ids()` parses the catalogue, which is the reliable
  way to find the id — matching on visible text is not.

  *Three interactions are required, in order.* (1) Select the **"Handicap
  Betting"** filter tab — Corner Handicap is grouped under it and its header
  does not exist until the tab is chosen. (2) Click
  `#market_header_<id>`. (3) Exhaust **"Show More"**: the market opens showing
  only the five shortest prices per column, which are all *positive*
  handicaps — every negative line, i.e. everything worth backing a favourite
  at, is hidden behind it.

  *Clicks need a DOM-event fallback.* The filter tabs are duplicated ten times
  across responsive toolbars, all `tabindex="-1"`, so Playwright's `.first`
  resolves to a hidden copy and refuses to click. `_click_first_visible`
  iterates to the visible one, then falls back to `dispatch_event("click")` —
  needed in practice for the market header, which exists but fails the
  visibility/stability check just after the tab switch.

  *The grid is best price, not one bookmaker's.* The wrapper class is
  `ExpanderBestOddsColumn` / `ExpanderBestOddsWrapper`. This answers the
  question the plan left open, and it is the good outcome: one page load per
  fixture yields the best price for the whole ladder. The **bookmaker name is
  not in this view** — it needs the per-selection panel, a click per line,
  which is not worth the footprint. So `bookmaker` comes back empty while the
  price is still the best available. The manual paste fallback does capture
  the bookmaker, since a human can see it.

  *Structure, for the parser.* Column headers are
  `ExpanderBestOddsColumnHeader` in order, then one
  `ExpanderBestOddsColumn_*` per team, each holding
  `MarketExpanderBetWrapper` rows of
  `<p class=MarketExpanderBetName>+5</p><button>1/33</button>`. Sides are
  assigned **from the header text**, never from column position, so a page
  rendering away-first cannot silently invert every selection. All class
  suffixes are build hashes (`ExpanderBestOddsColumn_etjj2kj`), so every
  selector matches the prefix via `[class*=...]`. Parsed with regex rather
  than adding an HTML library outside the stack in claude.md.

  *Compliance.* No robots-disallowed path is used: the expansion's data comes
  from `api.oddschecker.com`, a different host from the `www` one robots.txt
  governs, and `/ajax-page/`, `*/view-all-markets/*` and `/search*` are
  refused outright by `assert_robots_allowed` on every navigation.

  *Cloudflare.* Plain `requests` gets 403. A headed persistent-profile browser
  works. The managed challenge appears mid-navigation and clears itself in a
  few seconds, so checking for the interstitial at `domcontentloaded`
  misreports a working page as blocked — `_settle_challenge` waits up to 25s
  for the one navigation in flight, which is not a retry.

- **What actually causes the ≥+5 underestimate: COVID seasons in the
  training set.** (2026-10-09) Four diagnostics, three of which were negative
  results that ruled the copula out. Recorded in full because the negative
  results are what make the positive one credible.

  *1. rho is exonerated* (`src/tail_diagnostics.py`, `python -m src tail`).
  Re-estimated alpha and rho inside quintile bins of predicted total rate
  (`mu_h+mu_a`) and predicted gap (`mu_h−mu_a`), on TRAIN only. rho varies by
  9–19% of its mean, non-monotonically, |corr| ≤ 0.42. Holding it global is
  defensible — the original suspicion in the plan does not survive the data.

  *2. alpha is not one parameter, but splitting it changes nothing*
  (`src/tail_fix.py`, `python -m src tailfix`). `alpha_a` rises monotonically
  with the gap (0.0675 → 0.1083, **corr +0.954**) while `alpha_h` falls with
  the total (corr −0.915) — they move in opposite directions, and `NegBinGLM`
  averages them for the copula despite estimating them separately and them
  differing 17.5% globally. Fixing that (`diff_dist_copula` and
  `..._batch` now take an optional `alpha_a`) moved the tail miss from
  −0.0267 to **−0.0268** — i.e. nothing. The 17.5% spread is too small a
  perturbation to matter. The acceptance gate refused to log it and
  `negbin_copula` was left untouched. The parameter was kept anyway: it stops
  the copula discarding something the model already knows, it is needed if
  alpha is ever made rate-dependent, and the default path is byte-identical
  to the old behaviour (asserted).

  *3. It is a shift, not skew, and widening is the wrong medicine*
  (`src/tail_sweep.py`, `python -m src tailsweep`). The miss is roughly
  uniform across gap bins (−1.3, −3.5, −4.6, −1.9, −2.0pp), not concentrated
  where the gap is large. Observed diff has **essentially zero skew** (+0.06
  train, −0.04 val), so the asymmetry between tails — P(≥+5)=0.219 vs
  P(≤−5)=0.104 — is the distribution being *shifted right*, not skewed. A
  20-point sweep over alpha × rho shows the tail *can* be closed with
  rho=−0.60, but that inflates variance to paper over a shifted mean: it
  would widen both tails and overstate uncertainty on every line. Rejected as
  a fudge.

  *4. The real cause.* The model is unbiased on TRAIN by construction (gap
  bias +0.0000) and biased on VAL: predicted gap **0.8655 vs actual 1.0992**,
  a −0.2337 corner shift. Home corner dominance per season:

  | 1718 | 1819 | 1920 | **2021** | **2122** | 2223 | 2324 *(val)* | 2425 | 2526 |
  |---|---|---|---|---|---|---|---|---|
  | 0.978 | 1.001 | 0.896 | **0.459** | **0.781** | 0.966 | 1.099 | 0.959 | 1.041 |

  2020-21 was played behind closed doors and 2021-22 with partial crowds;
  empty stadiums removed most of the home advantage. Both sit inside
  `TRAIN_SEASONS` (1718–2223) and are a third of the training data, pulling
  the fitted home effect down by about the observed bias. P(diff≥5) tracks
  the gap across seasons almost exactly (0.159 in 2020-21, 0.219 in 2023-24),
  which is why the tail is the bucket where the damage shows.

  `src/train_window.py` (`python -m src trainwin`) refits on restricted
  windows, all scored on the same validation season:

  | train window | n | pred gap | gap bias | tail miss | mean RPS |
  |---|---|---|---|---|---|
  | all (current) | 19,254 | 0.8655 | −0.2337 | −0.0268 | 0.078770 |
  | drop 2021 | 15,850 | 0.9188 | −0.1804 | −0.0232 | 0.078711 |
  | **drop 2021+2122** | 12,435 | 0.9546 | −0.1445 | −0.0214 | **0.078661** |
  | 2223 only | 3,422 | 1.0180 | −0.0812 | −0.0150 | 0.079012 |

  Every COVID season removed improves gap bias, tail miss *and* RPS
  simultaneously, while discarding up to 35% of the training rows. Only the
  single-season window degrades RPS, from insufficient data. Excluding a
  season from the fit raises no leakage or ordering question — every window
  stays strictly earlier than validation — but it does change a split written
  into `claude.md`, so it is **not applied**; see the open item.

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
