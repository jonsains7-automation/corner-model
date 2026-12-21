from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "output"

MATCHES_PARQUET = PROCESSED_DIR / "matches.parquet"
TEAM_MATCHES_PARQUET = PROCESSED_DIR / "team_matches.parquet"
FEATURES_PARQUET = PROCESSED_DIR / "features.parquet"
METRICS_JSON = OUTPUT_DIR / "metrics.json"

# ── Data source ──────────────────────────────────────────────────────────
BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"

# E3 (League 2) added 2026-10-09: the betting layer covers E1/E2/E3, and the
# model had never seen League 2 at all. Every season 1718-2627 is available
# upstream.
LEAGUES: list[str] = ["E0", "E1", "E2", "E3", "D1", "SP1", "I1", "F1"]

SEASONS: list[str] = [
    "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526",
    "2627",
]

# Seasons still being played. Their CSVs grow week by week, so download_csvs()
# must re-fetch these every run instead of skipping files already on disk --
# otherwise current form silently freezes at whenever the file was first
# downloaded, which is exactly the data the predictions depend on.
LIVE_SEASONS: list[str] = ["2627"]

# ── Key columns ──────────────────────────────────────────────────────────
KEY_COLS: list[str] = [
    "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG",          # full-time goals
    "HC", "AC",              # corners (targets)
    "HS", "AS",              # shots
    "HST", "AST",            # shots on target
    "HF", "AF",              # fouls      \ game-state proxies, added 2026-10-09;
    "HY", "AY",              # yellows    / carried into the parquet, NOT yet
    "Referee",               # referee    \ used as features -- that needs
                             #            / measuring first (claude.md rule 1)
]

# ── Betting layer scope ──────────────────────────────────────────────────
# Deliberately narrow to start. Every fixture in scope costs one oddschecker
# page load, so widening this directly widens the scraping footprint -- the
# thing most likely to get the IP blocked. E1/E2/E3 is 36 fixtures on a
# typical matchday round.
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
FIXTURES_CSV = RAW_DIR / "fixtures.csv"

BETTING_LEAGUES: list[str] = ["E1", "E2", "E3"]

# Whole-line settlement: a tie RETURNS THE STAKE (Jon, confirmed twice).
# Worked through on his example -- backing QPR at +3 wins if QPR take 4 or
# more extra corners, the stake comes back on exactly 3, and it loses on 2 or
# fewer. So whole lines push and half lines cannot.
#
# Noted once and not acted on: the scraped oddschecker ladder does not price
# coherently under push semantics (QPR +4 at 1.533 against +3.5 at 1.455 --
# identical wins, some losses becoming pushes, yet longer). Either that grid
# labels its lines differently from this convention or its half-lines come
# from a neighbouring market. It affects how a SCRAPED price is interpreted,
# not the settlement maths here, and the paste path is unaffected because the
# line and price are read off the same row by eye.
CORNER_HANDICAP_PUSHES_ON_TIE: bool = True

# Handicap lines to price, as a line on the corner DIFFERENCE (home - away).
# A bet on line L wins when diff > L, so a more positive L demands more home
# corners and a negative L is a head start for the home side. One signed
# ladder covers both directions, which is why there is no separate away list:
# backing the away team is taking a negative line.
#
# Kept to +/-3: beyond that the bucket probabilities get thin and the >=+5
# calibration miss recorded in QUESTIONS.md bites directly.
HANDICAP_LINES: list[float] = [
    -3.0, -2.5, -2.0, -1.5, -1.0, -0.5,
     0.0,
     0.5,  1.0,  1.5,  2.0,  2.5,  3.0,
]

# ── Odds scraping (oddschecker) ──────────────────────────────────────────
# Every setting here exists to keep the footprint small and avoid an IP block.
# Plain `requests` gets a 403 + Cloudflare challenge; a real browser at human
# pace works, and probing several pages in quick succession tripped the
# challenge after the first. Design for that rather than against it.
ODDSCHECKER_BASE = "https://www.oddschecker.com"
ODDS_CACHE_DIR = ROOT / "data" / "odds_cache"

# Manually pasted prices. A first-class path, not a workaround: the scrape
# will be blocked on some matchdays, and a ladder pasted off the page keeps
# the interface working. It also captures the bookmaker name, which the
# best-odds grid does not show.
PASTED_ODDS_FILE = ROOT / "data" / "pasted_odds.txt"
BROWSER_PROFILE_DIR = ROOT / "data" / "browser_profile"

# robots.txt (checked 2026-10-09) allows match pages and disallows
# /ajax-page/, */view-all-markets/* and /search* -- i.e. exactly the cheap
# bulk shortcuts. The ordinary match page is both the compliant route and the
# one shown to work, so that is what gets loaded.
ODDS_ROBOTS_DISALLOWED = ("/ajax-page/", "/view-all-markets/", "/search")

ODDS_CACHE_TTL_MINUTES = 90      # corner prices move; older than this is stale
ODDS_MAX_REQUESTS = 40           # hard per-run cap; abort rather than exceed
ODDS_DELAY_RANGE = (10.0, 25.0)  # randomised, because a metronome is a
                                 # bot signature in itself
ODDS_HEADED = True               # headless Chrome is markedly easier to
                                 # fingerprint

# ── Train / val / test season boundaries ─────────────────────────────────
# Seasons are labelled by their start-end shorthand, e.g. "2223" = 2022-23.
# Train: up to and including 2022-23, EXCEPT the two COVID seasons
# Val:   2023-24
# Test:  2024-25 (do not touch until explicitly instructed)
#
# 2020-21 and 2021-22 are deliberately excluded (2026-10-09). 2020-21 was
# played behind closed doors and 2021-22 with partial crowds, and empty
# stadiums remove most of the home advantage: mean home-minus-away corners
# was 0.459 in 2020-21 and 0.781 in 2021-22, against ~0.98 in every normal
# season. Those two were a third of the training data and dragged the fitted
# home effect down by ~0.23 corners, which showed up as the >=+5 bucket
# underestimate logged in QUESTIONS.md -- P(diff>=5) tracks the seasonal gap
# almost exactly.
#
# Excluding them improves gap bias (-0.2337 -> -0.1445), tail miss
# (-0.0268 -> -0.0214) AND mean RPS (0.078770 -> 0.078661) at the same time,
# despite discarding 35% of the rows. See src/train_window.py, which measures
# the alternatives and can be re-run if the choice is revisited.
#
# Time ordering is unaffected: every training season remains strictly earlier
# than validation, so rule 2 holds.
TRAIN_SEASONS: list[str] = ["1718", "1819", "1920", "2223"]
COVID_SEASONS: list[str] = ["2021", "2122"]   # excluded from TRAIN_SEASONS
VAL_SEASONS: list[str] = ["2324"]
TEST_SEASONS: list[str] = ["2425"]
