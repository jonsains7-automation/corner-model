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

# Handicap lines to price, in corners. Whole lines PUSH (a tie returns the
# stake, per Jon), half lines cannot push. Kept to +/-3: beyond that the
# bucket probabilities get thin and the >=+5 calibration miss recorded in
# NOTES.md bites directly.
HANDICAP_LINES: list[float] = [
    -3.0, -2.5, -2.0, -1.5, -1.0, -0.5,
     0.0,
     0.5,  1.0,  1.5,  2.0,  2.5,  3.0,
]

# ── Train / val / test season boundaries ─────────────────────────────────
# Seasons are labelled by their start-end shorthand, e.g. "2223" = 2022-23.
# Train: everything up to and including 2022-23
# Val:   2023-24
# Test:  2024-25 (do not touch until explicitly instructed)
TRAIN_SEASONS: list[str] = ["1718", "1819", "1920", "2021", "2122", "2223"]
VAL_SEASONS: list[str] = ["2324"]
TEST_SEASONS: list[str] = ["2425"]
