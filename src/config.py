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

LEAGUES: list[str] = ["E0", "E1", "E2", "D1", "SP1", "I1", "F1"]

SEASONS: list[str] = [
    "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526",
]

# ── Key columns ──────────────────────────────────────────────────────────
KEY_COLS: list[str] = [
    "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG",          # full-time goals
    "HC", "AC",              # corners (targets)
    "HS", "AS",              # shots
    "HST", "AST",            # shots on target
]

# ── Train / val / test season boundaries ─────────────────────────────────
# Seasons are labelled by their start-end shorthand, e.g. "2223" = 2022-23.
# Train: everything up to and including 2022-23
# Val:   2023-24
# Test:  2024-25 (do not touch until explicitly instructed)
TRAIN_SEASONS: list[str] = ["1718", "1819", "1920", "2021", "2122", "2223"]
VAL_SEASONS: list[str] = ["2324"]
TEST_SEASONS: list[str] = ["2425"]
