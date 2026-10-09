"""Stage 1 — Download raw CSVs and build matches.parquet."""

import logging
from urllib.request import urlopen
from urllib.error import HTTPError

import pandas as pd

from src.config import (
    BASE_URL, LEAGUES, SEASONS, KEY_COLS,
    RAW_DIR, PROCESSED_DIR, MATCHES_PARQUET,
)

log = logging.getLogger(__name__)


def download_csvs() -> None:
    """Download league/season CSVs to data/raw/. Skip files already present."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        for league in LEAGUES:
            dest = RAW_DIR / f"{league}_{season}.csv"
            if dest.exists():
                log.debug("already on disk: %s", dest.name)
                continue
            url = BASE_URL.format(season=season, league=league)
            log.info("downloading %s", url)
            try:
                with urlopen(url) as resp:
                    dest.write_bytes(resp.read())
            except HTTPError as exc:
                log.warning("HTTP %s for %s — skipping", exc.code, url)


def _read_one(path: str) -> pd.DataFrame:
    """Read a single raw CSV, keeping only columns that exist."""
    df = pd.read_csv(path, encoding="latin-1")
    present = [c for c in KEY_COLS if c in df.columns]
    missing = set(KEY_COLS) - set(present)
    if missing:
        log.warning("missing columns in %s: %s — will produce NaNs after concat", path, missing)
    return df[present]


def build_matches() -> tuple[pd.DataFrame, int]:
    """Concatenate raw CSVs, parse dates, drop null corners → (DataFrame, null_count)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []

    for path in sorted(RAW_DIR.glob("*.csv")):
        stem = path.stem
        league, season = stem.split("_", 1)
        df = _read_one(str(path))
        df["league"] = league
        df["season"] = season
        frames.append(df)

    if not frames:
        raise RuntimeError("No CSV files found in data/raw/ — run download first")

    combined = pd.concat(frames, ignore_index=True)
    log.info("rows after concat: %d", len(combined))

    # Parse dates
    combined["Date"] = pd.to_datetime(
        combined["Date"], dayfirst=True, infer_datetime_format=True
    )

    # Track rows dropped for null corners
    mask_null_corners = combined["HC"].isna() | combined["AC"].isna()
    null_corner_count = int(mask_null_corners.sum())
    combined = combined[~mask_null_corners].copy()
    log.info("dropped %d rows with null HC/AC", null_corner_count)

    # Also drop rows where Date couldn't parse
    date_nulls = int(combined["Date"].isna().sum())
    if date_nulls:
        combined = combined.dropna(subset=["Date"])
        log.info("dropped %d rows with unparseable dates", date_nulls)

    combined = combined.sort_values("Date").reset_index(drop=True)
    log.info("final row count: %d", len(combined))
    log.info(
        "date range: %s to %s",
        combined["Date"].min().date(),
        combined["Date"].max().date(),
    )

    return combined, null_corner_count


def run() -> None:
    """Full Stage 1 pipeline."""
    download_csvs()
    df, null_corner_count = build_matches()
    df.to_parquet(MATCHES_PARQUET, index=False)
    log.info("wrote %s (%d rows)", MATCHES_PARQUET, len(df))

    # ── Summary report ───────────────────────────────────────────────
    log.info("=" * 60)
    log.info("INGEST SUMMARY")
    log.info("=" * 60)
    log.info("total rows: %d", len(df))
    log.info("rows dropped (null HC/AC): %d", null_corner_count)
    log.info(
        "date range: %s → %s",
        df["Date"].min().date(),
        df["Date"].max().date(),
    )
    log.info("-" * 40)
    log.info("rows per league:")
    for league, count in df["league"].value_counts().sort_index().items():
        log.info("  %s: %d", league, count)
    log.info("=" * 60)
