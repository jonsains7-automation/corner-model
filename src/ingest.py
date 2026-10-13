"""Stage 1 — Download raw CSVs and build matches.parquet."""

import logging
from urllib.request import urlopen
from urllib.error import HTTPError

import pandas as pd

from src.config import (
    BASE_URL, LEAGUES, SEASONS, LIVE_SEASONS, KEY_COLS,
    RAW_DIR, PROCESSED_DIR, MATCHES_PARQUET,
)

log = logging.getLogger(__name__)


def download_csvs(force_live: bool = True) -> None:
    """Download league/season CSVs to data/raw/.

    Finished seasons are skipped once on disk — they never change, and
    re-fetching ~70 static files every run is pointless.

    Seasons in LIVE_SEASONS are ALWAYS re-fetched (unless force_live=False).
    Their CSVs grow as matches are played, so the skip-if-exists rule that is
    right for history is wrong for them: it would freeze current form at
    whenever the file first landed, and current form is precisely what the
    fixture predictions are built from.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        is_live = season in LIVE_SEASONS
        for league in LEAGUES:
            dest = RAW_DIR / f"{league}_{season}.csv"
            if dest.exists() and not (is_live and force_live):
                log.debug("already on disk: %s", dest.name)
                continue
            url = BASE_URL.format(season=season, league=league)
            log.info("downloading %s%s", url, "  (live season)" if is_live else "")
            try:
                with urlopen(url) as resp:
                    body = resp.read()
            except HTTPError as exc:
                log.warning("HTTP %s for %s — skipping", exc.code, url)
                continue
            # Only overwrite once the fetch succeeded, so a bad response can't
            # truncate a good file we already hold.
            dest.write_bytes(body)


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
        # Season files are named "<league>_<season>.csv". Anything else in
        # data/raw/ is not match history -- fixtures.csv lives here too -- and
        # must be skipped rather than split, which previously raised
        # "not enough values to unpack" and killed the whole stage.
        if "_" not in stem:
            log.debug("skipping non-season file %s", path.name)
            continue
        league, season = stem.split("_", 1)
        df = _read_one(str(path))
        df["league"] = league
        df["season"] = season
        frames.append(df)

    if not frames:
        raise RuntimeError("No CSV files found in data/raw/ — run download first")

    combined = pd.concat(frames, ignore_index=True)
    log.info("rows after concat: %d", len(combined))

    # Parse dates. dayfirst=True is required: the source writes d/m/Y, and
    # some seasons use 2-digit years while others use 4, so no single explicit
    # format covers the set -- pandas falls back to per-element parsing, which
    # is slow but correct here. (`infer_datetime_format` was dropped: pandas
    # deprecated it, its strict behaviour is now the default.)
    combined["Date"] = pd.to_datetime(combined["Date"], dayfirst=True)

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
