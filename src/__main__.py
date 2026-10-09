"""CLI entry point: python -m src [stage]

Usage:
    python -m src ingest     # Stage 1 — download & build matches.parquet
    python -m src reshape    # Stage 2 — build team_matches.parquet
    python -m src features   # Stage 3 — build features.parquet
    python -m src check      # Leakage check on features.parquet
    python -m src explore    # Exploratory analysis
    python -m src fixtures   # Upcoming fixtures in the betting scope
    python -m src tail       # Diagnose the >=+5 tail miscalibration
    python -m src tailfix    # A/B the tail fix (shared vs split alpha)
    python -m src template   # Blank odds sheet for this matchday
    python -m src interface  # Matchday table -> output/matchday.html
"""
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

STAGES = {
    "ingest":   "src.ingest",
    "reshape":  "src.reshape",
    "features": "src.features",
    "check":    "src.checks",
    "explore":  "src.explore",
    "baseline": "src.baseline",
    "poisson":  "src.models",
    "negbin":   "src.models",
    "lgbm":     "src.models",
    "fixtures": "src.fixtures",
    "tail":     "src.tail_diagnostics",
    "tailfix":  "src.tail_fix",
    "tailsweep":"src.tail_sweep",
    "trainwin": "src.train_window",
    "interface":"src.interface",
    "template": "src.paste_template",
}


def main() -> None:
    if len(sys.argv) < 2:
        log.error("Usage: python -m src <stage>")
        log.error("Available stages: %s", ", ".join(STAGES))
        sys.exit(1)

    stage = sys.argv[1]
    if stage not in STAGES:
        log.error("Unknown stage: %r. Available: %s", stage, ", ".join(STAGES))
        sys.exit(1)

    if stage == "ingest":
        from src.ingest import run
    elif stage == "reshape":
        from src.reshape import run
    elif stage == "features":
        from src.features import run
    elif stage == "check":
        from src.checks import run
    elif stage == "explore":
        from src.explore import run
    elif stage == "baseline":
        from src.baseline import run
    elif stage in ("poisson", "negbin"):
        from src.models import run
    elif stage == "fixtures":
        from src.fixtures import run
    elif stage == "tail":
        from src.tail_diagnostics import run
    elif stage == "tailfix":
        from src.tail_fix import run
    elif stage == "tailsweep":
        from src.tail_sweep import run
    elif stage == "trainwin":
        from src.train_window import run
    elif stage == "interface":
        from src.interface import run
    elif stage == "template":
        from src.paste_template import run
    elif stage == "lgbm":
        from src.models import run_lgbm as run

    run()


main()
