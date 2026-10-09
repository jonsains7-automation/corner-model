"""Generate a ready-to-fill paste file for the upcoming fixtures.

`python -m src template` writes `data/pasted_odds.txt` with every fixture in
scope laid out with both teams and every handicap line, so filling it in is
typing a price after a number that is already there -- no formatting to
remember and no team names to spell.

Unfilled rows are skipped silently by the parser, so the whole ladder can be
left in place and only the lines a bookmaker actually offers need a price.

Regenerate it each matchday: the fixtures feed rolls on a ~4-day horizon, so
last week's file names fixtures that have already been played.
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from src.config import BETTING_LEAGUES, HANDICAP_LINES, PASTED_ODDS_FILE
from src.fixtures import load_fixtures

log = logging.getLogger(__name__)

DIV_NAMES = {"E1": "Championship", "E2": "League 1", "E3": "League 2"}

HEADER = """\
# ═════════════════════════════════════════════════════════════════════════
# CORNER HANDICAP PRICES — {generated}
# {n_fixtures} fixtures ({leagues})
#
# Fill in prices, then run:
#     & "C:\\Users\\jonsa\\Miniconda3\\envs\\corner-model\\python.exe" -m src interface
#
# Regenerate this file for a new matchday with:
#     & "C:\\Users\\jonsa\\Miniconda3\\envs\\corner-model\\python.exe" -m src template
# ═════════════════════════════════════════════════════════════════════════
#
# HOW TO FILL IT IN
#
# Every fixture and every line from {lo:+g} to {hi:+g} is already laid out. Just type
# the price after the number:
#
#     -2            <- leave it, this line gets ignored
#     -2    11/10   <- priced, this one counts
#
# You do NOT need to fill in every line. Leave the ones the bookmaker
# doesn't offer exactly as they are — blank rows are skipped silently.
#
# ADD THE BOOKMAKER after the price and it shows in the table, so you know
# where to place the bet:
#
#     -2    11/10  BoyleSports
#
# SEVERAL PRICES ON ONE LINE: paste a whole row of bookmakers and the BEST
# is taken automatically, not the first:
#
#     -2    10/11 bet365  11/10 BoyleSports  1/1 Coral
#
# Fractional (11/10, 2/5, evs) or decimal (2.10) both work.
#
# SIGN CONVENTION: the handicap is from that team's point of view, exactly as
# oddschecker shows it. "West Ham -2" needs West Ham to win the corner count
# by 3 or more. Whole lines (-2, -1, 0) PUSH on an exact tie and the stake
# comes back; half lines (-2.5) cannot push.
#
# Delete whole fixture blocks you don't care about — it makes the file much
# easier to work through.
# ═════════════════════════════════════════════════════════════════════════
"""


def build_template(fixtures: pd.DataFrame,
                   lines: list[float] | None = None) -> str:
    lines = lines if lines is not None else HANDICAP_LINES
    lo, hi = min(lines), max(lines)

    out: list[str] = [HEADER.format(
        generated=datetime.now().strftime("%a %d %b %Y, %H:%M"),
        n_fixtures=len(fixtures),
        leagues=", ".join(f"{d} {DIV_NAMES.get(d, d)}" for d in BETTING_LEAGUES),
        lo=lo, hi=hi,
    )]

    for _, fx in fixtures.iterrows():
        home, away = fx["HomeTeam"], fx["AwayTeam"]
        div = fx["Div"]
        ko = fx["kickoff"].strftime("%a %d %b %H:%M")
        note = "" if fx["priceable"] else "   [MODEL CANNOT PRICE THIS ONE]"

        out.append("")
        out.append(f"# ── {div} {DIV_NAMES.get(div, div):12} {ko}{note}")
        out.append(f"{home} v {away}")
        for team in (home, away):
            out.append(team)
            for line in lines:
                out.append(f"{line:+g}")
    out.append("")
    return "\n".join(out)


def run() -> None:
    fixtures = load_fixtures(force=True)
    if fixtures.empty:
        log.warning("no fixtures in scope — nothing to write")
        return

    text = build_template(fixtures)

    # Never silently discard prices already typed in. The old file is kept
    # alongside so anything entered can be copied back.
    if PASTED_ODDS_FILE.exists():
        backup = PASTED_ODDS_FILE.with_suffix(".txt.bak")
        backup.write_text(
            PASTED_ODDS_FILE.read_text(encoding="utf-8"), encoding="utf-8")
        log.info("previous file backed up to %s", backup.name)

    PASTED_ODDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PASTED_ODDS_FILE.write_text(text, encoding="utf-8")

    n_lines = len(HANDICAP_LINES) * 2 * len(fixtures)
    log.info("wrote %s", PASTED_ODDS_FILE)
    log.info("  %d fixtures, %d fillable rows (%d lines x 2 sides each)",
             len(fixtures), n_lines, len(HANDICAP_LINES))
    log.info("  unpriceable fixtures flagged inline: %d",
             int((~fixtures["priceable"]).sum()))
    log.info("")
    log.info("Fill in the prices you can see, leave the rest, then run:")
    log.info("  python -m src interface")
