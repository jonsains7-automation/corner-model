"""Matchday interface: fixtures, best available prices, model fair odds, value.

Renders a self-contained HTML file to `output/` plus a terminal summary. Self
contained on purpose -- no server, no CDN, opens straight from disk and works
offline, which is what you want from something consulted ten minutes before
kick-off.

A selection is flagged when the **best available price is longer than the
model's fair odds**. That is where edge lives. Flagging the reverse would
systematically surface losing bets, so the direction is asserted in the tests
rather than left to a comment.

The book percentage is shown beside the flags. Against a single bookmaker the
margin on this market is around 12.5%; across best prices from different books
it collapses and can fall below 100%, which is an arbitrage. A flag that
ignores the vig fires constantly and means nothing, so the overround is always
on screen next to it.

Model-only mode (no odds at all) is supported and useful: it shows what the
model thinks before any prices are pulled, at zero scraping cost.
"""

from __future__ import annotations

import html as html_lib
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from src.betting import book_percentage, price_ladder, suspect_lines
from src.config import (
    BETTING_LEAGUES, HANDICAP_LINES, OUTPUT_DIR, PASTED_ODDS_FILE,
)
from src.fixtures import load_fixtures
from src.odds import parse_paste_file
from src.predict import predict_match

log = logging.getLogger(__name__)

OUTPUT_HTML = OUTPUT_DIR / "matchday.html"


def build_rows(
    fixtures: pd.DataFrame,
    odds: dict[tuple[str, str], list[dict]] | None = None,
    lines: list[float] | None = None,
) -> pd.DataFrame:
    """Price every line of every priceable fixture.

    Args:
        fixtures: output of `load_fixtures`.
        odds: {(home, away): [ {side, line, best_decimal, bookmaker}, ... ]}
        lines: handicaps to price; defaults to HANDICAP_LINES.
    """
    lines = lines if lines is not None else HANDICAP_LINES
    odds = odds or {}
    frames = []

    for _, fx in fixtures.iterrows():
        if not fx["priceable"]:
            log.warning("skipping %s v %s: %s", fx["HomeTeam"], fx["AwayTeam"],
                        fx["unpriceable_reason"])
            continue

        home, away = fx["HomeTeam"], fx["AwayTeam"]
        try:
            table = predict_match(home, away,
                                  fx["kickoff"].strftime("%Y-%m-%d"),
                                  plot=False)
        except ValueError as exc:
            log.warning("predict_match failed for %s v %s: %s", home, away, exc)
            continue

        entries = odds.get((home, away), [])
        # A ladder whose prices are not monotonic in the handicap is
        # internally inconsistent, and the usual cause is a line paired with
        # the wrong price. Such a pair generates a large fictional edge, so
        # neither member is allowed to flag value.
        suspect = suspect_lines(entries)
        if suspect:
            log.warning(
                "%s v %s: %d selection(s) have non-monotonic prices and will "
                "NOT be flagged as value: %s",
                home, away, len(suspect),
                ", ".join(f"{s} {l:+g}" for s, l in sorted(suspect)),
            )

        priced = {}
        for entry in entries:
            priced[(entry["side"], float(entry["line"]))] = (
                float(entry["best_decimal"]), entry.get("bookmaker", ""))

        ladder = price_ladder(table, lines, prices=priced or None)
        if suspect and "value" in ladder.columns:
            mask = ladder.apply(
                lambda r: (r["side"], float(r["line"])) in suspect, axis=1)
            ladder.loc[mask, "value"] = False
            ladder["suspect"] = mask
        elif "value" in ladder.columns:
            ladder["suspect"] = False
        ladder.insert(0, "div", fx["Div"])
        ladder.insert(1, "kickoff", fx["kickoff"])
        ladder.insert(2, "home", home)
        ladder.insert(3, "away", away)
        ladder["mu_h"] = table.attrs.get("mu_h")
        ladder["mu_a"] = table.attrs.get("mu_a")
        frames.append(ladder)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _fixture_book_pct(group: pd.DataFrame) -> float | None:
    """Overround across the two sides of each whole/half line, averaged.

    Computed per line (home vs away are the two selections of one 2-way
    market), not across the whole ladder -- summing implied probabilities over
    every line would be meaningless.
    """
    pcts = []
    for line, pair in group.groupby("line"):
        prices = pair["best_decimal"].dropna()
        if len(prices) == 2:
            pcts.append(book_percentage(list(prices)))
    return float(np.mean(pcts)) if pcts else None


def render_html(rows: pd.DataFrame, generated: datetime) -> str:
    has_odds = "best_decimal" in rows.columns and rows["best_decimal"].notna().any()
    flagged = rows[rows.get("value", False) == True] if has_odds else rows.iloc[0:0]  # noqa: E712

    def esc(v) -> str:
        return html_lib.escape(str(v))

    parts: list[str] = []
    parts.append(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Corner Handicap Matchday</title>
<style>
  :root {{
    --bg: #ffffff; --fg: #15171a; --muted: #5e636b; --line: #e3e6ea;
    --card: #f7f8fa; --value: #0a7d33; --value-bg: #e6f6ea;
    --neg: #a3341f; --accent: #1b4ed8;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --bg: #0f1115; --fg: #e8eaed; --muted: #9aa0a8; --line: #272b31;
      --card: #171a1f; --value: #4ade80; --value-bg: #11291a;
      --neg: #f4845f; --accent: #7aa2ff;
    }}
  }}
  :root[data-theme="dark"] {{
    --bg: #0f1115; --fg: #e8eaed; --muted: #9aa0a8; --line: #272b31;
    --card: #171a1f; --value: #4ade80; --value-bg: #11291a;
    --neg: #f4845f; --accent: #7aa2ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--fg);
    font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 24px 16px 64px; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 4px; letter-spacing: -0.01em; }}
  .sub {{ color: var(--muted); font-size: 0.875rem; margin-bottom: 24px; }}
  .banner {{ background: var(--card); border: 1px solid var(--line);
    border-radius: 10px; padding: 14px 16px; margin-bottom: 24px;
    font-size: 0.875rem; color: var(--muted); }}
  .banner strong {{ color: var(--fg); }}
  details {{ border: 1px solid var(--line); border-radius: 10px;
    margin-bottom: 12px; background: var(--card); overflow: hidden; }}
  summary {{ padding: 12px 16px; cursor: pointer; font-weight: 600;
    display: flex; flex-wrap: wrap; gap: 10px; align-items: baseline; }}
  summary::-webkit-details-marker {{ display: none; }}
  .div {{ font-size: 0.7rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--accent); }}
  .ko {{ color: var(--muted); font-weight: 400; font-size: 0.8rem; }}
  .mu {{ color: var(--muted); font-weight: 400; font-size: 0.8rem;
    margin-left: auto; font-variant-numeric: tabular-nums; }}
  .pill {{ font-size: 0.72rem; padding: 2px 8px; border-radius: 99px;
    background: var(--value-bg); color: var(--value); font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ padding: 7px 10px; text-align: right; white-space: nowrap;
    border-top: 1px solid var(--line); font-variant-numeric: tabular-nums; }}
  th {{ color: var(--muted); font-weight: 600; text-align: right;
    font-size: 0.72rem; letter-spacing: 0.04em; text-transform: uppercase; }}
  td.l, th.l {{ text-align: left; }}
  tr.value td {{ background: var(--value-bg); }}
  tr.value td.edge {{ color: var(--value); font-weight: 700; }}
  td.push {{ color: var(--muted); }}
  .tablewrap {{ overflow-x: auto; }}
  .neg {{ color: var(--neg); }}
  .empty {{ color: var(--muted); padding: 16px; font-size: 0.875rem; }}
  footer {{ margin-top: 32px; color: var(--muted); font-size: 0.78rem;
    border-top: 1px solid var(--line); padding-top: 16px; }}
</style></head><body><div class="wrap">
<h1>Corner Handicap Matchday</h1>
<div class="sub">Generated {esc(generated.strftime('%a %d %b %Y, %H:%M'))}
 &middot; {esc(', '.join(BETTING_LEAGUES))}
 &middot; model <code>negbin_copula</code></div>""")

    if has_odds:
        parts.append(f"""<div class="banner">
<strong>{len(flagged)} selection(s) flagged.</strong> A row is flagged when the
best available price is <strong>longer</strong> than the model's fair odds.
Fair odds on whole lines are computed with the push removed
(<code>(W+L)/W</code>), because a tie returns the stake &mdash; using
<code>1/W</code> would treat a push as a loss and hide real value.
Check the book&nbsp;% beside each fixture: a flag that ignores the overround
means little.</div>""")
    else:
        parts.append("""<div class="banner">
<strong>Model-only view &mdash; no prices loaded.</strong> These are the
model's fair odds for each line. Nothing is flagged because there is nothing
to compare against. Pull prices, or paste a ladder, to get value flags.</div>""")

    if rows.empty:
        parts.append('<div class="empty">No priceable fixtures.</div>')
    else:
        for (div, home, away, ko), g in rows.groupby(
                ["div", "home", "away", "kickoff"], sort=False):
            n_val = int(g.get("value", pd.Series(dtype=bool)).sum()) if has_odds else 0
            pct = _fixture_book_pct(g) if has_odds else None
            pill = f'<span class="pill">{n_val} value</span>' if n_val else ""
            bookpct = (f'<span class="ko">book {pct * 100:.1f}%</span>'
                       if pct is not None else "")
            mu_h = g["mu_h"].iloc[0]
            mu_a = g["mu_a"].iloc[0]
            parts.append(f"""<details{' open' if n_val else ''}>
<summary><span class="div">{esc(div)}</span>
{esc(home)} v {esc(away)} {pill} {bookpct}
<span class="ko">{esc(ko.strftime('%a %d %b %H:%M'))}</span>
<span class="mu">&mu;<sub>h</sub> {mu_h:.2f} &nbsp; &mu;<sub>a</sub> {mu_a:.2f}</span>
</summary><div class="tablewrap"><table>
<thead><tr>
<th class="l">side</th><th class="l">line</th>
<th>win</th><th>push</th><th>lose</th>
<th>fair</th><th>best</th><th class="l">book</th><th>edge</th>
</tr></thead><tbody>""")
            for _, r in g.iterrows():
                is_val = bool(r.get("value", False))
                best = r.get("best_decimal")
                has_price = best is not None and not pd.isna(best)
                edge = r.get("edge_pct")
                has_edge = has_price and edge is not None and not pd.isna(edge)

                best_cell = f"{best:.2f}" if has_price else "&mdash;"
                edge_cell = f"{edge:+.1f}%" if has_edge else "&mdash;"
                edge_cls = "edge neg" if (has_edge and edge < 0 and not is_val) else "edge"
                # Grey a push column that can never fire, so whole vs half
                # lines are distinguishable at a glance.
                push_cls = "push" if r["p_push"] == 0 else ""

                parts.append(
                    f'<tr class="{"value" if is_val else ""}">'
                    f'<td class="l">{esc(r["side"])}</td>'
                    f'<td class="l">{r["line"]:+g}</td>'
                    f'<td>{r["p_win"]:.3f}</td>'
                    f'<td class="{push_cls}">{r["p_push"]:.3f}</td>'
                    f'<td>{r["p_lose"]:.3f}</td>'
                    f'<td>{r["fair_decimal"]:.2f}</td>'
                    f'<td>{best_cell}</td>'
                    f'<td class="l">{esc(r.get("bookmaker", "") or "")}</td>'
                    f'<td class="{edge_cls}">{edge_cell}</td></tr>'
                )
            parts.append("</tbody></table></div></details>")

    parts.append("""<footer>
Difference convention is home&nbsp;&minus;&nbsp;away corners. Whole lines push
on an exact tie and the stake is returned; half lines cannot push. Prices are
the best found across bookmakers at generation time and move &mdash; a stale
price against a fresh model number is a false flag. The model
under-predicts large home-corner wins by about 2pp on validation, so it is
conservative on the longest home lines.
</footer></div></body></html>""")
    return "".join(parts)


def load_pasted_odds(fixtures: pd.DataFrame) -> dict:
    """Read `data/pasted_odds.txt` if present.

    Silently absent is fine -- the interface works in model-only mode, so a
    missing paste file is a normal state rather than an error.
    """
    if not PASTED_ODDS_FILE.exists():
        log.info("no paste file at %s -- model-only mode", PASTED_ODDS_FILE)
        return {}

    text = PASTED_ODDS_FILE.read_text(encoding="utf-8")
    pairs = list(zip(fixtures["HomeTeam"], fixtures["AwayTeam"]))
    odds = parse_paste_file(text, pairs)
    n = sum(len(v) for v in odds.values())
    log.info("paste file: %d selection(s) across %d fixture(s)", n, len(odds))
    return odds


def run() -> None:
    fixtures = load_fixtures(force=False)
    if fixtures.empty:
        log.warning("no fixtures in scope")
        return

    odds = load_pasted_odds(fixtures)
    rows = build_rows(fixtures, odds=odds)
    if rows.empty:
        log.warning("nothing priceable")
        return

    generated = datetime.now()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(render_html(rows, generated), encoding="utf-8")

    has_odds = "best_decimal" in rows.columns and rows["best_decimal"].notna().any()

    if has_odds:
        priced = rows[rows["best_decimal"].notna()]
        flagged = priced[priced["value"] == True].copy()  # noqa: E712
        flagged = flagged.sort_values("edge_pct", ascending=False)

        log.info("")
        log.info("=" * 92)
        log.info("VALUE  —  best price LONGER than model fair odds  (%d of %d priced)",
                 len(flagged), len(priced))
        log.info("=" * 92)
        if flagged.empty:
            log.info("  none. No priced selection is longer than the model's fair odds.")
        else:
            log.info("  %-4s %-30s %-5s %-6s %7s %7s %7s  %s", "div", "fixture",
                     "side", "line", "fair", "best", "edge", "book")
            for _, r in flagged.iterrows():
                log.info("  %-4s %-30s %-5s %+6g %7.2f %7.2f %+6.1f%%  %s",
                         r["div"], f'{r["home"]} v {r["away"]}'[:30],
                         r["side"], r["line"], r["fair_decimal"],
                         r["best_decimal"], r["edge_pct"],
                         r.get("bookmaker", "") or "-")
        log.info("=" * 92)
        log.info("Edge is net of nothing — check the book %% on each fixture in the")
        log.info("page before acting; a flag that ignores the overround means little.")
    else:
        log.info("")
        log.info("=" * 78)
        log.info("MODEL FAIR ODDS  (no prices loaded — model-only mode)")
        log.info("=" * 78)
        log.info("%-4s %-34s %7s %7s %7s", "div", "fixture", "line",
                 "fair_h", "fair_a")
        for (div, home, away, _), g in rows.groupby(
                ["div", "home", "away", "kickoff"], sort=False):
            name = f"{home} v {away}"
            for line in (-2.0, -1.0, 0.0, 1.0, 2.0):
                h = g[(g["side"] == "home") & (g["line"] == line)]
                a = g[(g["side"] == "away") & (g["line"] == line)]
                if h.empty or a.empty:
                    continue
                log.info("%-4s %-34s %+7g %7.2f %7.2f", div, name[:34], line,
                         h["fair_decimal"].iloc[0], a["fair_decimal"].iloc[0])
                name = ""
        log.info("=" * 78)
        log.info("Paste prices into %s and re-run to get value flags.",
                 PASTED_ODDS_FILE)

    log.info("wrote %s (%d rows across %d fixtures)", OUTPUT_HTML,
             len(rows), rows.groupby(["home", "away"]).ngroups)
