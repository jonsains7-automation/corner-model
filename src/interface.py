"""Matchday interface: fixtures, model fair odds, best available prices, value.

Renders a self-contained HTML file to `output/` plus a terminal summary. Self
contained on purpose -- no server, no CDN, opens straight from disk and works
offline, which is what you want from something consulted ten minutes before
kick-off.

One row per handicap line, written from the home side's point of view: a
positive line demands that many more home corners, a negative one is a head
start for the home team. Both selections of a line sit on the same row, so
there is no side column to misread -- "away +L" is simply the other half of
row L.

A selection is flagged when the **best available price is longer than the
model's fair odds**. Fair odds remove the push from the book, (W+L)/W, because
a tie returns the stake; the naive 1/P treats that as a loss and would hide
real value.

Model-only mode (no prices at all) is supported and useful: it shows what the
model thinks before any prices are pulled, at zero scraping cost.
"""

from __future__ import annotations

import html as html_lib
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from src.betting import book_percentage, price_ladder
from src.config import (
    BETTING_LEAGUES, HANDICAP_LINES, OUTPUT_DIR, PASTED_ODDS_FILE,
)
from src.fixtures import load_fixtures
from src.odds import parse_paste_file
from src.predict import predict_match

log = logging.getLogger(__name__)

OUTPUT_HTML = OUTPUT_DIR / "matchday.html"

# Teams whose rolling form window spans more than one division carry a known
# bias: the features are league-blind, so a relegated or promoted side is
# described partly by matches against opposition it no longer faces. Flagged
# per fixture rather than silently priced.
MIXED_WINDOW_NOTE = (
    "form window spans more than one division, so the model understates or "
    "overstates this side's current level"
)


def _truthy(col: pd.Series) -> pd.Series:
    """Boolean mask from a column that may hold NaN for unpriced rows.

    `fillna(False)` on an object-dtype column is deprecated in pandas 2.x and
    noisy, and `== True` would silently treat a NaN as False without saying
    so. This is explicit about the intent: missing means not flagged.
    """
    return col.apply(lambda v: bool(v) if pd.notna(v) else False)


def load_pasted_odds(fixtures: pd.DataFrame) -> dict:
    """Read `data/pasted_odds.txt` if present.

    Absent is a normal state, not an error -- the interface works model-only.
    """
    if not PASTED_ODDS_FILE.exists():
        log.info("no paste file at %s -- model-only mode", PASTED_ODDS_FILE)
        return {}

    text = PASTED_ODDS_FILE.read_text(encoding="utf-8")
    pairs = list(zip(fixtures["HomeTeam"], fixtures["AwayTeam"]))
    odds = parse_paste_file(text, pairs)
    n = sum(len(v) for v in odds.values())
    log.info("paste file: %d price(s) across %d fixture(s)", n, len(odds))
    return odds


def mixed_league_teams(fixtures: pd.DataFrame, window: int = 20) -> set[str]:
    """Teams whose last `window` matches are not all in one division."""
    from src.config import TEAM_MATCHES_PARQUET

    tm = pd.read_parquet(TEAM_MATCHES_PARQUET, columns=["team", "date", "league"])
    out: set[str] = set()
    names = set(fixtures["HomeTeam"]) | set(fixtures["AwayTeam"])
    for team, grp in tm[tm["team"].isin(names)].groupby("team"):
        recent = grp.sort_values("date").tail(window)
        if recent["league"].nunique() > 1:
            out.add(str(team))
    return out


def build_rows(
    fixtures: pd.DataFrame,
    odds: dict | None = None,
    lines: list[float] | None = None,
) -> pd.DataFrame:
    """Price every line of every priceable fixture.

    Args:
        fixtures: output of `load_fixtures`.
        odds: {(home, away): {(side, line): (decimal_odds, bookmaker)}}
        lines: ladder rows to price; defaults to HANDICAP_LINES.
    """
    lines = lines if lines is not None else HANDICAP_LINES
    odds = odds or {}
    mixed = mixed_league_teams(fixtures)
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

        ladder = price_ladder(table, lines,
                              prices=odds.get((home, away)) or None)
        ladder.insert(0, "div", fx["Div"])
        ladder.insert(1, "kickoff", fx["kickoff"])
        ladder.insert(2, "home", home)
        ladder.insert(3, "away", away)
        ladder["mu_h"] = table.attrs.get("mu_h")
        ladder["mu_a"] = table.attrs.get("mu_a")
        caution = [t for t in (home, away) if t in mixed]
        ladder["caution"] = ", ".join(caution)
        frames.append(ladder)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _fixture_book_pct(group: pd.DataFrame) -> float | None:
    """Overround per line, averaged over the lines that have both sides.

    Computed per line, because home and away are the two selections of one
    market; summing implied probabilities across different lines would be
    meaningless.
    """
    if not {"best_home", "best_away"} <= set(group.columns):
        return None
    pcts = []
    for _, r in group.iterrows():
        h, a = r.get("best_home"), r.get("best_away")
        if pd.notna(h) and pd.notna(a):
            pcts.append(book_percentage([float(h), float(a)]))
    return float(np.mean(pcts)) if pcts else None


def _has_prices(rows: pd.DataFrame) -> bool:
    cols = [c for c in ("best_home", "best_away") if c in rows.columns]
    return bool(cols) and bool(rows[cols].notna().any().any())


def flagged_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Long-form table of the value selections, one per flagged side."""
    out = []
    for side in ("home", "away"):
        vcol, ecol, bcol, kcol = (f"value_{side}", f"edge_{side}",
                                  f"best_{side}", f"book_{side}")
        if vcol not in rows.columns:
            continue
        hit = rows[_truthy(rows[vcol])]
        for _, r in hit.iterrows():
            out.append({
                "div": r["div"], "kickoff": r["kickoff"],
                "fixture": f'{r["home"]} v {r["away"]}',
                "selection": (f'{r["home"]} {-r["line"]:+g}' if side == "home"
                              else f'{r["away"]} {r["line"]:+g}'),
                "fair": r[f"fair_{side}"], "best": r[bcol],
                "edge_pct": r[ecol], "bookmaker": r.get(kcol, "") or "",
                "caution": r.get("caution", ""),
            })
    df = pd.DataFrame(out)
    return df.sort_values("edge_pct", ascending=False) if not df.empty else df


def render_html(rows: pd.DataFrame, generated: datetime) -> str:
    has_odds = _has_prices(rows)
    flags = flagged_rows(rows) if has_odds else pd.DataFrame()

    def esc(v) -> str:
        return html_lib.escape(str(v))

    def num(v, fmt="{:.2f}") -> str:
        return fmt.format(float(v)) if pd.notna(v) else "&mdash;"

    parts: list[str] = [f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Corner Handicap Matchday</title>
<style>
  :root {{
    --bg:#fff; --fg:#15171a; --muted:#5e636b; --line:#e3e6ea; --card:#f7f8fa;
    --value:#0a7d33; --value-bg:#e6f6ea; --neg:#a3341f; --accent:#1b4ed8;
    --caution:#8a5a00; --caution-bg:#fdf4e3;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --bg:#0f1115; --fg:#e8eaed; --muted:#9aa0a8; --line:#272b31;
      --card:#171a1f; --value:#4ade80; --value-bg:#11291a; --neg:#f4845f;
      --accent:#7aa2ff; --caution:#e8b964; --caution-bg:#2a2112;
    }}
  }}
  :root[data-theme="dark"] {{
    --bg:#0f1115; --fg:#e8eaed; --muted:#9aa0a8; --line:#272b31;
    --card:#171a1f; --value:#4ade80; --value-bg:#11291a; --neg:#f4845f;
    --accent:#7aa2ff; --caution:#e8b964; --caution-bg:#2a2112;
  }}
  *{{box-sizing:border-box}}
  body{{margin:0;background:var(--bg);color:var(--fg);
    font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}}
  .wrap{{max-width:1180px;margin:0 auto;padding:24px 16px 64px}}
  h1{{font-size:1.5rem;margin:0 0 4px;letter-spacing:-.01em}}
  h2{{font-size:1rem;margin:28px 0 10px}}
  .sub{{color:var(--muted);font-size:.875rem;margin-bottom:20px}}
  .banner{{background:var(--card);border:1px solid var(--line);border-radius:10px;
    padding:14px 16px;margin-bottom:20px;font-size:.875rem;color:var(--muted)}}
  .banner strong{{color:var(--fg)}}
  details{{border:1px solid var(--line);border-radius:10px;margin-bottom:12px;
    background:var(--card);overflow:hidden}}
  summary{{padding:12px 16px;cursor:pointer;font-weight:600;display:flex;
    flex-wrap:wrap;gap:10px;align-items:baseline}}
  summary::-webkit-details-marker{{display:none}}
  .div{{font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;color:var(--accent)}}
  .ko{{color:var(--muted);font-weight:400;font-size:.8rem}}
  .mu{{color:var(--muted);font-weight:400;font-size:.8rem;margin-left:auto;
    font-variant-numeric:tabular-nums}}
  .pill{{font-size:.72rem;padding:2px 8px;border-radius:99px;
    background:var(--value-bg);color:var(--value);font-weight:700}}
  .pill.care{{background:var(--caution-bg);color:var(--caution)}}
  table{{width:100%;border-collapse:collapse;font-size:.85rem}}
  th,td{{padding:7px 10px;text-align:right;white-space:nowrap;
    border-top:1px solid var(--line);font-variant-numeric:tabular-nums}}
  th{{color:var(--muted);font-weight:600;font-size:.72rem;letter-spacing:.04em;
    text-transform:uppercase}}
  td.l,th.l{{text-align:left}}
  td.sep{{border-left:1px solid var(--line)}}
  th.sep{{border-left:1px solid var(--line)}}
  tr.v-home td.hgrp,tr.v-away td.agrp{{background:var(--value-bg)}}
  tr.v-home td.hedge,tr.v-away td.aedge{{color:var(--value);font-weight:700}}
  td.push{{color:var(--muted)}}
  .neg{{color:var(--neg)}}
  .tablewrap{{overflow-x:auto}}
  .empty{{color:var(--muted);padding:16px;font-size:.875rem}}
  .care{{color:var(--caution);font-size:.8rem;font-weight:400}}
  footer{{margin-top:32px;color:var(--muted);font-size:.78rem;
    border-top:1px solid var(--line);padding-top:16px}}
</style></head><body><div class="wrap">
<h1>Corner Handicap Matchday</h1>
<div class="sub">Generated {esc(generated.strftime('%a %d %b %Y, %H:%M'))}
 &middot; {esc(', '.join(BETTING_LEAGUES))} &middot; model <code>negbin_copula</code></div>"""]

    if has_odds:
        parts.append(f"""<div class="banner">
<strong>{len(flags)} selection(s) flagged.</strong> A side is flagged when the
best available price is <strong>longer</strong> than the model's fair odds.
Fair odds take the push out of the book (<code>(W+L)/W</code>) because a tie
returns the stake &mdash; <code>1/W</code> would count that as a loss and hide
real value. Check the book&nbsp;% on each fixture: a flag that ignores the
overround means little.</div>""")
    else:
        parts.append("""<div class="banner">
<strong>Model-only view &mdash; no prices loaded.</strong> These are the
model's fair odds for each line. Nothing is flagged because there is nothing
to compare against. Enter prices in <code>data/pasted_odds.txt</code> and
re-run for value flags.</div>""")

    if not flags.empty:
        parts.append('<h2>Value</h2><div class="tablewrap"><table><thead><tr>'
                     '<th class="l">div</th><th class="l">fixture</th>'
                     '<th class="l">selection</th><th>fair</th><th>best</th>'
                     '<th class="l">book</th><th>edge</th>'
                     '<th class="l">note</th></tr></thead><tbody>')
        for _, r in flags.iterrows():
            parts.append(
                f'<tr><td class="l">{esc(r["div"])}</td>'
                f'<td class="l">{esc(r["fixture"])}</td>'
                f'<td class="l">{esc(r["selection"])}</td>'
                f'<td>{num(r["fair"])}</td><td>{num(r["best"])}</td>'
                f'<td class="l">{esc(r["bookmaker"])}</td>'
                f'<td class="hedge" style="color:var(--value);font-weight:700">'
                f'{r["edge_pct"]:+.1f}%</td>'
                f'<td class="l care">{esc(r["caution"])}</td></tr>')
        parts.append("</tbody></table></div>")

    if rows.empty:
        parts.append('<div class="empty">No priceable fixtures.</div>')
    else:
        parts.append("<h2>All fixtures</h2>")
        for (div, home, away, ko), g in rows.groupby(
                ["div", "home", "away", "kickoff"], sort=False):
            n_val = 0
            for side in ("home", "away"):
                col = f"value_{side}"
                if col in g.columns:
                    n_val += int(_truthy(g[col]).sum())
            pct = _fixture_book_pct(g) if has_odds else None
            pill = f'<span class="pill">{n_val} value</span>' if n_val else ""
            care = str(g["caution"].iloc[0] or "")
            carepill = (f'<span class="pill care">{esc(care)}: mixed division</span>'
                        if care else "")
            bookpct = (f'<span class="ko">book {pct * 100:.1f}%</span>'
                       if pct is not None else "")
            parts.append(f"""<details{' open' if n_val else ''}>
<summary><span class="div">{esc(div)}</span>
{esc(home)} v {esc(away)} {pill} {carepill} {bookpct}
<span class="ko">{esc(ko.strftime('%a %d %b %H:%M'))}</span>
<span class="mu">&mu; {g["mu_h"].iloc[0]:.2f} &ndash; {g["mu_a"].iloc[0]:.2f}</span>
</summary><div class="tablewrap"><table>
<thead><tr>
<th class="l">line</th><th>push</th>
<th class="sep">{esc(home)[:14]} win</th><th>fair</th><th>best</th>
<th class="l">book</th><th>edge</th>
<th class="sep">{esc(away)[:14]} win</th><th>fair</th><th>best</th>
<th class="l">book</th><th>edge</th>
</tr></thead><tbody>""")
            for _, r in g.iterrows():
                cls = []
                if r.get("value_home"):
                    cls.append("v-home")
                if r.get("value_away"):
                    cls.append("v-away")
                push_cls = "push" if r["p_push"] == 0 else ""

                cells = [f'<td class="l">{r["line"]:+g}</td>',
                         f'<td class="{push_cls}">{100*r["p_push"]:.1f}%</td>']
                for side, grp in (("home", "hgrp"), ("away", "agrp")):
                    edge = r.get(f"edge_{side}")
                    has_e = pd.notna(edge)
                    ecls = f"{side[0]}edge"
                    if has_e and not r.get(f"value_{side}") and edge < 0:
                        ecls += " neg"
                    cells += [
                        f'<td class="sep {grp}">{100*r[f"p_{side}"]:.1f}%</td>',
                        f'<td class="{grp}">{num(r[f"fair_{side}"])}</td>',
                        f'<td class="{grp}">{num(r.get(f"best_{side}"))}</td>',
                        f'<td class="l {grp}">{esc(r.get(f"book_{side}", "") or "")}</td>',
                        f'<td class="{ecls} {grp}">'
                        f'{f"{edge:+.1f}%" if has_e else "&mdash;"}</td>',
                    ]
                parts.append(f'<tr class="{" ".join(cls)}">{"".join(cells)}</tr>')
            parts.append("</tbody></table></div></details>")

    parts.append("""<footer>
Lines are written from the home side's point of view: row <code>+2</code> is
home&nbsp;&minus;2 and away&nbsp;+2, the two sides of one market. Difference is
home minus away corners. A whole line returns the stake on an exact tie; half
lines cannot push. Prices are the best found at generation time and move &mdash;
a stale price against a fresh model number is a false flag.
<br><br>
Known limits: the model runs about 2pp light on the
<code>&ge;+5</code> region, so the longest home lines are conservative. Rolling
form ignores division, so a team marked <em>mixed division</em> is described
partly by matches against opposition it no longer faces &mdash; treat those
fixtures as low confidence.
</footer></div></body></html>""")
    return "".join(parts)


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

    if _has_prices(rows):
        flags = flagged_rows(rows)
        log.info("")
        log.info("=" * 96)
        log.info("VALUE  -  best price longer than model fair odds (%d)", len(flags))
        log.info("=" * 96)
        if flags.empty:
            log.info("  none")
        else:
            log.info("  %-4s %-28s %-22s %7s %7s %8s  %s", "div", "fixture",
                     "selection", "fair", "best", "edge", "book")
            for _, r in flags.iterrows():
                log.info("  %-4s %-28s %-22s %7.2f %7.2f %+7.1f%%  %s",
                         r["div"], r["fixture"][:28], r["selection"][:22],
                         r["fair"], r["best"], r["edge_pct"],
                         r["bookmaker"] or "-")
                if r["caution"]:
                    log.info("       ^ caution: %s (%s)", r["caution"],
                             MIXED_WINDOW_NOTE)
        log.info("=" * 96)
    else:
        log.info("no prices loaded -- model-only. Enter prices in %s",
                 PASTED_ODDS_FILE)

    log.info("wrote %s (%d rows across %d fixtures)", OUTPUT_HTML,
             len(rows), rows.groupby(["home", "away"]).ngroups)
