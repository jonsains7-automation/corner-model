"""Corner-handicap prices from oddschecker, at a deliberately small footprint.

Not bet365 directly: bet365's terms forbid automated access and the realistic
cost of breaking them is a limited or closed *betting account*. Oddschecker
risks an IP block at worst and carries every bookmaker's price rather than
one, which is the point -- the best price across books is materially better
than any single book's (11/10 vs 10/11 on the same selection is a 10% better
payout).

The footprint measures are the substance of this module, not decoration:

  * **Cache first, always.** Nothing is fetched if a fresh copy is on disk, so
    reruns and parser debugging touch the site zero times.
  * **Persistent browser profile**, so cookies and any Cloudflare clearance
    survive between runs. Without it every run starts cold and re-triggers the
    challenge.
  * **Headed real browser** with a genuine UA, en-GB locale and normal
    viewport. Headless Chrome is easy to fingerprint.
  * **Randomised 10-25s delays** between fixtures.
  * **Hard request cap, and abort on the first challenge.** One 403 stops the
    run. Never retry into a ban.
  * **robots.txt respected** -- which rules out /ajax-page/ and
    */view-all-markets/*, the two cheap bulk routes.

Run once per matchday, never on a schedule that fires unattended.

A manual-paste fallback (`parse_pasted_ladder`) is a first-class path, not an
afterthought: on any day the scrape is blocked, pasting the ladder off the
page keeps the interface working.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.betting import fractional_to_decimal
from src.config import (
    BROWSER_PROFILE_DIR, ODDS_CACHE_DIR, ODDS_CACHE_TTL_MINUTES,
    ODDS_DELAY_RANGE, ODDS_HEADED, ODDS_MAX_REQUESTS,
    ODDS_ROBOTS_DISALLOWED, ODDSCHECKER_BASE,
)

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36"
)

# Oddschecker slugs are lowercase, hyphenated, and use their own short team
# names, which are NOT football-data.co.uk's. Only the mappings that actually
# differ are listed; anything absent is slugified directly.
SLUG_OVERRIDES: dict[str, str] = {
    "Sheffield United": "sheffield-utd",
    "Sheffield Weds": "sheffield-wed",
    "Milton Keynes Dons": "mk-dons",
    "Peterboro": "peterborough",
    "Bristol Rvs": "bristol-rovers",
    "Bristol City": "bristol-city",
    "Newport County": "newport-county",
    "Crawley Town": "crawley-town",
    "Fleetwood Town": "fleetwood-town",
    "AFC Wimbledon": "afc-wimbledon",
    "Leyton Orient": "leyton-orient",
    "Nott'm Forest": "nottingham-forest",
    "West Brom": "west-brom",
    "QPR": "qpr",
    "Man City": "manchester-city",
    "Man United": "manchester-united",
}

LEAGUE_PATHS: dict[str, str] = {
    "E1": "/football/english/championship",
    "E2": "/football/english/league-1",
    "E3": "/football/english/league-2",
}


class OddsBlocked(RuntimeError):
    """Raised on a challenge or non-200. Stops the run; never retried."""


class RequestCapReached(RuntimeError):
    """Raised when a run would exceed ODDS_MAX_REQUESTS."""


def team_slug(name: str) -> str:
    if name in SLUG_OVERRIDES:
        return SLUG_OVERRIDES[name]
    s = name.lower().strip()
    s = s.replace("'", "").replace(".", "")
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s


def match_url(home: str, away: str, div: str, market: str = "winner") -> str:
    """Match page URL. The corner handicap table is among the markets on the
    ordinary match page -- there is no separate slug for it.

    The league segment is required: without it the path 404s. Confirmed
    against the real URL, which is
    /football/english/championship/west-ham-v-qpr/winner -- an earlier version
    of this function omitted `championship` and got a 404 on a page that
    exists.
    """
    path = LEAGUE_PATHS.get(div)
    if path is None:
        raise ValueError(
            f"no oddschecker league path known for division {div!r}; "
            f"known: {sorted(LEAGUE_PATHS)}"
        )
    return (f"{ODDSCHECKER_BASE}{path}/"
            f"{team_slug(home)}-v-{team_slug(away)}/{market}")


def assert_robots_allowed(url: str) -> None:
    """Refuse a disallowed path outright rather than relying on remembering."""
    for blocked in ODDS_ROBOTS_DISALLOWED:
        if blocked in url:
            raise ValueError(
                f"{url} matches robots.txt Disallow {blocked!r} -- refusing. "
                "Load the ordinary match page instead."
            )


def _cache_path(url: str) -> Path:
    key = re.sub(r"[^a-z0-9]+", "_", url.lower()).strip("_")
    return ODDS_CACHE_DIR / f"{key}.json"


def cache_read(url: str, ttl_minutes: int | None = None) -> dict | None:
    """Fresh cached copy, or None. A stale entry is kept, not deleted -- it is
    the fallback when a later run is blocked."""
    ttl = ODDS_CACHE_TTL_MINUTES if ttl_minutes is None else ttl_minutes
    path = _cache_path(url)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("unreadable cache %s: %s", path.name, exc)
        return None

    fetched = datetime.fromisoformat(payload["fetched_at"])
    age = datetime.now(timezone.utc) - fetched
    payload["age_minutes"] = age.total_seconds() / 60.0
    payload["stale"] = age > timedelta(minutes=ttl)
    if payload["stale"]:
        log.info("cache stale (%.0f min) for %s", payload["age_minutes"], url)
    return payload


def cache_write(url: str, html: str) -> dict:
    ODDS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "url": url,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "html": html,
    }
    _cache_path(url).write_text(json.dumps(payload), encoding="utf-8")
    return payload


class OddscheckerSession:
    """A single browser session with a request budget.

    Used as a context manager so the browser always closes, and so the request
    count is scoped to one run rather than leaking across calls.
    """

    def __init__(self, max_requests: int = ODDS_MAX_REQUESTS,
                 headed: bool = ODDS_HEADED) -> None:
        self.max_requests = max_requests
        self.headed = headed
        self.requests_made = 0
        self._ctx = None
        self._pw = None
        self._visited_leagues: set[str] = set()

    def __enter__(self) -> "OddscheckerSession":
        from playwright.sync_api import sync_playwright

        BROWSER_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        self._pw = sync_playwright().start()
        # Persistent context, not a fresh browser: cookies and any Cloudflare
        # clearance carry over, which is the single biggest anti-block win.
        self._ctx = self._pw.chromium.launch_persistent_context(
            user_data_dir=str(BROWSER_PROFILE_DIR),
            headless=not self.headed,
            user_agent=USER_AGENT,
            locale="en-GB",
            timezone_id="Europe/London",
            viewport={"width": 1440, "height": 900},
            args=["--disable-blink-features=AutomationControlled"],
        )
        return self

    def __exit__(self, *exc) -> None:
        try:
            if self._ctx:
                self._ctx.close()
        finally:
            if self._pw:
                self._pw.stop()

    def _budget(self) -> None:
        if self.requests_made >= self.max_requests:
            raise RequestCapReached(
                f"request cap {self.max_requests} reached; stopping the run"
            )

    def _goto(self, url: str) -> str:
        assert_robots_allowed(url)
        self._budget()
        page = self._ctx.new_page()
        try:
            self.requests_made += 1
            log.info("GET (%d/%d) %s", self.requests_made, self.max_requests, url)
            resp = page.goto(url, wait_until="domcontentloaded", timeout=45_000)
            status = resp.status if resp else 0
            if status == 403 or status == 429:
                raise OddsBlocked(
                    f"HTTP {status} on {url} -- challenged. Aborting the run "
                    "rather than retrying into a ban."
                )
            if status != 200:
                raise OddsBlocked(f"HTTP {status} on {url}")
            html = _settle_challenge(page, url)
            return html
        finally:
            page.close()

    def warm_league(self, div: str) -> None:
        """Load the league page once before its fixtures, so the request
        pattern resembles a person browsing rather than cold deep-links."""
        path = LEAGUE_PATHS.get(div)
        if not path or div in self._visited_leagues:
            return
        self._visited_leagues.add(div)
        try:
            self._goto(ODDSCHECKER_BASE + path)
            _pause()
        except (OddsBlocked, RequestCapReached):
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("league warm-up for %s failed (continuing): %s", div, exc)

    def fetch_corner_ladder(self, home: str, away: str, div: str,
                            use_cache: bool = True) -> dict:
        """Match page with the Corner Handicap market expanded.

        The market's odds are NOT in the initial document -- its container
        arrives empty (`"<marketId>":{}`) and the page fetches the prices when
        the market is expanded. So the ladder can only be read after a click.

        That click is an ordinary user interaction on an allowed page, and the
        resulting fetch goes to `api.oddschecker.com`, a different host from
        the one `robots.txt` governs. The disallowed `/ajax-page/` and
        `*/view-all-markets/*` routes are not used, and the robots guard on
        every navigation still refuses them.

        Cached under a distinct key, because the expanded page is a different
        artefact from the bare one.
        """
        url = match_url(home, away, div)
        cache_key = url + "#corner-handicap"
        if use_cache:
            cached = cache_read(cache_key)
            if cached and not cached["stale"]:
                log.info("cache hit (%.0f min old) %s v %s ladder",
                         cached["age_minutes"], home, away)
                return cached

        assert_robots_allowed(url)
        self._budget()
        page = self._ctx.new_page()
        try:
            self.requests_made += 1
            log.info("GET (%d/%d) %s  [corner ladder]",
                     self.requests_made, self.max_requests, url)
            resp = page.goto(url, wait_until="domcontentloaded", timeout=45_000)
            status = resp.status if resp else 0
            if status in (403, 429):
                raise OddsBlocked(f"HTTP {status} on {url} -- challenged.")
            if status != 200:
                raise OddsBlocked(f"HTTP {status} on {url}")
            _settle_challenge(page, url)

            if not _expand_market(page, "Corner Handicap"):
                raise OddsBlocked(
                    f"could not expand the Corner Handicap market on {url}. "
                    "The market may not be offered for this fixture, or the "
                    "page layout changed. Use the manual paste fallback."
                )
            page.wait_for_timeout(3000)
            # The market opens showing only the five shortest prices per
            # column, which are all positive handicaps. The negative lines --
            # the ones actually worth betting on a favourite -- are behind
            # "Show More", so it has to be exhausted, scoped to this market.
            mid = market_ids(page.content()).get("Corner Handicap")
            if mid:
                _show_more(page, mid)
            else:
                log.warning("  no Corner Handicap market id; cannot expand "
                            "the ladder past the first five lines")
            page.wait_for_timeout(1500)
            return cache_write(cache_key, page.content())
        finally:
            page.close()

    def fetch_match(self, home: str, away: str, div: str,
                    use_cache: bool = True) -> dict:
        url = match_url(home, away, div)
        if use_cache:
            cached = cache_read(url)
            if cached and not cached["stale"]:
                log.info("cache hit (%.0f min old) %s v %s",
                         cached["age_minutes"], home, away)
                return cached
        self.warm_league(div)
        html = self._goto(url)
        return cache_write(url, html)


def _looks_like_challenge(html: str) -> bool:
    markers = ("Just a moment", "cf-browser-verification", "challenge-platform",
               "Attention Required! | Cloudflare", "cf_chl_opt")
    return any(m in html for m in markers)


CHALLENGE_SETTLE_SECONDS = 25.0


def _settle_challenge(page, url: str) -> str:
    """Wait for Cloudflare's own JS challenge to clear, then return the HTML.

    Checking for the interstitial immediately after `domcontentloaded` sees it
    mid-flight: the managed challenge runs JS and replaces the document a few
    seconds later, so an early check reports "blocked" on a page that would
    have loaded fine. That is not a retry and issues no new request -- it is
    waiting for the one navigation already in progress to finish, which is the
    intended flow for a real browser.

    With a persistent profile the clearance cookie is then reused, so later
    runs usually skip the challenge entirely. If it is an *interactive*
    challenge the headed window lets it be solved by hand once, and this wait
    is the window in which to do that.
    """
    deadline = time.monotonic() + CHALLENGE_SETTLE_SECONDS
    html = page.content()
    if not _looks_like_challenge(html):
        return html

    log.info("  challenge interstitial present; waiting up to %.0fs for it "
             "to clear", CHALLENGE_SETTLE_SECONDS)
    while time.monotonic() < deadline:
        page.wait_for_timeout(1500)
        html = page.content()
        if not _looks_like_challenge(html):
            log.info("  challenge cleared")
            return html

    raise OddsBlocked(
        f"challenge on {url} did not clear in {CHALLENGE_SETTLE_SECONDS:.0f}s "
        "-- aborting rather than retrying. Open the page once in the headed "
        f"browser profile at {BROWSER_PROFILE_DIR} to clear it by hand, then "
        "re-run; the clearance cookie persists."
    )


MARKET_FILTERS: dict[str, str] = {
    # From the page's own market catalogue: each market declares the filter
    # tab it lives under, and Corner Handicap is under "Handicap Betting".
    # It is NOT visible on the default view, so the tab has to be selected
    # before the market header exists to click -- which is why a direct click
    # on the market name finds nothing.
    "Corner Handicap": "Handicap Betting",
    "Total Corners": "Stats Betting",
    "Most Corners": "Stats Betting",
}


def market_ids(html: str) -> dict[str, str]:
    """Map marketTypeName -> ocMarketId from the page's own market catalogue.

    The catalogue is embedded in the document even for markets whose odds are
    not, which makes it the reliable way to find the Corner Handicap market's
    id. Its DOM nodes are `#market_header_<id>` (the clickable h2) and
    `#<id>` (the hidden odds container).
    """
    pattern = (r'"ocMarketId":(\d+),"ocMarketSiblingId":\d+,'
               r'"marketName":"[^"]*?","marketTypeName":"([^"]+)"')
    return {m.group(2): m.group(1) for m in re.finditer(pattern, html)}


def _click_first_visible(page, selector: str, what: str) -> bool:
    """Click the first *visible* match of a selector.

    Necessary because the filter tabs are duplicated across several toolbars
    (responsive layouts) with only one rendered -- ten copies of 'Handicap
    Betting' exist, all `tabindex="-1"`, and `.first` resolves to a hidden one
    that Playwright then refuses to click.
    """
    loc = page.locator(selector)
    try:
        count = loc.count()
    except Exception:  # noqa: BLE001
        return False
    for i in range(count):
        el = loc.nth(i)
        try:
            if not el.is_visible():
                continue
            el.scroll_into_view_if_needed(timeout=4000)
            el.click(timeout=4000)
            log.info("  clicked %s (match %d/%d)", what, i + 1, count)
            return True
        except Exception:  # noqa: BLE001
            continue

    # The element can exist and still fail Playwright's visibility or
    # stability checks -- mid-animation, or inside a container that has just
    # been revealed. A direct DOM click dispatches to the real control and
    # sidesteps that, which is appropriate only because the selector is the
    # page's own id rather than a guess.
    if count:
        for i in range(count):
            try:
                loc.nth(i).dispatch_event("click", timeout=4000)
                log.info("  clicked %s via DOM event (match %d/%d)",
                         what, i + 1, count)
                return True
            except Exception:  # noqa: BLE001
                continue

    log.warning("  no clickable %s among %d match(es)", what, count)
    return False


def _select_filter(page, filter_name: str) -> bool:
    """Select a market filter tab, revealing the markets grouped under it."""
    ok = _click_first_visible(
        page, f'button:text-is("{filter_name}")', f"filter {filter_name!r}")
    if ok:
        page.wait_for_timeout(2500)
    return ok


def _expand_market(page, market_name: str) -> bool:
    """Click a market header open. Returns False if it can't be found.

    Selects the market's filter tab first where one is known: markets are
    grouped under tabs ("Handicap Betting", "Stats Betting", ...) and a market
    outside the default group has no header in the DOM until its tab is
    chosen.

    Several click strategies because the header is a styled <h2> acting as a
    button and the structure is not guaranteed; a layout change should degrade
    to the paste fallback rather than crash the run.
    """
    filter_name = MARKET_FILTERS.get(market_name)
    if filter_name:
        _select_filter(page, filter_name)

    # Prefer the catalogue-derived id: an exact node, no text matching.
    mid = market_ids(page.content()).get(market_name)
    if mid and _click_first_visible(
            page, f"#market_header_{mid}", f"{market_name!r} header #{mid}"):
        return True

    # Fallbacks, in case the catalogue format changes.
    return (_click_first_visible(page, f'h2:text-is("{market_name}")',
                                 f"{market_name!r} h2")
            or _click_first_visible(page, f'[role="button"]:text-is("{market_name}")',
                                    f"{market_name!r} role=button"))


def _show_more(page, market_id: str, max_clicks: int = 8) -> int:
    """Exhaust one market's "Show More" control. Returns clicks performed.

    **Scoped to `#<market_id>`, which is essential.** Every expanded market on
    the page has its own "Show More", and a page-wide selector clicks whichever
    one happens to be visible first -- which was a different market entirely,
    so the corner ladder never grew. The row count used to detect progress has
    to be scoped for the same reason.

    No network cost: the remaining lines are already in the page's data; this
    only reveals them.
    """
    container = f'#{market_id}'
    clicks = 0
    for _ in range(max_clicks):
        before = page.locator(f"{container} {_SEL_BET_WRAPPER}").count()
        if not _click_first_visible(
                page, f"{container} {_SEL_SHOW_MORE}", '"Show More"'):
            break
        page.wait_for_timeout(1500)
        after = page.locator(f"{container} {_SEL_BET_WRAPPER}").count()
        clicks += 1
        log.info("  ladder rows %d -> %d", before, after)
        if after <= before:
            break   # nothing new appeared; the ladder is fully shown
    log.info("  Show More clicked %d time(s)", clicks)
    return clicks


# Class names carry a hashed suffix (ExpanderBestOddsColumn_etjj2kj) that
# changes when the site is rebuilt, so every selector matches on the stable
# prefix via [class*=...] rather than the full name.
_SEL_SHOW_MORE = '[class*="ShowMoreText"]'
_SEL_BET_WRAPPER = '[class*="MarketExpanderBetWrapper"]'

_RE_COLUMN_HEADER = re.compile(
    r'class="[^"]*ExpanderBestOddsColumnHeader[^"]*"[^>]*>([^<]+)<')
_RE_COLUMN_SPLIT = re.compile(r'class="[^"]*ExpanderBestOddsColumn_[^"]*"')
_RE_BET = re.compile(
    r'class="[^"]*MarketExpanderBetName[^"]*"[^>]*>\s*([^<]+?)\s*</p>'
    r'\s*<button[^>]*>\s*([^<]+?)\s*</button>',
    re.S,
)


def parse_corner_ladder(html: str, home: str, away: str) -> list[dict]:
    """Read the Corner Handicap ladder out of an expanded match page.

    Structure (confirmed against the live West Ham v QPR page):

        <div id="<marketId>">
          <div class=ExpanderBestOddsWrapper>
            <div class=ExpanderBestOddsColumnHeader>West Ham</div>   # col 0
            <div class=ExpanderBestOddsColumnHeader>QPR</div>        # col 1
          </div>
          <div class=ExpanderBestOddsWrapper>
            <div class=ExpanderBestOddsColumn>                       # home
              <div class=MarketExpanderBetWrapper>
                <p class=MarketExpanderBetName>+5</p>
                <button>1/33</button>
              </div>
              ...

    The wrapper is called **BestOdds**, and the figure shown is the best price
    across bookmakers rather than one book's -- which is the question the plan
    left open, and the reason this is worth reading at all. The bookmaker
    offering it is not in this view; it requires opening the per-selection
    panel, which is a click per line and not worth the footprint, so
    `bookmaker` is returned empty and the price is still the best available.

    Column order is taken from the headers rather than assumed, so a page that
    renders away-first cannot silently invert every selection.

    Parsed with regex against the stable class-name prefixes rather than an
    HTML library: the markup is machine-generated and highly regular, and the
    alternative is adding a dependency outside the stack in claude.md for one
    well-defined extraction. The class suffixes are hashes that change on
    rebuild, so only the prefixes are matched.
    """
    mid = market_ids(html).get("Corner Handicap")
    body = html
    if mid:
        # Narrow to the market's own container so another market's grid can't
        # be read by mistake.
        start = html.find(f'id="{mid}"')
        if start != -1:
            body = html[start:start + 60_000]

    headers = [h.strip() for h in _RE_COLUMN_HEADER.findall(body)]
    # Split the body at each column boundary; the first chunk is pre-column.
    chunks = _RE_COLUMN_SPLIT.split(body)[1:]
    if not headers or not chunks:
        raise ValueError(
            "no Corner Handicap ladder found -- the market was probably not "
            f"expanded (headers={headers!r}, columns={len(chunks)})"
        )

    def side_for(header: str) -> str | None:
        h = header.strip().lower()
        if h == home.strip().lower():
            return "home"
        if h == away.strip().lower():
            return "away"
        return None

    out: list[dict] = []
    for header, chunk in zip(headers, chunks):
        side = side_for(header)
        if side is None:
            log.warning("column header %r matches neither %r nor %r -- skipped",
                        header, home, away)
            continue
        for raw_line, raw_price in _RE_BET.findall(chunk):
            try:
                line = float(raw_line.replace("+", "").strip())
            except ValueError:
                log.debug("unparseable handicap %r -- skipped", raw_line)
                continue
            try:
                decimal = fractional_to_decimal(raw_price)
            except (ValueError, ZeroDivisionError):
                log.debug("unparseable price %r on %s %s",
                          raw_price, side, raw_line)
                continue
            out.append({
                "side": side,
                "line": line,
                "best_decimal": decimal,
                "best_fractional": raw_price.strip(),
                "bookmaker": "",   # not shown in the best-odds grid
            })
    return out


def _pause() -> None:
    delay = random.uniform(*ODDS_DELAY_RANGE)
    log.info("  pausing %.1fs", delay)
    time.sleep(delay)


# ── Parsing ──────────────────────────────────────────────────────────────

_FRACTION = re.compile(r"^\d+/\d+$")


_RE_FIXTURE_HEADER = re.compile(r"^\s*(.+?)\s+v\.?s?\.?\s+(.+?)\s*$", re.I)
_RE_SELECTION = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s+(.*)$")
# Splits "West Ham -2 11/10 BoyleSports" into name and "-2 11/10 BoyleSports".
# Non-greedy name, so it stops at the first signed number.
_RE_INLINE = re.compile(r"^\s*(\D.*?)\s+([+-]?\d+(?:\.\d+)?\s+\S.*)$")
# A handicap on its own, no price: an unfilled row in a generated template.
_RE_BARE_LINE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


def _same_team(a: str, b: str) -> bool:
    """Compare team names tolerantly.

    A paste comes off oddschecker, which uses its own short names ('Sheffield
    Utd'), while the fixtures come from football-data ('Sheffield United').
    Comparing slugs bridges the two, and SLUG_OVERRIDES already encodes the
    mappings that differ.
    """
    if a.strip().lower() == b.strip().lower():
        return True
    return team_slug(a) == team_slug(b)


def parse_paste_file(
    text: str,
    fixtures: "list[tuple[str, str]]",
) -> dict[tuple[str, str], dict[tuple[str, float], tuple[float, str]]]:
    """Parse a multi-fixture paste into {(home, away): {(side, row): (odds, book)}}.

    Prices are entered exactly as a bookmaker writes them -- a team and its
    handicap -- because that is what is on the screen being copied from. One
    block per fixture, in either of two shapes, and they can be mixed:

        West Ham v QPR          |   West Ham v QPR
        West Ham                |   West Ham -2 11/10 BoyleSports
        -2    11/10             |   QPR +2 10/11
        QPR                     |
        +2    10/11             |

    The returned key is the LADDER ROW, not the pasted handicap. A handicap
    pair is printed as "home -L" and "away +L" for the same row L, so:

        home  -L  ->  row +L      (home giving L)
        away  +L  ->  row +L      (away receiving L)

    i.e. the home handicap's sign is flipped and the away handicap's is kept.
    Both land on the same row, which is what makes a single signed ladder able
    to show both sides without a side column.

    Rules: `#` comments and blanks ignored; a bare handicap with no price is
    an unfilled template row and is skipped silently; a repeated selection
    replaces the earlier one; anything unrecognised is warned about rather
    than guessed at. Team names match by slug, so oddschecker's spellings
    work against football-data's fixtures.
    """
    out: dict[tuple[str, str], dict[tuple[str, float], tuple[float, str]]] = {}
    current: tuple[str, str] | None = None
    side: str | None = None
    unmatched: list[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if _RE_BARE_LINE.match(line):
            continue

        header = _RE_FIXTURE_HEADER.match(line)
        if header:
            hit = next(
                ((h, a) for h, a in fixtures
                 if _same_team(header.group(1), h)
                 and _same_team(header.group(2), a)), None)
            if hit:
                current, side = hit, None
                out.setdefault(hit, {})
                continue

        if current is None:
            unmatched.append(line)
            continue
        home, away = current

        if _same_team(line, home):
            side = "home"
            continue
        if _same_team(line, away):
            side = "away"
            continue

        inline = _RE_INLINE.match(line)
        which, payload = side, line
        if inline:
            name, rest = inline.group(1).strip(), inline.group(2)
            named = ("home" if _same_team(name, home)
                     else "away" if _same_team(name, away) else None)
            if named:
                which, payload = named, rest

        if which is None:
            unmatched.append(line)
            continue

        parsed = _parse_selection(payload)
        if not parsed:
            unmatched.append(line)
            continue
        handicap, decimal, book = parsed
        row = -handicap if which == "home" else handicap
        out[current][(which, row)] = (decimal, book)

    for line in unmatched:
        log.warning("paste: ignored unrecognised line %r", line)
    for key, entries in out.items():
        if entries:
            log.info("paste: %s v %s -> %d price(s)", key[0], key[1], len(entries))
    return out


def _parse_selection(text: str) -> tuple[float, float, str] | None:
    """Parse '+2  11/10  BoyleSports' into (line, decimal_odds, bookmaker).

    Takes the best price on the row when several are given, so pasting a whole
    row of bookmakers yields the best available rather than whichever happened
    to be leftmost -- which is the entire reason for preferring best price.
    """
    m = _RE_SELECTION.match(text)
    if not m:
        return None
    try:
        handicap = float(m.group(1))
    except ValueError:
        return None

    tokens = m.group(2).split()
    prices: list[tuple[float, str]] = []
    words = {"evs", "even", "evens"}
    for i, token in enumerate(tokens):
        is_frac = bool(_FRACTION.match(token)) or token.lower() in words
        if is_frac:
            book = ""
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if nxt and not _FRACTION.match(nxt) and nxt.lower() not in words:
                try:
                    float(nxt)
                except ValueError:
                    book = nxt
            prices.append((fractional_to_decimal(token), book))
        else:
            try:
                value = float(token)
            except ValueError:
                continue
            if value > 1.0:
                book = ""
                nxt = tokens[i + 1] if i + 1 < len(tokens) else None
                if nxt and not _FRACTION.match(nxt) and nxt.lower() not in words:
                    try:
                        float(nxt)
                    except ValueError:
                        book = nxt
                prices.append((value, book))

    if not prices:
        return None
    best_decimal, best_book = max(prices, key=lambda t: t[0])
    return handicap, best_decimal, best_book


def parse_pasted_ladder(text: str, home: str, away: str) -> list[dict]:
    """Parse a corner-handicap ladder pasted from the page.

    Deliberately forgiving about layout, because a human pasting from a
    browser will not produce tidy input. Each line is expected to name a team
    and a handicap, then one or more fractional prices, optionally with a
    bookmaker name. Examples that parse:

        West Ham -2 11/10 BoyleSports
        West Ham  -2   10/11
        QPR +2 11/10 Coral

    Returns one dict per recognised selection, with the best price found on
    that line and the bookmaker beside it if given.
    """
    out: list[dict] = []
    for raw in text.splitlines():
        line_text = raw.strip()
        if not line_text:
            continue

        side = None
        for team, which in ((home, "home"), (away, "away")):
            if line_text.lower().startswith(team.lower()):
                side = which
                line_text = line_text[len(team):].strip()
                break
        if side is None:
            continue

        m = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*(.*)$", line_text)
        if not m:
            continue
        handicap = float(m.group(1))
        rest = m.group(2).split()

        prices: list[tuple[float, str]] = []
        for i, token in enumerate(rest):
            if _FRACTION.match(token) or token.lower() in {"evs", "evens"}:
                book = ""
                if i + 1 < len(rest) and not _FRACTION.match(rest[i + 1]):
                    book = rest[i + 1]
                prices.append((fractional_to_decimal(token), book))
        if not prices:
            continue

        best_decimal, best_book = max(prices, key=lambda t: t[0])
        out.append({
            "side": side,
            "line": handicap,
            "best_decimal": best_decimal,
            "bookmaker": best_book,
            "n_prices": len(prices),
        })
    return out
