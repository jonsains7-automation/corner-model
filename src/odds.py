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


def _pause() -> None:
    delay = random.uniform(*ODDS_DELAY_RANGE)
    log.info("  pausing %.1fs", delay)
    time.sleep(delay)


# ── Parsing ──────────────────────────────────────────────────────────────

_FRACTION = re.compile(r"^\d+/\d+$")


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
        from src.betting import fractional_to_decimal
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
