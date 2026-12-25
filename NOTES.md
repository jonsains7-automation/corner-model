# Session notes

One numbered section per working session, oldest first. Each session uses the
same numbered sub-headings, so `4.3` always means "session 4, what I learned".

- **Search by session:** `## 4.`
- **Search by topic:** the `Tags:` line (e.g. `Tags:.*scraper`)
- **Search by date:** `2026-12-21`

Other logs in this folder:
- `QUESTIONS.md`: open and resolved modelling questions, in full detail.
- `LEARNING_LOG.md`: experiment predictions vs actual results, one numbered
  entry per experiment. Sessions here refer to them by number only (e.g.
  "ran Experiment 001, see LEARNING_LOG"), so the predictions and results
  stay together in one place.

## Index

| # | Date | Title |
| --- | --- | --- |
| 1 | 2026-07-22 | Original model built (reconstructed) |
| 2 | 2026-10-09 | Rebuild, tail diagnosis, betting interface and scraper (reconstructed) |
| 3 | 2026-10-13 | Handicap convention and learning mode (reconstructed) |
| 4 | 2026-12-21 | Git/GitHub setup and session log |

<!--
Template for each new session. Copy it below the last one, add a row to the
Index, and number the sub-headings to match.

## N. YYYY-MM-DD — Title

**Tags:** comma, separated, keywords

### N.1 What we did
### N.2 Decisions made (and why)
### N.3 What I learned
### N.4 Open questions / next steps
-->

---

## 1. 2026-07-22 — Original model built (reconstructed)

**Tags:** baseline, setup, history

*Reconstructed from git history; details are thinner than for later sessions.*

### 1.1 What we did
- Built the first version of the corner handicap model (commit "Initial commit:
  corner handicap model as left on 2026-07-22").
- Set up `claude.md` (project rules) and `spec.md` (pipeline design).

### 1.2 Decisions made (and why)
- See `spec.md` for the original pipeline design.

### 1.3 What I learned
- Not recorded.

### 1.4 Open questions / next steps
- Carried forward in `QUESTIONS.md`.

---

## 2. 2026-10-09 — Rebuild, tail diagnosis, betting interface and scraper (reconstructed)

**Tags:** environment, data, tail, covid, training-window, betting, scraper, oddschecker, interface

*Reconstructed from git history and `QUESTIONS.md`.*

### 2.1 What we did
- Moved the project to its own folder, rebuilt the Python environment
  (dedicated `corner-model` conda env), refreshed the data and added a fixtures
  feed.
- Diagnosed the ≥+5 corner-difference tail underestimate.
- Added the betting maths, the matchday interface, and a scraper for the
  oddschecker corner handicap ladder.
- Added a paste fallback for odds, and `python -m src template`, which builds a
  pre-filled odds sheet for the matchday.
- Suppressed value flags on ladders whose prices aren't monotonic.

### 2.2 Decisions made (and why)
- **Training window is post-COVID only** (1718/1819/1920/2223). The two
  behind-closed-doors seasons distorted the tail; hard exclusion was chosen
  over recency weighting or a crowd term.
- **Scraper stops rather than retries** when Cloudflare hardens.

### 2.3 What I learned
- Not recorded.

### 2.4 Open questions / next steps
- The −2 line on the scraper is still unverified; see `QUESTIONS.md`.

---

## 3. 2026-10-13 — Handicap convention and learning mode (reconstructed)

**Tags:** handicap, push, ladder, learning-mode

*Reconstructed from git history and file dates.*

### 3.1 What we did
- Settled the handicap convention and rebuilt the ladder around it.
- Added a "Learning mode" section to `claude.md`: explain before coding, predict
  before running, quiz after each stage.
- Created `LEARNING_LOG.md` with an Experiment 001 template (baseline vs best
  model on 2023-24 validation). It isn't filled in yet.

### 3.2 Decisions made (and why)
- **Push convention for whole-number lines** (see `QUESTIONS.md`).

### 3.3 What I learned
- Not recorded.

### 3.4 Open questions / next steps
- Scraped away-side prices don't price monotonically; the cause is unresolved
  (see `QUESTIONS.md`).
- Experiment 001: write the prediction before opening `metrics.json`.

---

## 4. 2026-12-21 — Git/GitHub setup and session log

**Tags:** git, github, housekeeping, notes

### 4.1 What we did
- Confirmed the project is already a git repo (10 commits, branch `master`) with
  no GitHub remote yet.
- Checked it's safe to push:
  - No secrets are tracked; the browser profile with its cookies is ignored.
  - The largest file is about 0.7 MB, and the whole history is about 6 MB.
- Wrote out the steps to create a GitHub repo and push to it.
- Renamed the old `NOTES.md` (the questions log) to `QUESTIONS.md` and updated
  the comments in `src/` that referred to it.
- Started this session log as the new `NOTES.md`.

### 4.2 Decisions made (and why)
- **Separate session log from the questions log.** `QUESTIONS.md` is organised
  by topic (open/resolved); this file is organised by date. Mixing them would
  make both harder to scan.
- **Private GitHub repo recommended.** `data/raw/` season CSVs are tracked and
  would be published too.

### 4.3 What I learned
- **Repo vs remote:**
  - A *repo* is the local history in `.git/`.
  - A *remote* (conventionally called `origin`) is a copy elsewhere, e.g. on
    GitHub.
  - `git push -u origin main` uploads your commits and remembers the link, so
    after that a plain `git push` is enough.
- **Create the GitHub repo empty.** Adding a README there creates a second
  history, and the first push is rejected.
- **Workflow:** `git add` (stage) → `git commit -m "..."` (snapshot) →
  `git push` (upload).

### 4.4 Open questions / next steps
- Create the empty GitHub repo and push (steps in the session-4 chat).
- `DECISIONS.md` (rule 7 in `claude.md`) doesn't exist yet. Create it and
  back-fill it from `claude.md`'s dated exceptions.
- Experiment 001 in `LEARNING_LOG.md` is still blank.
