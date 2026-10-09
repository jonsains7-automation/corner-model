"""Exploratory analysis of matches.parquet.

Answers four questions:
  1. Distribution of corner_diff (home - away): mean, std, normalised value_counts
  2. Mean HC and AC per league
  3. Variance-to-mean ratio of corners_for per team per season (describe)
  4. Pearson correlation between HC and AC within matches

Writes:
  output/corner_diff_histogram.png
  output/explore.html
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import MATCHES_PARQUET, OUTPUT_DIR

log = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────────

def _load() -> pd.DataFrame:
    df = pd.read_parquet(MATCHES_PARQUET)
    if not {"HC", "AC", "HomeTeam", "AwayTeam", "league", "season"}.issubset(df.columns):
        raise ValueError("matches.parquet missing expected columns")
    df["corner_diff"] = df["HC"] - df["AC"]
    return df


# ── analysis functions ────────────────────────────────────────────────────

def q1_corner_diff_distribution(df: pd.DataFrame) -> dict:
    """Distribution of corner_diff: mean, std, normalised value_counts."""
    s = df["corner_diff"]
    vc = (
        s.value_counts(normalize=True)
        .sort_index()
        .rename("proportion")
        .reset_index()
        .rename(columns={"index": "corner_diff"})
    )
    return {
        "mean": round(float(s.mean()), 4),
        "std": round(float(s.std()), 4),
        "value_counts": vc,
    }


def q2_mean_corners_per_league(df: pd.DataFrame) -> pd.DataFrame:
    """Mean HC and AC per league."""
    return (
        df.groupby("league")[["HC", "AC"]]
        .mean()
        .round(3)
        .rename(columns={"HC": "mean_HC", "AC": "mean_AC"})
        .assign(mean_diff=lambda x: (x["mean_HC"] - x["mean_AC"]).round(3))
        .sort_values("mean_diff", ascending=False)
    )


def q3_variance_to_mean_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """VMR of corners_for per team per season, described across all (team, season) pairs.

    Long format: each match contributes two rows (home team's corners_for = HC,
    away team's corners_for = AC).  VMR = var / mean, computed per group.
    VMR > 1 signals overdispersion — relevant for choosing Poisson vs NB.
    """
    home = df[["HomeTeam", "season", "HC"]].rename(
        columns={"HomeTeam": "team", "HC": "corners_for"}
    )
    away = df[["AwayTeam", "season", "AC"]].rename(
        columns={"AwayTeam": "team", "AC": "corners_for"}
    )
    long = pd.concat([home, away], ignore_index=True)
    vmr = (
        long.groupby(["team", "season"])["corners_for"]
        .agg(var="var", mean="mean")
        .assign(vmr=lambda x: x["var"] / x["mean"])
        .dropna()["vmr"]
    )
    return vmr.describe().round(4).to_frame("vmr")


def _build_long_vmr(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame of (team, season, league, vmr) — one row per group."""
    home = df[["HomeTeam", "season", "league", "HC"]].rename(
        columns={"HomeTeam": "team", "HC": "corners_for"}
    )
    away = df[["AwayTeam", "season", "league", "AC"]].rename(
        columns={"AwayTeam": "team", "AC": "corners_for"}
    )
    long = pd.concat([home, away], ignore_index=True)
    return (
        long.groupby(["team", "season", "league"])["corners_for"]
        .agg(var="var", mean="mean")
        .assign(vmr=lambda x: x["var"] / x["mean"])
        .dropna()
        .reset_index()
    )


def q3_vmr_by_league(df: pd.DataFrame) -> pd.DataFrame:
    """describe() of VMR per league, plus IQR column, sorted by median VMR."""
    vmr_df = _build_long_vmr(df)
    desc = (
        vmr_df.groupby("league")["vmr"]
        .describe()
        .round(4)
    )
    desc["IQR"] = (desc["75%"] - desc["25%"]).round(4)
    return desc.sort_values("50%", ascending=False)


def q3_vmr_by_season(df: pd.DataFrame) -> pd.DataFrame:
    """describe() of VMR per season, plus IQR column, sorted chronologically."""
    vmr_df = _build_long_vmr(df)
    desc = (
        vmr_df.groupby("season")["vmr"]
        .describe()
        .round(4)
    )
    desc["IQR"] = (desc["75%"] - desc["25%"]).round(4)
    return desc.sort_index()


def q4_hc_ac_correlation(df: pd.DataFrame) -> dict:
    """Pearson correlation between HC and AC within matches."""
    r = df["HC"].corr(df["AC"])
    n = len(df)
    # Fisher z → 95 % CI
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return {
        "pearson_r": round(float(r), 4),
        "n": n,
        "ci_95_low": round(float(lo), 4),
        "ci_95_high": round(float(hi), 4),
    }


# ── plot ─────────────────────────────────────────────────────────────────

def plot_corner_diff(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))

    counts = df["corner_diff"].value_counts(normalize=True).sort_index()
    ax.bar(counts.index, counts.values, color="#4C72B0", alpha=0.85, width=0.8)

    mean_val = df["corner_diff"].mean()
    ax.axvline(mean_val, color="#DD4444", linewidth=1.8, linestyle="--",
               label=f"mean = {mean_val:.2f}")

    ax.set_xlabel("Corner Difference (Home − Away)", fontsize=12)
    ax.set_ylabel("Proportion of matches", fontsize=12)
    ax.set_title("Distribution of Corner Difference", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = out_dir / "corner_diff_histogram.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("saved %s", out)
    return out


# ── HTML report ───────────────────────────────────────────────────────────

_CSS = """
<style>
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0f1117;
         color: #e0e0e0; max-width: 960px; margin: 40px auto; padding: 0 24px; }
  h1   { color: #7eb8f7; border-bottom: 2px solid #2a3a5a; padding-bottom: 8px; }
  h2   { color: #a0c4ff; margin-top: 40px; }
  h3   { color: #c9d8f0; }
  .card { background: #1c2333; border-radius: 10px; padding: 20px 28px;
          margin: 16px 0; box-shadow: 0 2px 12px rgba(0,0,0,.4); }
  .kv  { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px,1fr));
          gap: 12px; margin-top: 10px; }
  .kv-item { background: #253048; border-radius: 8px; padding: 12px 16px; }
  .kv-item .label { font-size: .78rem; color: #8899bb; text-transform: uppercase;
                    letter-spacing: .05em; }
  .kv-item .value { font-size: 1.5rem; font-weight: 600; color: #7eb8f7; }
  table { border-collapse: collapse; width: 100%; font-size: .92rem; }
  th    { background: #253048; color: #a0c4ff; padding: 8px 14px;
          text-align: left; border-bottom: 2px solid #2a3a5a; }
  td    { padding: 7px 14px; border-bottom: 1px solid #1e2a40; }
  tr:hover td { background: #222d44; }
  img   { max-width: 100%; border-radius: 8px; margin: 12px 0; }
  .note { font-size: .85rem; color: #8899bb; margin-top: 8px; }
  .tag  { display:inline-block; background:#2a4a7a; border-radius:4px;
          padding:2px 8px; font-size:.8rem; color:#90b8f0; margin-left:6px; }
</style>
"""


def _kv_block(items: dict) -> str:
    inner = "".join(
        f'<div class="kv-item"><div class="label">{k}</div>'
        f'<div class="value">{v}</div></div>'
        for k, v in items.items()
    )
    return f'<div class="kv">{inner}</div>'


def _df_to_html(df: pd.DataFrame) -> str:
    return df.to_html(classes="", border=0, index=True)


def build_html(
    q1: dict,
    q2: pd.DataFrame,
    q3: pd.DataFrame,
    q4: dict,
    hist_path: Path,
    out_dir: Path,
) -> Path:
    # Encode image as base64 so the HTML is self-contained
    import base64
    img_b64 = base64.b64encode(hist_path.read_bytes()).decode()
    img_tag = f'<img src="data:image/png;base64,{img_b64}" alt="corner diff histogram">'

    # Q1 value_counts table (top 20 rows around 0)
    vc = q1["value_counts"]
    vc_html = vc.to_html(classes="", border=0, index=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Corner Model — Exploratory Analysis</title>
  {_CSS}
</head>
<body>
  <h1>⚽ Corner Handicap Model — Exploratory Analysis</h1>

  <h2>1. Corner Difference Distribution <span class="tag">Home − Away</span></h2>
  <div class="card">
    {_kv_block({"Mean": q1["mean"], "Std Dev": q1["std"],
                "Matches": q4["n"]})}
    {img_tag}
    <h3>Normalised value_counts</h3>
    {vc_html}
  </div>

  <h2>2. Mean Corners per League</h2>
  <div class="card">
    {_df_to_html(q2)}
    <p class="note">mean_diff = mean_HC − mean_AC. Positive = home team averages more corners.</p>
  </div>

  <h2>3. Variance-to-Mean Ratio of Corners-For <span class="tag">per team per season</span></h2>
  <div class="card">
    {_df_to_html(q3)}
    <p class="note">VMR &gt; 1 signals overdispersion. Median VMR above 1 favours Negative Binomial over Poisson.</p>
  </div>

  <h2>4. HC ↔ AC Correlation within Matches</h2>
  <div class="card">
    {_kv_block({"Pearson r": q4["pearson_r"],
                "95% CI low": q4["ci_95_low"],
                "95% CI high": q4["ci_95_high"],
                "n": q4["n"]})}
    <p class="note">A positive correlation means both teams tend to get more corners in the same match — likely shared game-state effects (pace, late chasing). The copula step in Stage 5 exists to capture this.</p>
  </div>

</body>
</html>"""

    out = out_dir / "explore.html"
    out.write_text(html, encoding="utf-8")
    log.info("saved %s", out)
    return out


# ── CLI ───────────────────────────────────────────────────────────────────

def run() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("loading matches.parquet …")
    df = _load()
    log.info("  %d rows", len(df))

    log.info("Q1 — corner_diff distribution")
    q1 = q1_corner_diff_distribution(df)
    log.info("  mean=%.4f  std=%.4f", q1["mean"], q1["std"])

    log.info("Q2 — mean HC/AC per league")
    q2 = q2_mean_corners_per_league(df)
    log.info("\n%s", q2.to_string())

    log.info("Q3 — VMR of corners_for per team/season")
    q3 = q3_variance_to_mean_ratio(df)
    log.info("\n%s", q3.to_string())

    log.info("Q4 — HC/AC correlation")
    q4 = q4_hc_ac_correlation(df)
    log.info(
        "  r=%.4f  95%%CI=[%.4f, %.4f]  n=%d",
        q4["pearson_r"], q4["ci_95_low"], q4["ci_95_high"], q4["n"],
    )

    hist_path = plot_corner_diff(df, OUTPUT_DIR)
    report_path = build_html(q1, q2, q3, q4, hist_path, OUTPUT_DIR)

    log.info("=" * 60)
    log.info("Report: %s", report_path)
    log.info("Open the HTML file in any browser to view results.")
    log.info("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    run()
