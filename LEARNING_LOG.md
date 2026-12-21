# Learning log

One entry per experiment. Fill in **Prediction** before anything runs or before
opening `output/metrics.json`. Fill in **Actual** and **What I learned** after.
Being wrong is the point — the gap is what you study.

---

## Experiment 001 — Baseline vs current best on 2023-24 validation

- **Date:** 2026-10-13
- **Run labels (from `output/metrics.json`):** baseline = `__________` · best model = `__________`
- **Question:** How good is the current model, really, against the naive baseline on the validation season?

### Prediction (write before looking)

| Measure | Baseline | Best model | My confidence (low / med / high) |
| --- | --- | --- | --- |
| RPS (primary, lower is better) | | | |
| Log loss on bucketed difference | | | |
| Relative RPS improvement over baseline (%) | — | | |

**Calibration — where will the best model be wrong?**

| Corner-difference bucket | Over-confident / about right / under-confident | Why I think so |
| --- | --- | --- |
| ≤ −3 (away dominance) | | |
| −2 to +2 (close) | | |
| +3 to +4 | | |
| ≥ +5 (home dominance) | | |

**Biggest weakness I expect to find:**

**What result would make me think the model has no real edge:**

### Actual (fill in after)

| Measure | Baseline | Best model |
| --- | --- | --- |
| RPS | | |
| Log loss | | |
| Relative RPS improvement (%) | — | |

**Calibration observed:**

### What I learned

- Where my prediction was furthest off:
- Why (my best explanation):
- What I'd test next because of it:

---
