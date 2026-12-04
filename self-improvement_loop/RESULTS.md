# 📈 AMZN Daily Close Predictor — Results

_Auto-generated after every run. Verdicts use pre-open forecasts only and anytime-valid 95% confidence sequences, so they stay valid although this page is re-read daily. PASS = predicted close within ±1% of actual._

## Verdict
❌ **No edge yet** — all-time MAPE 1.65% is nominally ahead of the free baseline 1.72% by 0.07%, but the difference is not distinguishable from noise (paired over 82 pre-open days: mean 0.07%, anytime-valid 95% CS [-0.034%, +0.171%]; fixed-sample 90% CI [-0.02%, 0.26%], sign test p=0.3203).

**Awaiting score (2026-12-04):** close ≈ **255.92** (down, P(up) 29%, 80% interval 249.17–262.85) vs prior close 258.78; anchored to 255.92 (yfinance_ext, live, refreshed 1×).

## Scoreboard — all-time, pre-open forecasts only

_Every forecaster is scored as a calibrated predictive distribution (CRPS: lower is better; coverage should match its nominal level). The **free baseline** is the latest pre-open trade the forecast was anchored to — the prior close when there was none._

| Metric | Model (arm A) | Random walk (prior close) | Free baseline (pre-open price) |
|---|---|---|---|
| Days | 82 | 82 | 82 |
| MAPE | 1.65% | 1.78% | 1.72% |
| CRPS | 1.35% | 1.41% | 1.40% |
| 80% interval coverage | 78.05% | 73.17% | 78.05% |
| 50% interval coverage | 52.44% | 50.00% | 52.44% |
| Brier of P(up) | 0.219 | 0.250 | 0.232 |

**Does the model add value?** Paired daily gains, anytime-valid 95% confidence sequences (valid although this page is re-read every day):

| Comparison | Mean daily gain | 95% CS | Verdict |
|---|---|---|---|
| APE vs free baseline | 0.07% | [-0.034%, +0.171%] | ≈ not distinguishable |
| APE vs random walk | 0.12% | [-0.137%, +0.382%] | ≈ not distinguishable |
| CRPS vs free baseline | 0.05% | [-0.018%, +0.119%] | ≈ not distinguishable |
| CRPS vs random walk | 0.07% | [-0.126%, +0.257%] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs random walk | 0.031 | [-0.013, +0.074] | ≈ not distinguishable |

## Self-improvement lab — measured, not narrated

Aggregation rules are replayed over every pre-open day using only earlier data. A rule replaces the equal-weight mean only when its anytime-valid confidence sequence (Bonferroni over 5 challengers, α=0.05) shows it is better; the judge and the gates are switched off the same way once shown to hurt ([`evals/lab.py`](src/evals/lab.py)).

**Champion: `mean`** (reference — no challenger has proven better yet; 70 days replayed).

| Rule | MAPE | Gain vs mean | CS (α/K) | Status |
|---|---|---|---|---|
| mean (reference) | 1.57% | — | — | 🏆 champion |
| median | 1.60% | -0.03% | [-0.157%, +0.097%] | ≈ not distinguishable |
| trimmed_mean | 1.60% | -0.03% | [-0.124%, +0.059%] | ≈ not distinguishable |
| inverse_mse | 1.59% | -0.02% | [-0.056%, +0.024%] | ≈ not distinguishable |
| best_recent | 1.80% | -0.22% | [-0.457%, +0.008%] | ≈ not distinguishable |
| shrink_half | 1.64% | -0.07% | [-0.160%, +0.017%] | ≈ not distinguishable |

- **Judge adjustment** (APE of blend − APE after the judge's clamped σ-move; v2 rows): n=48, mean 0.02%, CS [-0.034%, +0.073%] → judge **on**.
- **Guardrail gates** (APE before − after the gates): n=48, mean -0.00%, CS [-0.017%, +0.014%] → gates **on**.
- **Legacy v1 pipeline** (judge wrote the number) vs the plain mean of its own analysts: mean -0.17% over 34 pre-open days, CS [-0.407%, +0.059%] — ≈ not distinguishable (negative = the judge cost accuracy).

### Integrity & mechanism

- **40 scored row(s) were created after their session opened** and are excluded from every verdict. They saw part of the tape they forecast. New post-open rows are refused (`--allow-late` to override), and the schedule now researches the evening before and only re-anchors in the morning.
- **Pre-open coverage:** 20 of the last 20 sessions (since 2026-11-06) got a forecast written before the open.
- **Live anchors:** 48 of 82 pre-open forecasts were anchored on a real after-hours/pre-market trade (the rest on the prior close — before v2 the quote feed silently echoed it).
- **Gate effect** (ungated − gated APE, paired over 48 days): -0.00% 90% CI [-0.01%, 0.01%], gates helped on 5/9 decisive days (sign test p=1.0). Gates fired on 13 of them.

## Metrics

| Metric | All-time (pre-open) — verdict basis | Last 20 (all rows) | All-time (all rows) |
|---|---|---|---|
| Scored days | 82 | 20 | 122 |
| PASS rate (±1%) | 42.68% | 45.00% | 44.26% |
| Directional accuracy | 63.41% | 80.00% | 60.66% |
| MAPE | 1.65% | 1.60% | 1.57% |
| Baseline MAPE (random walk) | 1.78% | 2.06% | 1.64% |
| Edge (baseline − model) | 0.12% | 0.46% | 0.08% |
| Brier (confidence calib.) | 0.25 | 0.26 | 0.26 |

## Per-strategy scorecards

| Strategy | Obs | Win rate (closest) | MAPE | Weight hint |
|---|---|---|---|---|
| news | 110 | 30.91% | 1.41% | 0.22 |
| technical | 110 | 10.91% | 1.55% | 0.20 |
| contrarian | 110 | 27.27% | 1.61% | 0.20 |
| momentum | 110 | 17.27% | 1.68% | 0.19 |
| macro | 110 | 13.64% | 1.71% | 0.19 |

## Last 20 scored model predictions
_(backfill seed rows are excluded from metrics and this table; they appear only as price-history context on the dashboard chart. ⚠️ = written after the open, excluded from verdicts)_

| Date | Predicted | Actual | APE | PASS | Dir hit | Beat baseline | Closest | Pre-open |
|---|---|---|---|---|---|---|---|---|
| 2026-12-03 | 257.71 | 258.78 | 0.41% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-12-02 | 262.30 | 262.47 | 0.06% | ✅ | ✅ | ❌ | — | ✅ |
| 2026-12-01 | 260.90 | 262.48 | 0.60% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-11-30 | 255.05 | 258.74 | 1.43% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-11-27 | 246.77 | 254.12 | 2.89% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-11-25 | 244.77 | 244.43 | 0.14% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-11-24 | 253.64 | 252.29 | 0.54% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-11-23 | 251.00 | 255.39 | 1.72% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-11-20 | 256.37 | 246.82 | 3.87% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-11-19 | 271.32 | 257.37 | 5.42% | ❌ | ❌ | ❌ | — | ✅ |
| 2026-11-18 | 260.20 | 267.74 | 2.82% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-11-17 | 256.01 | 257.89 | 0.73% | ✅ | ❌ | ❌ | — | ✅ |
| 2026-11-16 | 263.56 | 257.75 | 2.25% | ❌ | ✅ | ✅ | macro | ✅ |
| 2026-11-13 | 268.46 | 266.66 | 0.68% | ✅ | ❌ | ❌ | contrarian | ✅ |
| 2026-11-12 | 267.03 | 267.44 | 0.15% | ✅ | ✅ | ✅ | macro | ✅ |
| 2026-11-11 | 273.14 | 266.17 | 2.62% | ❌ | ❌ | ❌ | contrarian | ✅ |
| 2026-11-10 | 267.13 | 270.87 | 1.38% | ❌ | ✅ | ✅ | momentum | ✅ |
| 2026-11-09 | 260.31 | 266.93 | 2.48% | ❌ | ✅ | ✅ | momentum | ✅ |
| 2026-11-06 | 257.15 | 259.30 | 0.83% | ✅ | ✅ | ❌ | macro | ✅ |
| 2026-11-05 | 262.97 | 260.21 | 1.06% | ❌ | ✅ | ✅ | news | ✅ |

## 🅰️/🅱️ A/B test — ensemble+gates vs raven-style prior+pulse

_Both arms forecast the same sessions from the same pre-open snapshot (paired test). Only days on which both forecasts were written before the open count._

**Verdict:** Arm A leads on paired MAPE (mean daily delta 0.07% in A's favor over 74 pre-open days); B wins 29/62 decisive days (sign test p=0.7035, descriptive); anytime-valid 95% CS [-0.230%, +0.097%] includes zero — not distinguishable from noise.

**B's awaiting score (2026-12-04):** close ≈ **255.92** (down, adj 0.0σ, 0 evidence items).

| All-time, pre-open | A — ensemble+gates | B — raven prior+pulse |
|---|---|---|
| Scored days | 82 | 74 |
| PASS rate (±1%) | 42.68% | 44.59% |
| Directional accuracy | 63.41% | 64.86% |
| MAPE | 1.65% | 1.80% |
| Edge vs free baseline | 0.07% | -0.00% |

Clean paired days: 74 (of 97 paired); B wins 29/62 decisive; mean daily APE delta (A−B) -0.07%; CRPS delta (A−B) anytime-valid 95% CS [-0.156%, +0.065%] (undecided).
_This is a research experiment, not financial advice._
