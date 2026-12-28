# 📈 AMZN Daily Close Predictor — Results

_Auto-generated after every run. Verdicts use pre-open forecasts only and anytime-valid 95% confidence sequences, so they stay valid although this page is re-read daily. PASS = predicted close within ±1% of actual._

## Verdict
❌ **No edge yet** — all-time MAPE 1.57% is nominally ahead of the free baseline 1.63% by 0.06%, but the difference is not distinguishable from noise (paired over 97 pre-open days: mean 0.06%, anytime-valid 95% CS [-0.029%, +0.145%]; fixed-sample 90% CI [0.00%, 0.25%], sign test p=0.2229).

**Awaiting score (2026-12-28):** close ≈ **273.82** (down, P(up) 44%, 80% interval 267.83–279.96) vs prior close 274.21; anchored to 273.83 (yfinance_ext, live, refreshed 2×).

## Scoreboard — all-time, pre-open forecasts only

_Every forecaster is scored as a calibrated predictive distribution (CRPS: lower is better; coverage should match its nominal level). The **free baseline** is the latest pre-open trade the forecast was anchored to — the prior close when there was none._

| Metric | Model (arm A) | Random walk (prior close) | Free baseline (pre-open price) |
|---|---|---|---|
| Days | 97 | 97 | 97 |
| MAPE | 1.57% | 1.70% | 1.63% |
| CRPS | 1.27% | 1.35% | 1.32% |
| 80% interval coverage | 80.41% | 75.26% | 80.41% |
| 50% interval coverage | 51.55% | 53.61% | 55.67% |
| Brier of P(up) | 0.221 | 0.250 | 0.232 |

**Does the model add value?** Paired daily gains, anytime-valid 95% confidence sequences (valid although this page is re-read every day):

| Comparison | Mean daily gain | 95% CS | Verdict |
|---|---|---|---|
| APE vs free baseline | 0.06% | [-0.029%, +0.145%] | ≈ not distinguishable |
| APE vs random walk | 0.13% | [-0.100%, +0.358%] | ≈ not distinguishable |
| CRPS vs free baseline | 0.05% | [-0.011%, +0.104%] | ≈ not distinguishable |
| CRPS vs random walk | 0.08% | [-0.088%, +0.243%] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs random walk | 0.029 | [-0.011, +0.068] | ≈ not distinguishable |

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

- **Judge adjustment** (APE of blend − APE after the judge's clamped σ-move; v2 rows): n=63, mean 0.01%, CS [-0.025%, +0.055%] → judge **on**.
- **Guardrail gates** (APE before − after the gates): n=63, mean -0.00%, CS [-0.013%, +0.011%] → gates **on**.
- **Legacy v1 pipeline** (judge wrote the number) vs the plain mean of its own analysts: mean -0.17% over 34 pre-open days, CS [-0.407%, +0.059%] — ≈ not distinguishable (negative = the judge cost accuracy).

### Integrity & mechanism

- **40 scored row(s) were created after their session opened** and are excluded from every verdict. They saw part of the tape they forecast. New post-open rows are refused (`--allow-late` to override), and the schedule now researches the evening before and only re-anchors in the morning.
- **Pre-open coverage:** 20 of the last 20 sessions (since 2026-11-30) got a forecast written before the open.
- **Live anchors:** 63 of 97 pre-open forecasts were anchored on a real after-hours/pre-market trade (the rest on the prior close — before v2 the quote feed silently echoed it).
- **Gate effect** (ungated − gated APE, paired over 63 days): -0.00% 90% CI [-0.01%, 0.01%], gates helped on 5/9 decisive days (sign test p=1.0). Gates fired on 20 of them.

## Metrics

| Metric | All-time (pre-open) — verdict basis | Last 20 (all rows) | All-time (all rows) |
|---|---|---|---|
| Scored days | 97 | 20 | 137 |
| PASS rate (±1%) | 42.27% | 45.00% | 43.80% |
| Directional accuracy | 62.89% | 70.00% | 60.58% |
| MAPE | 1.57% | 1.09% | 1.52% |
| Baseline MAPE (random walk) | 1.70% | 1.37% | 1.60% |
| Edge (baseline − model) | 0.13% | 0.28% | 0.09% |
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
| 2026-12-24 | 273.48 | 274.21 | 0.27% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-12-23 | 273.30 | 273.24 | 0.02% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-12-22 | 269.11 | 272.83 | 1.36% | ❌ | ❌ | ❌ | — | ✅ |
| 2026-12-21 | 266.17 | 269.62 | 1.28% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-12-18 | 258.82 | 264.38 | 2.10% | ❌ | ❌ | ❌ | — | ✅ |
| 2026-12-17 | 250.36 | 259.43 | 3.50% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-12-16 | 251.09 | 250.29 | 0.32% | ✅ | ❌ | ❌ | — | ✅ |
| 2026-12-15 | 254.00 | 250.87 | 1.25% | ❌ | ❌ | ❌ | — | ✅ |
| 2026-12-14 | 253.20 | 253.28 | 0.03% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-12-11 | 249.44 | 252.39 | 1.17% | ❌ | ❌ | ❌ | — | ✅ |
| 2026-12-10 | 254.19 | 249.89 | 1.72% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-12-09 | 258.50 | 257.55 | 0.37% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-12-08 | 256.33 | 259.43 | 1.19% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-12-07 | 252.00 | 255.26 | 1.28% | ❌ | ❌ | ❌ | — | ✅ |
| 2026-12-04 | 255.92 | 254.52 | 0.55% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-12-03 | 257.71 | 258.78 | 0.41% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-12-02 | 262.30 | 262.47 | 0.06% | ✅ | ✅ | ❌ | — | ✅ |
| 2026-12-01 | 260.90 | 262.48 | 0.60% | ✅ | ✅ | ✅ | — | ✅ |
| 2026-11-30 | 255.05 | 258.74 | 1.43% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-11-27 | 246.77 | 254.12 | 2.89% | ❌ | ✅ | ✅ | — | ✅ |

## 🅰️/🅱️ A/B test — ensemble+gates vs raven-style prior+pulse

_Both arms forecast the same sessions from the same pre-open snapshot (paired test). Only days on which both forecasts were written before the open count._

**Verdict:** Arm A leads on paired MAPE (mean daily delta 0.06% in A's favor over 89 pre-open days); B wins 29/62 decisive days (sign test p=0.7035, descriptive); anytime-valid 95% CS [-0.190%, +0.080%] includes zero — not distinguishable from noise.

**B's awaiting score (2026-12-28):** close ≈ **273.82** (down, adj 0.0σ, 0 evidence items).

| All-time, pre-open | A — ensemble+gates | B — raven prior+pulse |
|---|---|---|
| Scored days | 97 | 89 |
| PASS rate (±1%) | 42.27% | 43.82% |
| Directional accuracy | 62.89% | 64.04% |
| MAPE | 1.57% | 1.68% |
| Edge vs free baseline | 0.06% | -0.00% |

Clean paired days: 89 (of 112 paired); B wins 29/62 decisive; mean daily APE delta (A−B) -0.06%; CRPS delta (A−B) anytime-valid 95% CS [-0.132%, +0.052%] (undecided).
_This is a research experiment, not financial advice._
