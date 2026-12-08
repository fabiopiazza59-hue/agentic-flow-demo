# 📈 AMZN Daily Close Predictor — Results

_Auto-generated after every run. Verdicts use pre-open forecasts only and anytime-valid 95% confidence sequences, so they stay valid although this page is re-read daily. PASS = predicted close within ±1% of actual._

## Verdict
❌ **No edge yet** — all-time MAPE 1.63% is nominally ahead of the free baseline 1.70% by 0.07%, but the difference is not distinguishable from noise (paired over 85 pre-open days: mean 0.07%, anytime-valid 95% CS [-0.033%, +0.165%]; fixed-sample 90% CI [-0.01%, 0.26%], sign test p=0.278).

**Next forecast (2026-12-09):** close ≈ **258.28** (down, P(up) 38%, 80% interval 251.88–264.85) vs prior close 259.43; anchored to 258.28 (yfinance_ext, live, refreshed 1×).

## Scoreboard — all-time, pre-open forecasts only

_Every forecaster is scored as a calibrated predictive distribution (CRPS: lower is better; coverage should match its nominal level). The **free baseline** is the latest pre-open trade the forecast was anchored to — the prior close when there was none._

| Metric | Model (arm A) | Random walk (prior close) | Free baseline (pre-open price) |
|---|---|---|---|
| Days | 85 | 85 | 85 |
| MAPE | 1.63% | 1.76% | 1.70% |
| CRPS | 1.33% | 1.40% | 1.38% |
| 80% interval coverage | 78.82% | 74.12% | 78.82% |
| 50% interval coverage | 51.76% | 51.76% | 54.12% |
| Brier of P(up) | 0.220 | 0.250 | 0.232 |

**Does the model add value?** Paired daily gains, anytime-valid 95% confidence sequences (valid although this page is re-read every day):

| Comparison | Mean daily gain | 95% CS | Verdict |
|---|---|---|---|
| APE vs free baseline | 0.07% | [-0.033%, +0.165%] | ≈ not distinguishable |
| APE vs random walk | 0.12% | [-0.131%, +0.381%] | ≈ not distinguishable |
| CRPS vs free baseline | 0.05% | [-0.015%, +0.116%] | ≈ not distinguishable |
| CRPS vs random walk | 0.07% | [-0.115%, +0.256%] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs random walk | 0.030 | [-0.014, +0.073] | ≈ not distinguishable |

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

- **Judge adjustment** (APE of blend − APE after the judge's clamped σ-move; v2 rows): n=51, mean 0.02%, CS [-0.032%, +0.068%] → judge **on**.
- **Guardrail gates** (APE before − after the gates): n=51, mean -0.00%, CS [-0.016%, +0.014%] → gates **on**.
- **Legacy v1 pipeline** (judge wrote the number) vs the plain mean of its own analysts: mean -0.17% over 34 pre-open days, CS [-0.407%, +0.059%] — ≈ not distinguishable (negative = the judge cost accuracy).

### Integrity & mechanism

- **40 scored row(s) were created after their session opened** and are excluded from every verdict. They saw part of the tape they forecast. New post-open rows are refused (`--allow-late` to override), and the schedule now researches the evening before and only re-anchors in the morning.
- **Pre-open coverage:** 20 of the last 20 sessions (since 2026-11-11) got a forecast written before the open.
- **Live anchors:** 51 of 85 pre-open forecasts were anchored on a real after-hours/pre-market trade (the rest on the prior close — before v2 the quote feed silently echoed it).
- **Gate effect** (ungated − gated APE, paired over 51 days): -0.00% 90% CI [-0.01%, 0.01%], gates helped on 5/9 decisive days (sign test p=1.0). Gates fired on 14 of them.

## Metrics

| Metric | All-time (pre-open) — verdict basis | Last 20 (all rows) | All-time (all rows) |
|---|---|---|---|
| Scored days | 85 | 20 | 125 |
| PASS rate (±1%) | 42.35% | 45.00% | 44.00% |
| Directional accuracy | 63.53% | 75.00% | 60.80% |
| MAPE | 1.63% | 1.54% | 1.55% |
| Baseline MAPE (random walk) | 1.76% | 1.97% | 1.63% |
| Edge (baseline − model) | 0.12% | 0.43% | 0.08% |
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
| 2026-12-08 | 256.33 | 259.43 | 1.19% | ❌ | ✅ | ✅ | — | ✅ |
| 2026-12-07 | 252.00 | 255.26 | 1.28% | ❌ | ❌ | ❌ | — | ✅ |
| 2026-12-04 | 255.92 | 254.52 | 0.55% | ✅ | ✅ | ✅ | — | ✅ |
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

## 🅰️/🅱️ A/B test — ensemble+gates vs raven-style prior+pulse

_Both arms forecast the same sessions from the same pre-open snapshot (paired test). Only days on which both forecasts were written before the open count._

**Verdict:** Arm A leads on paired MAPE (mean daily delta 0.06% in A's favor over 77 pre-open days); B wins 29/62 decisive days (sign test p=0.7035, descriptive); anytime-valid 95% CS [-0.221%, +0.093%] includes zero — not distinguishable from noise.

**B's next forecast (2026-12-09):** close ≈ **258.28** (down, adj 0.0σ, 0 evidence items).

| All-time, pre-open | A — ensemble+gates | B — raven prior+pulse |
|---|---|---|
| Scored days | 85 | 77 |
| PASS rate (±1%) | 42.35% | 44.16% |
| Directional accuracy | 63.53% | 64.94% |
| MAPE | 1.63% | 1.76% |
| Edge vs free baseline | 0.07% | -0.00% |

Clean paired days: 77 (of 100 paired); B wins 29/62 decisive; mean daily APE delta (A−B) -0.06%; CRPS delta (A−B) anytime-valid 95% CS [-0.150%, +0.062%] (undecided).
_This is a research experiment, not financial advice._
