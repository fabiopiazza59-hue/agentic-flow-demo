# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (50 sessions, 1498 name-forecasts; mean daily APE gain -0.001%, CS [-0.009%, +0.007%]).

**Pending (2026-12-08):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.009%, +0.007%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.007%, +0.006%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0009 | [-0.002, +0.001] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.131% | [-0.012%, +0.274%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.133% | [-0.008%, +0.273%] | ≈ not distinguishable |

MAPE — LLM 1.64%, free baseline 1.64%, prior close 1.77%; LLM 80% interval coverage 78.90%; names moved per session 0.8. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 45 | -0.008% | [-0.030%, +0.013%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 44 | -0.002% | [-0.023%, +0.018%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 50 | 1.13% | 1.12% | 1 |
| ADBE | 50 | 1.85% | 1.85% | 0 |
| AMD | 50 | 3.83% | 3.85% | 3 |
| AMZN | 50 | 1.72% | 1.72% | 0 |
| AVGO | 50 | 2.64% | 2.64% | 5 |
| BAC | 50 | 1.05% | 1.06% | 1 |
| CAT | 50 | 2.44% | 2.42% | 1 |
| COST | 50 | 0.89% | 0.89% | 1 |
| CRM | 50 | 1.81% | 1.81% | 0 |
| CVX | 50 | 1.14% | 1.15% | 1 |
| DIS | 50 | 1.13% | 1.13% | 2 |
| GOOGL | 50 | 1.53% | 1.55% | 2 |
| HD | 50 | 1.28% | 1.29% | 1 |
| JNJ | 50 | 1.42% | 1.41% | 1 |
| JPM | 50 | 1.09% | 1.08% | 1 |
| KO | 50 | 0.86% | 0.85% | 1 |
| LLY | 50 | 1.32% | 1.33% | 3 |
| MA | 50 | 1.16% | 1.17% | 1 |
| META | 48 | 2.05% | 2.05% | 0 |
| MSFT | 50 | 1.41% | 1.40% | 2 |
| NFLX | 50 | 1.66% | 1.66% | 0 |
| NVDA | 50 | 2.80% | 2.76% | 5 |
| ORCL | 50 | 3.30% | 3.27% | 2 |
| PEP | 50 | 1.09% | 1.09% | 0 |
| PG | 50 | 0.99% | 1.00% | 1 |
| TSLA | 50 | 2.44% | 2.44% | 0 |
| UNH | 50 | 1.72% | 1.71% | 1 |
| V | 50 | 1.11% | 1.11% | 0 |
| WMT | 50 | 1.19% | 1.19% | 1 |
| XOM | 50 | 1.18% | 1.19% | 1 |

_Research experiment, not financial advice._
