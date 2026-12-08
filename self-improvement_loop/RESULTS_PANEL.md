# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (51 sessions, 1528 name-forecasts; mean daily APE gain -0.001%, CS [-0.009%, +0.007%]).

**Pending (2026-12-09):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.009%, +0.007%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.007%, +0.006%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0009 | [-0.002, +0.001] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.126% | [-0.016%, +0.267%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.127% | [-0.012%, +0.266%] | ≈ not distinguishable |

MAPE — LLM 1.63%, free baseline 1.63%, prior close 1.76%; LLM 80% interval coverage 79.05%; names moved per session 0.7. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 46 | -0.008% | [-0.029%, +0.013%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 45 | -0.002% | [-0.022%, +0.018%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 51 | 1.13% | 1.13% | 1 |
| ADBE | 51 | 1.87% | 1.87% | 0 |
| AMD | 51 | 3.86% | 3.88% | 3 |
| AMZN | 51 | 1.71% | 1.71% | 0 |
| AVGO | 51 | 2.60% | 2.60% | 5 |
| BAC | 51 | 1.04% | 1.04% | 1 |
| CAT | 51 | 2.40% | 2.39% | 1 |
| COST | 51 | 0.89% | 0.88% | 1 |
| CRM | 51 | 1.81% | 1.81% | 0 |
| CVX | 51 | 1.13% | 1.13% | 1 |
| DIS | 51 | 1.12% | 1.11% | 2 |
| GOOGL | 51 | 1.54% | 1.55% | 2 |
| HD | 51 | 1.27% | 1.28% | 1 |
| JNJ | 51 | 1.41% | 1.40% | 1 |
| JPM | 51 | 1.09% | 1.09% | 1 |
| KO | 51 | 0.86% | 0.85% | 1 |
| LLY | 51 | 1.29% | 1.31% | 3 |
| MA | 51 | 1.15% | 1.15% | 1 |
| META | 49 | 2.01% | 2.01% | 0 |
| MSFT | 51 | 1.45% | 1.45% | 2 |
| NFLX | 51 | 1.65% | 1.65% | 0 |
| NVDA | 51 | 2.80% | 2.76% | 5 |
| ORCL | 51 | 3.25% | 3.22% | 2 |
| PEP | 51 | 1.07% | 1.07% | 0 |
| PG | 51 | 0.99% | 0.99% | 1 |
| TSLA | 51 | 2.40% | 2.40% | 0 |
| UNH | 51 | 1.70% | 1.70% | 1 |
| V | 51 | 1.11% | 1.11% | 0 |
| WMT | 51 | 1.18% | 1.19% | 1 |
| XOM | 51 | 1.16% | 1.17% | 1 |

_Research experiment, not financial advice._
