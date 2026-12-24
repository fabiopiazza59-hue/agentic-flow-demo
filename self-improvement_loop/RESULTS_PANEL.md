# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (60 sessions, 1798 name-forecasts; mean daily APE gain -0.001%, CS [-0.008%, +0.006%]).

**Pending (2026-12-24):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.008%, +0.006%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.006%, +0.005%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0007 | [-0.002, +0.000] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.118% | [-0.003%, +0.240%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.119% | [-0.000%, +0.239%] | ≈ not distinguishable |

MAPE — LLM 1.64%, free baseline 1.64%, prior close 1.75%; LLM 80% interval coverage 79.14%; names moved per session 0.6. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 55 | -0.007% | [-0.024%, +0.011%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 54 | -0.002% | [-0.018%, +0.015%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 60 | 1.14% | 1.13% | 1 |
| ADBE | 60 | 1.93% | 1.93% | 0 |
| AMD | 60 | 3.87% | 3.89% | 3 |
| AMZN | 60 | 1.67% | 1.67% | 0 |
| AVGO | 60 | 2.60% | 2.61% | 5 |
| BAC | 60 | 1.06% | 1.07% | 1 |
| CAT | 60 | 2.38% | 2.36% | 1 |
| COST | 60 | 0.94% | 0.94% | 1 |
| CRM | 60 | 1.82% | 1.82% | 0 |
| CVX | 60 | 1.22% | 1.23% | 1 |
| DIS | 60 | 1.10% | 1.09% | 2 |
| GOOGL | 60 | 1.58% | 1.59% | 2 |
| HD | 60 | 1.27% | 1.27% | 1 |
| JNJ | 60 | 1.33% | 1.32% | 1 |
| JPM | 60 | 1.15% | 1.14% | 1 |
| KO | 60 | 0.83% | 0.83% | 1 |
| LLY | 60 | 1.24% | 1.25% | 3 |
| MA | 60 | 1.14% | 1.14% | 1 |
| META | 58 | 2.05% | 2.05% | 0 |
| MSFT | 60 | 1.52% | 1.51% | 2 |
| NFLX | 60 | 1.68% | 1.68% | 0 |
| NVDA | 60 | 2.94% | 2.90% | 5 |
| ORCL | 60 | 3.16% | 3.13% | 2 |
| PEP | 60 | 1.11% | 1.11% | 0 |
| PG | 60 | 0.95% | 0.95% | 1 |
| TSLA | 60 | 2.31% | 2.31% | 0 |
| UNH | 60 | 1.64% | 1.63% | 1 |
| V | 60 | 1.09% | 1.09% | 0 |
| WMT | 60 | 1.13% | 1.13% | 1 |
| XOM | 60 | 1.26% | 1.27% | 1 |

_Research experiment, not financial advice._
