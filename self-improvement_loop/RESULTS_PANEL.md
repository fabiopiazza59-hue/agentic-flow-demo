# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (56 sessions, 1678 name-forecasts; mean daily APE gain -0.001%, CS [-0.008%, +0.006%]).

**Pending (2026-12-17):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.008%, +0.006%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.006%, +0.005%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0008 | [-0.002, +0.000] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.121% | [-0.009%, +0.251%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.122% | [-0.006%, +0.251%] | ≈ not distinguishable |

MAPE — LLM 1.64%, free baseline 1.64%, prior close 1.76%; LLM 80% interval coverage 78.13%; names moved per session 0.7. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 51 | -0.007% | [-0.026%, +0.012%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 50 | -0.002% | [-0.020%, +0.016%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 56 | 1.14% | 1.14% | 1 |
| ADBE | 56 | 1.98% | 1.98% | 0 |
| AMD | 56 | 3.80% | 3.82% | 3 |
| AMZN | 56 | 1.64% | 1.64% | 0 |
| AVGO | 56 | 2.58% | 2.58% | 5 |
| BAC | 56 | 1.05% | 1.06% | 1 |
| CAT | 56 | 2.42% | 2.40% | 1 |
| COST | 56 | 0.93% | 0.93% | 1 |
| CRM | 56 | 1.85% | 1.85% | 0 |
| CVX | 56 | 1.18% | 1.19% | 1 |
| DIS | 56 | 1.10% | 1.09% | 2 |
| GOOGL | 56 | 1.53% | 1.55% | 2 |
| HD | 56 | 1.30% | 1.31% | 1 |
| JNJ | 56 | 1.42% | 1.41% | 1 |
| JPM | 56 | 1.14% | 1.14% | 1 |
| KO | 56 | 0.87% | 0.86% | 1 |
| LLY | 56 | 1.30% | 1.32% | 3 |
| MA | 56 | 1.15% | 1.15% | 1 |
| META | 54 | 2.07% | 2.07% | 0 |
| MSFT | 56 | 1.49% | 1.49% | 2 |
| NFLX | 56 | 1.72% | 1.72% | 0 |
| NVDA | 56 | 2.82% | 2.78% | 5 |
| ORCL | 56 | 3.19% | 3.16% | 2 |
| PEP | 56 | 1.11% | 1.11% | 0 |
| PG | 56 | 0.97% | 0.98% | 1 |
| TSLA | 56 | 2.34% | 2.34% | 0 |
| UNH | 56 | 1.67% | 1.67% | 1 |
| V | 56 | 1.11% | 1.11% | 0 |
| WMT | 56 | 1.17% | 1.17% | 1 |
| XOM | 56 | 1.22% | 1.23% | 1 |

_Research experiment, not financial advice._
