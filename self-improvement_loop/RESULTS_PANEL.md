# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (47 sessions, 1408 name-forecasts; mean daily APE gain -0.001%, CS [-0.010%, +0.007%]).

**Pending (2026-12-03):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.010%, +0.007%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.008%, +0.006%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.001 | [-0.002, +0.001] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.109% | [-0.030%, +0.249%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.111% | [-0.026%, +0.247%] | ≈ not distinguishable |

MAPE — LLM 1.66%, free baseline 1.66%, prior close 1.77%; LLM 80% interval coverage 79.33%; names moved per session 0.8. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 42 | -0.009% | [-0.032%, +0.014%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 41 | -0.003% | [-0.025%, +0.020%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 47 | 1.14% | 1.14% | 1 |
| ADBE | 47 | 1.93% | 1.93% | 0 |
| AMD | 47 | 3.83% | 3.86% | 3 |
| AMZN | 47 | 1.79% | 1.79% | 0 |
| AVGO | 47 | 2.66% | 2.67% | 5 |
| BAC | 47 | 1.07% | 1.08% | 1 |
| CAT | 47 | 2.49% | 2.47% | 1 |
| COST | 47 | 0.90% | 0.90% | 1 |
| CRM | 47 | 1.81% | 1.81% | 0 |
| CVX | 47 | 1.19% | 1.20% | 1 |
| DIS | 47 | 1.16% | 1.15% | 2 |
| GOOGL | 47 | 1.54% | 1.56% | 2 |
| HD | 47 | 1.32% | 1.32% | 1 |
| JNJ | 47 | 1.47% | 1.47% | 1 |
| JPM | 47 | 1.09% | 1.08% | 1 |
| KO | 47 | 0.88% | 0.87% | 1 |
| LLY | 47 | 1.35% | 1.36% | 3 |
| MA | 47 | 1.18% | 1.19% | 1 |
| META | 45 | 2.05% | 2.05% | 0 |
| MSFT | 47 | 1.41% | 1.40% | 2 |
| NFLX | 47 | 1.64% | 1.64% | 0 |
| NVDA | 47 | 2.80% | 2.75% | 5 |
| ORCL | 47 | 3.33% | 3.29% | 2 |
| PEP | 47 | 1.11% | 1.11% | 0 |
| PG | 47 | 1.03% | 1.04% | 1 |
| TSLA | 47 | 2.32% | 2.32% | 0 |
| UNH | 47 | 1.77% | 1.77% | 1 |
| V | 47 | 1.12% | 1.12% | 0 |
| WMT | 47 | 1.21% | 1.22% | 1 |
| XOM | 47 | 1.24% | 1.25% | 1 |

_Research experiment, not financial advice._
