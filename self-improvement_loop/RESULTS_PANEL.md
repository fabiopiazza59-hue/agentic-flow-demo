# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (61 sessions, 1828 name-forecasts; mean daily APE gain -0.001%, CS [-0.008%, +0.005%]).

**Pending (2026-12-28):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.008%, +0.005%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.006%, +0.005%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0007 | [-0.002, +0.000] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.117% | [-0.002%, +0.237%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.118% | [+0.000%, +0.236%] | ✅ better |

MAPE — LLM 1.62%, free baseline 1.62%, prior close 1.74%; LLM 80% interval coverage 79.04%; names moved per session 0.6. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 56 | -0.007% | [-0.024%, +0.011%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 55 | -0.002% | [-0.018%, +0.014%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 61 | 1.13% | 1.13% | 1 |
| ADBE | 61 | 1.94% | 1.94% | 0 |
| AMD | 61 | 3.81% | 3.83% | 3 |
| AMZN | 61 | 1.65% | 1.65% | 0 |
| AVGO | 61 | 2.56% | 2.57% | 5 |
| BAC | 61 | 1.06% | 1.07% | 1 |
| CAT | 61 | 2.35% | 2.33% | 1 |
| COST | 61 | 0.94% | 0.93% | 1 |
| CRM | 61 | 1.81% | 1.81% | 0 |
| CVX | 61 | 1.21% | 1.22% | 1 |
| DIS | 61 | 1.09% | 1.09% | 2 |
| GOOGL | 61 | 1.57% | 1.59% | 2 |
| HD | 61 | 1.25% | 1.25% | 1 |
| JNJ | 61 | 1.32% | 1.31% | 1 |
| JPM | 61 | 1.14% | 1.14% | 1 |
| KO | 61 | 0.83% | 0.82% | 1 |
| LLY | 61 | 1.24% | 1.25% | 3 |
| MA | 61 | 1.14% | 1.15% | 1 |
| META | 59 | 2.04% | 2.04% | 0 |
| MSFT | 61 | 1.51% | 1.50% | 2 |
| NFLX | 61 | 1.67% | 1.67% | 0 |
| NVDA | 61 | 2.92% | 2.88% | 5 |
| ORCL | 61 | 3.14% | 3.11% | 2 |
| PEP | 61 | 1.12% | 1.12% | 0 |
| PG | 61 | 0.94% | 0.95% | 1 |
| TSLA | 61 | 2.28% | 2.28% | 0 |
| UNH | 61 | 1.63% | 1.62% | 1 |
| V | 61 | 1.10% | 1.10% | 0 |
| WMT | 61 | 1.12% | 1.13% | 1 |
| XOM | 61 | 1.25% | 1.26% | 1 |

_Research experiment, not financial advice._
