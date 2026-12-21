# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (59 sessions, 1768 name-forecasts; mean daily APE gain -0.001%, CS [-0.008%, +0.006%]).

**Pending (2026-12-22):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.008%, +0.006%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.006%, +0.005%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0008 | [-0.002, +0.000] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.118% | [-0.005%, +0.242%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.119% | [-0.002%, +0.241%] | ≈ not distinguishable |

MAPE — LLM 1.64%, free baseline 1.64%, prior close 1.76%; LLM 80% interval coverage 79.01%; names moved per session 0.6. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 54 | -0.007% | [-0.024%, +0.011%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 53 | -0.002% | [-0.019%, +0.015%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 59 | 1.15% | 1.15% | 1 |
| ADBE | 59 | 1.94% | 1.94% | 0 |
| AMD | 59 | 3.85% | 3.87% | 3 |
| AMZN | 59 | 1.68% | 1.68% | 0 |
| AVGO | 59 | 2.62% | 2.62% | 5 |
| BAC | 59 | 1.07% | 1.07% | 1 |
| CAT | 59 | 2.40% | 2.38% | 1 |
| COST | 59 | 0.94% | 0.93% | 1 |
| CRM | 59 | 1.84% | 1.84% | 0 |
| CVX | 59 | 1.21% | 1.22% | 1 |
| DIS | 59 | 1.10% | 1.09% | 2 |
| GOOGL | 59 | 1.60% | 1.61% | 2 |
| HD | 59 | 1.28% | 1.28% | 1 |
| JNJ | 59 | 1.35% | 1.35% | 1 |
| JPM | 59 | 1.16% | 1.15% | 1 |
| KO | 59 | 0.84% | 0.83% | 1 |
| LLY | 59 | 1.25% | 1.26% | 3 |
| MA | 59 | 1.13% | 1.13% | 1 |
| META | 57 | 2.07% | 2.07% | 0 |
| MSFT | 59 | 1.54% | 1.53% | 2 |
| NFLX | 59 | 1.71% | 1.71% | 0 |
| NVDA | 59 | 2.91% | 2.87% | 5 |
| ORCL | 59 | 3.17% | 3.15% | 2 |
| PEP | 59 | 1.11% | 1.11% | 0 |
| PG | 59 | 0.95% | 0.96% | 1 |
| TSLA | 59 | 2.35% | 2.35% | 0 |
| UNH | 59 | 1.65% | 1.64% | 1 |
| V | 59 | 1.09% | 1.09% | 0 |
| WMT | 59 | 1.13% | 1.13% | 1 |
| XOM | 59 | 1.26% | 1.26% | 1 |

_Research experiment, not financial advice._
