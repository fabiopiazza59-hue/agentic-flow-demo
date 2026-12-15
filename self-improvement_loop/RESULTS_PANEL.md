# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (55 sessions, 1648 name-forecasts; mean daily APE gain -0.001%, CS [-0.009%, +0.006%]).

**Pending (2026-12-15):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.009%, +0.006%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.007%, +0.005%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0008 | [-0.002, +0.000] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.127% | [-0.004%, +0.259%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.129% | [-0.001%, +0.258%] | ≈ not distinguishable |

MAPE — LLM 1.63%, free baseline 1.63%, prior close 1.76%; LLM 80% interval coverage 78.33%; names moved per session 0.7. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 50 | -0.007% | [-0.026%, +0.012%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 49 | -0.002% | [-0.020%, +0.016%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 55 | 1.14% | 1.14% | 1 |
| ADBE | 55 | 1.96% | 1.96% | 0 |
| AMD | 55 | 3.85% | 3.87% | 3 |
| AMZN | 55 | 1.65% | 1.65% | 0 |
| AVGO | 55 | 2.61% | 2.62% | 5 |
| BAC | 55 | 1.06% | 1.07% | 1 |
| CAT | 55 | 2.44% | 2.42% | 1 |
| COST | 55 | 0.90% | 0.90% | 1 |
| CRM | 55 | 1.84% | 1.84% | 0 |
| CVX | 55 | 1.15% | 1.15% | 1 |
| DIS | 55 | 1.06% | 1.06% | 2 |
| GOOGL | 55 | 1.53% | 1.54% | 2 |
| HD | 55 | 1.26% | 1.26% | 1 |
| JNJ | 55 | 1.40% | 1.39% | 1 |
| JPM | 55 | 1.14% | 1.13% | 1 |
| KO | 55 | 0.88% | 0.87% | 1 |
| LLY | 55 | 1.29% | 1.30% | 3 |
| MA | 55 | 1.12% | 1.13% | 1 |
| META | 53 | 2.10% | 2.10% | 0 |
| MSFT | 55 | 1.48% | 1.47% | 2 |
| NFLX | 55 | 1.72% | 1.72% | 0 |
| NVDA | 55 | 2.80% | 2.76% | 5 |
| ORCL | 55 | 3.11% | 3.09% | 2 |
| PEP | 55 | 1.10% | 1.10% | 0 |
| PG | 55 | 0.97% | 0.98% | 1 |
| TSLA | 55 | 2.36% | 2.36% | 0 |
| UNH | 55 | 1.68% | 1.67% | 1 |
| V | 55 | 1.07% | 1.07% | 0 |
| WMT | 55 | 1.15% | 1.15% | 1 |
| XOM | 55 | 1.18% | 1.19% | 1 |

_Research experiment, not financial advice._
