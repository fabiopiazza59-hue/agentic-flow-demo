# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (48 sessions, 1438 name-forecasts; mean daily APE gain -0.001%, CS [-0.010%, +0.007%]).

**Pending (2026-12-04):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.010%, +0.007%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.008%, +0.006%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0009 | [-0.002, +0.001] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.110% | [-0.026%, +0.246%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.111% | [-0.022%, +0.245%] | ≈ not distinguishable |

MAPE — LLM 1.65%, free baseline 1.65%, prior close 1.76%; LLM 80% interval coverage 79.13%; names moved per session 0.8. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 43 | -0.008% | [-0.031%, +0.014%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 42 | -0.002% | [-0.024%, +0.019%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 48 | 1.13% | 1.13% | 1 |
| ADBE | 48 | 1.90% | 1.90% | 0 |
| AMD | 48 | 3.89% | 3.91% | 3 |
| AMZN | 48 | 1.76% | 1.76% | 0 |
| AVGO | 48 | 2.65% | 2.66% | 5 |
| BAC | 48 | 1.07% | 1.08% | 1 |
| CAT | 48 | 2.46% | 2.44% | 1 |
| COST | 48 | 0.91% | 0.91% | 1 |
| CRM | 48 | 1.86% | 1.86% | 0 |
| CVX | 48 | 1.18% | 1.19% | 1 |
| DIS | 48 | 1.14% | 1.13% | 2 |
| GOOGL | 48 | 1.54% | 1.55% | 2 |
| HD | 48 | 1.30% | 1.31% | 1 |
| JNJ | 48 | 1.47% | 1.46% | 1 |
| JPM | 48 | 1.09% | 1.08% | 1 |
| KO | 48 | 0.88% | 0.87% | 1 |
| LLY | 48 | 1.35% | 1.36% | 3 |
| MA | 48 | 1.18% | 1.18% | 1 |
| META | 46 | 2.02% | 2.02% | 0 |
| MSFT | 48 | 1.38% | 1.37% | 2 |
| NFLX | 48 | 1.62% | 1.63% | 0 |
| NVDA | 48 | 2.79% | 2.74% | 5 |
| ORCL | 48 | 3.31% | 3.27% | 2 |
| PEP | 48 | 1.10% | 1.10% | 0 |
| PG | 48 | 1.02% | 1.03% | 1 |
| TSLA | 48 | 2.30% | 2.30% | 0 |
| UNH | 48 | 1.75% | 1.74% | 1 |
| V | 48 | 1.13% | 1.13% | 0 |
| WMT | 48 | 1.20% | 1.21% | 1 |
| XOM | 48 | 1.22% | 1.23% | 1 |

_Research experiment, not financial advice._
