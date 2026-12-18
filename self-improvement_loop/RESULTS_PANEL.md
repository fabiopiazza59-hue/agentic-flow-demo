# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (57 sessions, 1708 name-forecasts; mean daily APE gain -0.001%, CS [-0.008%, +0.006%]).

**Pending (2026-12-18):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.008%, +0.006%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.006%, +0.005%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0008 | [-0.002, +0.000] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.121% | [-0.006%, +0.249%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.123% | [-0.003%, +0.249%] | ≈ not distinguishable |

MAPE — LLM 1.66%, free baseline 1.66%, prior close 1.78%; LLM 80% interval coverage 78.33%; names moved per session 0.7. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 52 | -0.007% | [-0.025%, +0.011%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 51 | -0.002% | [-0.019%, +0.015%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 57 | 1.13% | 1.13% | 1 |
| ADBE | 57 | 1.96% | 1.96% | 0 |
| AMD | 57 | 3.90% | 3.92% | 3 |
| AMZN | 57 | 1.67% | 1.67% | 0 |
| AVGO | 57 | 2.64% | 2.65% | 5 |
| BAC | 57 | 1.08% | 1.09% | 1 |
| CAT | 57 | 2.44% | 2.43% | 1 |
| COST | 57 | 0.93% | 0.93% | 1 |
| CRM | 57 | 1.85% | 1.85% | 0 |
| CVX | 57 | 1.19% | 1.20% | 1 |
| DIS | 57 | 1.09% | 1.08% | 2 |
| GOOGL | 57 | 1.59% | 1.60% | 2 |
| HD | 57 | 1.29% | 1.29% | 1 |
| JNJ | 57 | 1.39% | 1.39% | 1 |
| JPM | 57 | 1.17% | 1.17% | 1 |
| KO | 57 | 0.86% | 0.85% | 1 |
| LLY | 57 | 1.29% | 1.30% | 3 |
| MA | 57 | 1.14% | 1.14% | 1 |
| META | 55 | 2.10% | 2.10% | 0 |
| MSFT | 57 | 1.52% | 1.52% | 2 |
| NFLX | 57 | 1.71% | 1.71% | 0 |
| NVDA | 57 | 2.93% | 2.89% | 5 |
| ORCL | 57 | 3.25% | 3.23% | 2 |
| PEP | 57 | 1.10% | 1.10% | 0 |
| PG | 57 | 0.96% | 0.96% | 1 |
| TSLA | 57 | 2.34% | 2.34% | 0 |
| UNH | 57 | 1.69% | 1.69% | 1 |
| V | 57 | 1.10% | 1.10% | 0 |
| WMT | 57 | 1.16% | 1.16% | 1 |
| XOM | 57 | 1.24% | 1.24% | 1 |

_Research experiment, not financial advice._
