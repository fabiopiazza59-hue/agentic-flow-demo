# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (49 sessions, 1468 name-forecasts; mean daily APE gain -0.001%, CS [-0.010%, +0.007%]).

**Pending (2026-12-07):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.010%, +0.007%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.007%, +0.006%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0009 | [-0.002, +0.001] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.129% | [-0.017%, +0.275%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.131% | [-0.013%, +0.274%] | ≈ not distinguishable |

MAPE — LLM 1.64%, free baseline 1.64%, prior close 1.77%; LLM 80% interval coverage 79.15%; names moved per session 0.8. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 44 | -0.008% | [-0.030%, +0.014%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 43 | -0.002% | [-0.023%, +0.019%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 49 | 1.12% | 1.12% | 1 |
| ADBE | 49 | 1.87% | 1.87% | 0 |
| AMD | 49 | 3.85% | 3.87% | 3 |
| AMZN | 49 | 1.73% | 1.73% | 0 |
| AVGO | 49 | 2.68% | 2.68% | 5 |
| BAC | 49 | 1.07% | 1.08% | 1 |
| CAT | 49 | 2.43% | 2.41% | 1 |
| COST | 49 | 0.89% | 0.89% | 1 |
| CRM | 49 | 1.83% | 1.83% | 0 |
| CVX | 49 | 1.16% | 1.17% | 1 |
| DIS | 49 | 1.11% | 1.11% | 2 |
| GOOGL | 49 | 1.52% | 1.54% | 2 |
| HD | 49 | 1.28% | 1.29% | 1 |
| JNJ | 49 | 1.44% | 1.44% | 1 |
| JPM | 49 | 1.10% | 1.09% | 1 |
| KO | 49 | 0.86% | 0.86% | 1 |
| LLY | 49 | 1.34% | 1.35% | 3 |
| MA | 49 | 1.16% | 1.17% | 1 |
| META | 47 | 1.99% | 1.99% | 0 |
| MSFT | 49 | 1.39% | 1.38% | 2 |
| NFLX | 49 | 1.66% | 1.66% | 0 |
| NVDA | 49 | 2.81% | 2.77% | 5 |
| ORCL | 49 | 3.33% | 3.30% | 2 |
| PEP | 49 | 1.10% | 1.10% | 0 |
| PG | 49 | 1.01% | 1.02% | 1 |
| TSLA | 49 | 2.28% | 2.28% | 0 |
| UNH | 49 | 1.74% | 1.73% | 1 |
| V | 49 | 1.13% | 1.13% | 0 |
| WMT | 49 | 1.20% | 1.20% | 1 |
| XOM | 49 | 1.20% | 1.21% | 1 |

_Research experiment, not financial advice._
