# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (53 sessions, 1588 name-forecasts; mean daily APE gain -0.001%, CS [-0.009%, +0.006%]).

**Pending (2026-12-11):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.009%, +0.006%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.007%, +0.005%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0008 | [-0.002, +0.001] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.130% | [-0.006%, +0.266%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.131% | [-0.002%, +0.265%] | ≈ not distinguishable |

MAPE — LLM 1.64%, free baseline 1.63%, prior close 1.77%; LLM 80% interval coverage 78.15%; names moved per session 0.7. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 48 | -0.008% | [-0.028%, +0.012%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 47 | -0.002% | [-0.021%, +0.017%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 53 | 1.13% | 1.13% | 1 |
| ADBE | 53 | 1.96% | 1.96% | 0 |
| AMD | 53 | 3.90% | 3.92% | 3 |
| AMZN | 53 | 1.69% | 1.69% | 0 |
| AVGO | 53 | 2.55% | 2.56% | 5 |
| BAC | 53 | 1.04% | 1.05% | 1 |
| CAT | 53 | 2.52% | 2.50% | 1 |
| COST | 53 | 0.89% | 0.89% | 1 |
| CRM | 53 | 1.85% | 1.85% | 0 |
| CVX | 53 | 1.11% | 1.11% | 1 |
| DIS | 53 | 1.08% | 1.08% | 2 |
| GOOGL | 53 | 1.55% | 1.56% | 2 |
| HD | 53 | 1.27% | 1.27% | 1 |
| JNJ | 53 | 1.44% | 1.43% | 1 |
| JPM | 53 | 1.11% | 1.11% | 1 |
| KO | 53 | 0.87% | 0.86% | 1 |
| LLY | 53 | 1.32% | 1.33% | 3 |
| MA | 53 | 1.15% | 1.15% | 1 |
| META | 51 | 1.96% | 1.96% | 0 |
| MSFT | 53 | 1.47% | 1.47% | 2 |
| NFLX | 53 | 1.62% | 1.62% | 0 |
| NVDA | 53 | 2.82% | 2.78% | 5 |
| ORCL | 53 | 3.22% | 3.19% | 2 |
| PEP | 53 | 1.08% | 1.08% | 0 |
| PG | 53 | 0.99% | 0.99% | 1 |
| TSLA | 53 | 2.38% | 2.38% | 0 |
| UNH | 53 | 1.71% | 1.70% | 1 |
| V | 53 | 1.11% | 1.11% | 0 |
| WMT | 53 | 1.16% | 1.16% | 1 |
| XOM | 53 | 1.15% | 1.16% | 1 |

_Research experiment, not financial advice._
