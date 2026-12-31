# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (64 sessions, 1918 name-forecasts; mean daily APE gain -0.001%, CS [-0.007%, +0.005%]).

**Pending (2026-12-31):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.007%, +0.005%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.006%, +0.004%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0007 | [-0.002, +0.000] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.112% | [-0.002%, +0.226%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.113% | [+0.001%, +0.226%] | ✅ better |

MAPE — LLM 1.59%, free baseline 1.59%, prior close 1.70%; LLM 80% interval coverage 78.93%; names moved per session 0.6. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 59 | -0.006% | [-0.022%, +0.010%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 58 | -0.002% | [-0.017%, +0.013%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 64 | 1.10% | 1.10% | 1 |
| ADBE | 64 | 1.89% | 1.89% | 0 |
| AMD | 64 | 3.69% | 3.71% | 3 |
| AMZN | 64 | 1.59% | 1.59% | 0 |
| AVGO | 64 | 2.52% | 2.52% | 5 |
| BAC | 64 | 1.04% | 1.05% | 1 |
| CAT | 64 | 2.27% | 2.26% | 1 |
| COST | 64 | 0.90% | 0.90% | 1 |
| CRM | 64 | 1.77% | 1.77% | 0 |
| CVX | 64 | 1.21% | 1.21% | 1 |
| DIS | 64 | 1.06% | 1.06% | 2 |
| GOOGL | 64 | 1.55% | 1.56% | 2 |
| HD | 64 | 1.23% | 1.23% | 1 |
| JNJ | 64 | 1.28% | 1.27% | 1 |
| JPM | 64 | 1.10% | 1.10% | 1 |
| KO | 64 | 0.81% | 0.81% | 1 |
| LLY | 64 | 1.20% | 1.21% | 3 |
| MA | 64 | 1.12% | 1.13% | 1 |
| META | 62 | 2.00% | 2.00% | 0 |
| MSFT | 64 | 1.45% | 1.45% | 2 |
| NFLX | 64 | 1.68% | 1.68% | 0 |
| NVDA | 64 | 2.84% | 2.81% | 5 |
| ORCL | 64 | 3.07% | 3.04% | 2 |
| PEP | 64 | 1.11% | 1.11% | 0 |
| PG | 64 | 0.92% | 0.93% | 1 |
| TSLA | 64 | 2.22% | 2.22% | 0 |
| UNH | 64 | 1.60% | 1.59% | 1 |
| V | 64 | 1.06% | 1.06% | 0 |
| WMT | 64 | 1.09% | 1.10% | 1 |
| XOM | 64 | 1.24% | 1.24% | 1 |

_Research experiment, not financial advice._
