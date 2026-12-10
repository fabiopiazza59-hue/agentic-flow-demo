# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (52 sessions, 1558 name-forecasts; mean daily APE gain -0.001%, CS [-0.009%, +0.006%]).

**Pending (2026-12-10):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.009%, +0.006%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.007%, +0.005%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0009 | [-0.002, +0.001] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.127% | [-0.012%, +0.265%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.128% | [-0.008%, +0.264%] | ≈ not distinguishable |

MAPE — LLM 1.62%, free baseline 1.62%, prior close 1.75%; LLM 80% interval coverage 79.26%; names moved per session 0.7. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 47 | -0.008% | [-0.028%, +0.013%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 46 | -0.002% | [-0.022%, +0.017%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 52 | 1.11% | 1.11% | 1 |
| ADBE | 52 | 1.93% | 1.93% | 0 |
| AMD | 52 | 3.88% | 3.90% | 3 |
| AMZN | 52 | 1.69% | 1.69% | 0 |
| AVGO | 52 | 2.59% | 2.59% | 5 |
| BAC | 52 | 1.02% | 1.03% | 1 |
| CAT | 52 | 2.40% | 2.39% | 1 |
| COST | 52 | 0.88% | 0.88% | 1 |
| CRM | 52 | 1.84% | 1.84% | 0 |
| CVX | 52 | 1.10% | 1.11% | 1 |
| DIS | 52 | 1.10% | 1.10% | 2 |
| GOOGL | 52 | 1.52% | 1.53% | 2 |
| HD | 52 | 1.26% | 1.27% | 1 |
| JNJ | 52 | 1.40% | 1.39% | 1 |
| JPM | 52 | 1.08% | 1.07% | 1 |
| KO | 52 | 0.87% | 0.86% | 1 |
| LLY | 52 | 1.29% | 1.30% | 3 |
| MA | 52 | 1.13% | 1.13% | 1 |
| META | 50 | 1.99% | 1.99% | 0 |
| MSFT | 52 | 1.45% | 1.44% | 2 |
| NFLX | 52 | 1.64% | 1.64% | 0 |
| NVDA | 52 | 2.77% | 2.73% | 5 |
| ORCL | 52 | 3.24% | 3.21% | 2 |
| PEP | 52 | 1.07% | 1.07% | 0 |
| PG | 52 | 0.98% | 0.98% | 1 |
| TSLA | 52 | 2.41% | 2.41% | 0 |
| UNH | 52 | 1.68% | 1.67% | 1 |
| V | 52 | 1.10% | 1.10% | 0 |
| WMT | 52 | 1.16% | 1.17% | 1 |
| XOM | 52 | 1.15% | 1.16% | 1 |

_Research experiment, not financial advice._
