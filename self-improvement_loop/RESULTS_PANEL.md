# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (58 sessions, 1738 name-forecasts; mean daily APE gain -0.001%, CS [-0.008%, +0.006%]).

**Pending (2026-12-21):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.008%, +0.006%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.006%, +0.005%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0008 | [-0.002, +0.000] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.118% | [-0.008%, +0.244%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.119% | [-0.005%, +0.243%] | ≈ not distinguishable |

MAPE — LLM 1.65%, free baseline 1.65%, prior close 1.77%; LLM 80% interval coverage 78.65%; names moved per session 0.7. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 53 | -0.007% | [-0.025%, +0.011%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 52 | -0.002% | [-0.019%, +0.015%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 58 | 1.15% | 1.15% | 1 |
| ADBE | 58 | 1.95% | 1.95% | 0 |
| AMD | 58 | 3.89% | 3.91% | 3 |
| AMZN | 58 | 1.68% | 1.68% | 0 |
| AVGO | 58 | 2.63% | 2.63% | 5 |
| BAC | 58 | 1.08% | 1.09% | 1 |
| CAT | 58 | 2.42% | 2.40% | 1 |
| COST | 58 | 0.94% | 0.93% | 1 |
| CRM | 58 | 1.84% | 1.84% | 0 |
| CVX | 58 | 1.20% | 1.20% | 1 |
| DIS | 58 | 1.10% | 1.10% | 2 |
| GOOGL | 58 | 1.59% | 1.60% | 2 |
| HD | 58 | 1.27% | 1.28% | 1 |
| JNJ | 58 | 1.38% | 1.37% | 1 |
| JPM | 58 | 1.17% | 1.17% | 1 |
| KO | 58 | 0.84% | 0.84% | 1 |
| LLY | 58 | 1.27% | 1.28% | 3 |
| MA | 58 | 1.14% | 1.14% | 1 |
| META | 56 | 2.09% | 2.09% | 0 |
| MSFT | 58 | 1.55% | 1.54% | 2 |
| NFLX | 58 | 1.70% | 1.70% | 0 |
| NVDA | 58 | 2.96% | 2.92% | 5 |
| ORCL | 58 | 3.23% | 3.20% | 2 |
| PEP | 58 | 1.10% | 1.10% | 0 |
| PG | 58 | 0.96% | 0.96% | 1 |
| TSLA | 58 | 2.39% | 2.39% | 0 |
| UNH | 58 | 1.67% | 1.66% | 1 |
| V | 58 | 1.10% | 1.10% | 0 |
| WMT | 58 | 1.15% | 1.15% | 1 |
| XOM | 58 | 1.26% | 1.26% | 1 |

_Research experiment, not financial advice._
