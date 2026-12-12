# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (54 sessions, 1618 name-forecasts; mean daily APE gain -0.001%, CS [-0.009%, +0.006%]).

**Pending (2026-12-14):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.009%, +0.006%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.007%, +0.005%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0008 | [-0.002, +0.001] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.132% | [-0.002%, +0.265%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.133% | [+0.002%, +0.264%] | ✅ better |

MAPE — LLM 1.63%, free baseline 1.63%, prior close 1.76%; LLM 80% interval coverage 78.24%; names moved per session 0.7. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 49 | -0.007% | [-0.027%, +0.012%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 48 | -0.002% | [-0.021%, +0.016%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 54 | 1.13% | 1.12% | 1 |
| ADBE | 54 | 1.97% | 1.97% | 0 |
| AMD | 54 | 3.86% | 3.88% | 3 |
| AMZN | 54 | 1.68% | 1.68% | 0 |
| AVGO | 54 | 2.64% | 2.64% | 5 |
| BAC | 54 | 1.03% | 1.03% | 1 |
| CAT | 54 | 2.48% | 2.46% | 1 |
| COST | 54 | 0.89% | 0.89% | 1 |
| CRM | 54 | 1.86% | 1.86% | 0 |
| CVX | 54 | 1.14% | 1.15% | 1 |
| DIS | 54 | 1.07% | 1.07% | 2 |
| GOOGL | 54 | 1.53% | 1.54% | 2 |
| HD | 54 | 1.25% | 1.25% | 1 |
| JNJ | 54 | 1.42% | 1.41% | 1 |
| JPM | 54 | 1.09% | 1.09% | 1 |
| KO | 54 | 0.88% | 0.87% | 1 |
| LLY | 54 | 1.30% | 1.31% | 3 |
| MA | 54 | 1.13% | 1.13% | 1 |
| META | 52 | 2.05% | 2.05% | 0 |
| MSFT | 54 | 1.45% | 1.44% | 2 |
| NFLX | 54 | 1.67% | 1.67% | 0 |
| NVDA | 54 | 2.78% | 2.74% | 5 |
| ORCL | 54 | 3.17% | 3.14% | 2 |
| PEP | 54 | 1.07% | 1.07% | 0 |
| PG | 54 | 0.99% | 0.99% | 1 |
| TSLA | 54 | 2.35% | 2.35% | 0 |
| UNH | 54 | 1.70% | 1.69% | 1 |
| V | 54 | 1.09% | 1.09% | 0 |
| WMT | 54 | 1.14% | 1.15% | 1 |
| XOM | 54 | 1.18% | 1.19% | 1 |

_Research experiment, not financial advice._
