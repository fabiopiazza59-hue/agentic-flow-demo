# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (45 sessions, 1348 name-forecasts; mean daily APE gain -0.002%, CS [-0.011%, +0.008%]).

**Pending (2026-12-01):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.002% | [-0.011%, +0.008%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.008%, +0.006%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.001 | [-0.003, +0.001] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.106% | [-0.039%, +0.252%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.108% | [-0.035%, +0.251%] | ≈ not distinguishable |

MAPE — LLM 1.68%, free baseline 1.68%, prior close 1.79%; LLM 80% interval coverage 78.78%; names moved per session 0.8. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | challenger | p0 | 40 | -0.009% | [-0.033%, +0.015%] (α=0.0250) | The failure cases show positive overnight gaps systematically followed by negative realized moves off the anchor (and vi |
| p2 | challenger | p0 | 39 | -0.003% | [-0.026%, +0.021%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 45 | 1.17% | 1.16% | 1 |
| ADBE | 45 | 1.97% | 1.97% | 0 |
| AMD | 45 | 3.82% | 3.85% | 3 |
| AMZN | 45 | 1.85% | 1.85% | 0 |
| AVGO | 45 | 2.69% | 2.69% | 5 |
| BAC | 45 | 1.09% | 1.10% | 1 |
| CAT | 45 | 2.54% | 2.52% | 1 |
| COST | 45 | 0.93% | 0.93% | 1 |
| CRM | 45 | 1.84% | 1.84% | 0 |
| CVX | 45 | 1.23% | 1.24% | 1 |
| DIS | 45 | 1.16% | 1.15% | 2 |
| GOOGL | 45 | 1.53% | 1.54% | 2 |
| HD | 45 | 1.37% | 1.37% | 1 |
| JNJ | 45 | 1.47% | 1.46% | 1 |
| JPM | 45 | 1.12% | 1.12% | 1 |
| KO | 45 | 0.89% | 0.88% | 1 |
| LLY | 45 | 1.37% | 1.38% | 3 |
| MA | 45 | 1.21% | 1.21% | 1 |
| META | 43 | 2.09% | 2.09% | 0 |
| MSFT | 45 | 1.42% | 1.41% | 2 |
| NFLX | 45 | 1.65% | 1.65% | 0 |
| NVDA | 45 | 2.89% | 2.84% | 5 |
| ORCL | 45 | 3.41% | 3.37% | 2 |
| PEP | 45 | 1.13% | 1.13% | 0 |
| PG | 45 | 1.05% | 1.06% | 1 |
| TSLA | 45 | 2.34% | 2.34% | 0 |
| UNH | 45 | 1.79% | 1.78% | 1 |
| V | 45 | 1.13% | 1.13% | 0 |
| WMT | 45 | 1.19% | 1.19% | 1 |
| XOM | 45 | 1.25% | 1.26% | 1 |

_Research experiment, not financial advice._
