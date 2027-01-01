# 📊 Panel — does an LLM add value over the pre-open price?

_30 US large caps a session. Every name's free baseline is its latest pre-open trade (the anchor); the LLM may move it by at most ±0.5σ. Verdicts average each metric over the names of a session and read an anytime-valid 95% confidence sequence on that daily series, so they stay valid although this page is regenerated daily. Pre-open forecasts only. Design: [spec/panel.md](spec/panel.md)._

## Verdict
❌ **No edge yet** — the LLM's gain over the free baseline is not distinguishable from noise (65 sessions, 1948 name-forecasts; mean daily APE gain -0.001%, CS [-0.007%, +0.005%]).

**Pending (2027-01-04):** 30 names, 30 anchored on a live pre-open trade, the LLM moved 0 off their anchor.

| Daily metric (mean over names) | Mean | 95% CS | Verdict |
|---|---|---|---|
| APE gain: LLM vs free baseline | -0.001% | [-0.007%, +0.005%] | ≈ not distinguishable |
| CRPS gain: LLM vs free baseline | -0.001% | [-0.005%, +0.004%] | ≈ not distinguishable |
| Rank IC (adjustment vs realized move off the anchor) | -0.019 | [-0.239, +0.200] | ≈ not distinguishable |
| Direction (Brier of P(up)) vs free baseline | -0.0007 | [-0.002, +0.000] | ≈ not distinguishable |
| APE gain: LLM vs prior close | 0.112% | [-0.000%, +0.224%] | ≈ not distinguishable |
| APE gain: anchor vs prior close (the free information itself) | 0.113% | [+0.002%, +0.223%] | ✅ better |

MAPE — LLM 1.58%, free baseline 1.57%, prior close 1.69%; LLM 80% interval coverage 78.80%; names moved per session 0.6. LLM is **on**.

## Prompt evolution — shadow challengers, promoted only on proof

_Challenger prompts run on the same snapshot without shipping. One replaces the champion only when an anytime-valid CS on the session-averaged APE gain excludes zero; the k-th challenger ever created is tested at α/(k(k+1)), so the chance of ever promoting a prompt that is not better stays below α. The fixed output contract and the ±σ clamp live in code; every prompt is in `learnings/prompt_variants.json`._

| Variant | Status | Parent | Sessions | Gain vs champion | CS (α_k) | Note |
|---|---|---|---|---|---|---|
| p0 | champion | — | — | — | — | seed: the hand-written panel prompt |
| p1 | retired | p0 | 60 | -0.006% | [-0.022%, +0.010%] (α=0.0250) | undecided after max sessions |
| p2 | challenger | p0 | 59 | -0.002% | [-0.017%, +0.013%] (α=0.0083) | The champion moved almost nothing (2.2% of names) and realized moves were overwhelmingly opposite the overnight gap, so  |

## Per name (pre-open forecasts)

| Name | Sessions | LLM MAPE | Free-baseline MAPE | Days moved |
|---|---|---|---|---|
| AAPL | 65 | 1.10% | 1.10% | 1 |
| ADBE | 65 | 1.87% | 1.87% | 0 |
| AMD | 65 | 3.65% | 3.67% | 3 |
| AMZN | 65 | 1.57% | 1.57% | 0 |
| AVGO | 65 | 2.50% | 2.51% | 5 |
| BAC | 65 | 1.03% | 1.04% | 1 |
| CAT | 65 | 2.25% | 2.24% | 1 |
| COST | 65 | 0.89% | 0.89% | 1 |
| CRM | 65 | 1.74% | 1.74% | 0 |
| CVX | 65 | 1.21% | 1.21% | 1 |
| DIS | 65 | 1.06% | 1.06% | 2 |
| GOOGL | 65 | 1.53% | 1.54% | 2 |
| HD | 65 | 1.23% | 1.23% | 1 |
| JNJ | 65 | 1.27% | 1.26% | 1 |
| JPM | 65 | 1.10% | 1.10% | 1 |
| KO | 65 | 0.82% | 0.81% | 1 |
| LLY | 65 | 1.20% | 1.21% | 3 |
| MA | 65 | 1.14% | 1.14% | 1 |
| META | 63 | 1.98% | 1.98% | 0 |
| MSFT | 65 | 1.45% | 1.44% | 2 |
| NFLX | 65 | 1.66% | 1.66% | 0 |
| NVDA | 65 | 2.81% | 2.78% | 5 |
| ORCL | 65 | 3.05% | 3.02% | 2 |
| PEP | 65 | 1.10% | 1.10% | 0 |
| PG | 65 | 0.92% | 0.93% | 1 |
| TSLA | 65 | 2.19% | 2.19% | 0 |
| UNH | 65 | 1.58% | 1.57% | 1 |
| V | 65 | 1.08% | 1.08% | 0 |
| WMT | 65 | 1.08% | 1.08% | 1 |
| XOM | 65 | 1.23% | 1.24% | 1 |

_Research experiment, not financial advice._
