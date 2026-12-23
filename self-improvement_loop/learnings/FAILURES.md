# Failure Log — AMZN Close Predictor

Every missed prediction (>1% error), newest at the bottom. Reread before each shot.

## 2026-06-12 — FAIL (APE 2.01%)
- Predicted 243.35 vs actual 238.55 (prior 241.51); dir hit: False; beat baseline: False; closest analyst: momentum.
- **What went wrong:** wrong direction; final blend 243.35 missed by 2.01%.
- **Likely culprit:** analyst `contrarian` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `contrarian` under today's conditions and lean on `momentum`.

## 2026-06-15 — FAIL (APE 3.40%)
- Predicted 237.65 vs actual 246.02 (prior 238.55); dir hit: False; beat baseline: False; closest analyst: news.
**What went wrong:** We blended toward continuation-down (momentum/macro at 0.60 combined) when every structural signal screamed exhaustion: RSI 26.76, ~7% below SMA20, -10.7% over 20d. Oversold extremes don't continue linearly — they snap back, and a U.S.-Iran peace deal lifting Nasdaq futures ~2% was the exact catalyst news flagged. **Root cause:** the meta-weights rewarded trend-following analysts in a regime where trend-following is structurally wrong (deep oversold + exogenous positive catalyst), and news — despite the best track record (MAPE 1.06%, weight_hint 0.31) — was under-weighted at 0.12. We trusted recency-of-trend over signal-of-reversal. **One change:** add a regime gate — when RSI < 30 and a fresh market-moving catalyst is detected, cut momentum+macro weight in half and floor news+contrarian at the blend majority. Had we done so here, the blend lands near 242-244, halving the error and catching direction.

## 2026-06-17 — FAIL (APE 3.73%)
- Predicted 246.35 vs actual 237.5 (prior 246.0); dir hit: False; beat baseline: False; closest analyst: technical.
- **What went wrong:** wrong direction; final blend 246.35 missed by 3.73%.
- **Likely culprit:** analyst `contrarian` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `contrarian` under today's conditions and lean on `technical`.

## 2026-06-18 — FAIL (APE 2.66%)
- Predicted 237.9 vs actual 244.39 (prior 237.5); dir hit: True; beat baseline: True; closest analyst: contrarian.
- **What went wrong:** right direction, magnitude off; final blend 237.9 missed by 2.66%.
- **Likely culprit:** analyst `macro` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `macro` under today's conditions and lean on `contrarian`.

## 2026-06-22 — FAIL (APE 5.08%)
- Predicted 244.62 vs actual 232.79 (prior 244.39); dir hit: False; beat baseline: False; closest analyst: news.
**What went wrong:** The blend predicted flat (+0.09%) against a -4.75% drop — wrong direction and far too small in magnitude. Contrarian, macro, and momentum all bet on an RSI-31 oversold bounce and collectively held the blend near prior close. **Root cause:** mistaking a deep-downtrend extension for a mean-reversion setup; 'oversold' was treated as a buy signal when the stock was in sustained decline below both SMA20 and SMA50 amid an active Nasdaq selloff. The only analyst reading the tape correctly (news, down) was under-weighted relative to its strong 0.0198 MAPE track record. **One change to try:** Add a regime gate — when price is >3% below SMA20 and a sector-selloff catalyst is live, cap the combined weight of contrarian+macro and shift it to the news analyst, whose lower MAPE and directional reads have been the desk's best signal.

## 2026-06-25 — FAIL (APE 3.56%)
- Predicted 235.1 vs actual 227.01 (prior 234.27); dir hit: False; beat baseline: False; closest analyst: momentum.
**What went wrong:** We predicted +0.35% into a -3.1% drop — wrong direction and magnitude, 8 points off. **Root cause:** News (0.34 weight) sold an unrealized Nasdaq-futures beta bounce while dismissing its own hot-PCE warning, and contrarian+macro piled on a mean-reversion bounce that never came against a strongly confirmed downtrend; the two correct down-callers (momentum, technical) were collectively underweighted at 0.38. The blend bought a one-day catalyst narrative over weeks of price evidence. **The one change:** In confirmed downtrends (ret_20d < -8%, below all SMAs), require news-driven bullish reversals to clear a higher confidence bar and structurally cap their combined weight below trend-following analysts — don't let a futures-pop story override a falling knife.

## 2026-06-26 — FAIL (APE 3.18%)
- Predicted 225.3 vs actual 232.69 (prior 227.01); dir hit: False; beat baseline: False; closest analyst: contrarian.
## What Went Wrong

We predicted 225.3 vs actual 232.69 (3.18% APE, missed baseline too). The miss was both directional and magnitude: four of five analysts called 'down' into a deeply oversold tape, and the meta-judge rewarded that consensus by piling weight onto news (0.32) and momentum (0.24). The contrarian analyst nailed it at 231.5 but carried only 0.10 weight.

**Root cause**: regime misclassification. With RSI at 29.55 and price ~7.75% below SMA20, the setup was a classic exhaustion/mean-reversion zone, but our weighting treated it as trend-continuation. The bearish analysts kept citing the SAME inputs (RSI oversold, no gap, -16.5% over 20d) and reached opposite conclusions — a sign of narrative anchoring rather than independent signal.

**One change to try**: implement a hard regime gate — when RSI < 30, force minimum 0.30 weight on the contrarian analyst and cap combined momentum+news weight at 0.40. Backtest whether this flips the directional hit rate on oversold days.

## 2026-06-29 — FAIL (APE 3.26%)
- Predicted 232.3 vs actual 240.14 (prior 232.69); dir hit: False; beat baseline: False; closest analyst: news.
**What went wrong:** Four of five analysts anchored on a downtrend (RSI 39, price below SMA20/50) and clustered at 230–234, but those signals were backward-looking and already reflected in price; AMZN gapped up and closed +3.2%. The blend missed both direction and magnitude by ~7.8 points.

**Root cause:** The news analyst was *reporting realized intraday tape* (+3.8% live) — effectively ground truth — yet was capped at 0.20 weight while technical/momentum/macro opinion dominated at 0.59. We systematically discount the only analyst observing actual same-day price action, despite it leading every scorecard metric.

**One change to try:** When news cites a confirmed gap + intraday percentage move, anchor the prediction to its estimate (weight floor 0.40) and demote pure-technical bearishness; back-test whether this would have flipped this and similar gap-day misses.

## 2026-06-30 — FAIL (APE 1.05%)
- Predicted 240.85 vs actual 238.34 (prior 240.14); dir hit: False; beat baseline: False; closest analyst: technical.
- **What went wrong:** wrong direction; final blend 240.85 missed by 1.05%.
- **Likely culprit:** analyst `news` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `news` under today's conditions and lean on `technical`.

## 2026-07-01 — FAIL (APE 1.47%)
- Predicted 238.15 vs actual 241.7 (prior 238.34); dir hit: False; beat baseline: False; closest analyst: news.
- **What went wrong:** wrong direction; final blend 238.15 missed by 1.47%.
- **Likely culprit:** analyst `macro` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `macro` under today's conditions and lean on `news`.

## 2026-07-08 — FAIL (APE 1.04%)
- Predicted 246.15 vs actual 243.62 (prior 245.98); dir hit: False; beat baseline: False; closest analyst: news.
**What went wrong:** Directional miss — we predicted a modest up-drift into a broad risk-off day. Momentum and macro both parroted the same 'positive 5d trend, RSI ~50, continuation' rationale and together held 0.42 weight, anchoring the blend near flat. **Root cause:** The meta-judge weighted on backward-looking scorecard MAPE and momentum's raw hit count, ignoring that news had the highest hit_rate (0.33) AND a specific, dated catalyst the others literally could not see (they were re-reading yesterday's SMAs). Four of five analysts recycled identical technical priors, creating false consensus. **One change:** Add a catalyst-override rule — if the news analyst cites a quantified same-session macro shock (futures/oil move) with conf ≥0.6, dynamically boost its weight to ≥0.35 and haircut pure trend-continuation analysts by half; that single reallocation moves the blend from 246.15 toward ~244.3, flipping direction and beating baseline.

## 2026-07-09 — FAIL (APE 1.28%)
- Predicted 243.87 vs actual 247.04 (prior 243.62); dir hit: True; beat baseline: True; closest analyst: news.
- **What went wrong:** right direction, magnitude off; final blend 243.87 missed by 1.28%.
- **Likely culprit:** analyst `contrarian` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `contrarian` under today's conditions and lean on `news`.

## 2026-07-13 — FAIL (APE 1.40%)
- Predicted 243.85 vs actual 247.31 (prior 245.34); dir hit: False; beat baseline: False; closest analyst: macro.
**What went wrong:** Consensus-down blend (4/5 analysts) missed a +0.8% rally by 1.4%; baseline (prior close) beat us. **Root cause:** News, at 40% weight, anchored on an Iran-Hormuz 'futures down 1.2%' narrative that was either unconfirmed or already discounted — no analyst verified the premarket gap actually persisted, yet everyone repeated 'no gap cushion' while still predicting decline. The one contrarian-to-the-group voice (macro, up) was buried at 7% despite being the only correct direction. **The one change:** Require news-driven directional calls to be corroborated by an actual confirmed premarket gap in AMZN itself; if the cited move is index-level and unconfirmed, halve news weight and let momentum's positive 5d/20d trend set the directional lean.

## 2026-07-15 — FAIL (APE 2.98%)
- Predicted 247.35 vs actual 254.96 (prior 247.49); dir hit: False; beat baseline: False; closest analyst: macro.
**What went wrong:** The blend was directionally wrong AND magnitude-timid — all five analysts predicted within 245.8–248.75 while price closed at 254.96, a >3% up move nobody sized. News and technical (jointly 48% weight) both said 'down' off an RSI-overbought / below-SMA50 thesis. **Root cause:** groupthink on the SMA-50 resistance level (~253) as a hard ceiling; the desk repeatedly read RSI 66.89 as mean-reversion pressure when momentum (positive 5d/20d, above SMA5/20) was actually confirming a breakout. The macro analyst was the only one directionally right yet carried minimum weight. **One change to try:** when the bullish/directionally-correct analyst is momentum or macro but sits at min weight, and price is pressing a well-flagged resistance with positive multi-day returns, add an explicit breakout scenario that lets the prediction exceed the resistance level rather than pinning to it.

## 2026-07-16 — FAIL (APE 1.60%)
- Predicted 253.9 vs actual 249.89 (prior 254.96); dir hit: True; beat baseline: True; closest analyst: contrarian.
**What went wrong:** Directionally correct but magnitude-short by 4pts — the reversion was ~2% and the whole panel underestimated it, with momentum/macro (both 255.80, 0.32 combined weight) pinning the blend near prior close. **Root cause:** Two analysts anchored to 'strong close yesterday = continuation' despite every technical signal (RSI 72, +5.6% over SMA20, red Nasdaq futures) screaming stretched-and-selling; the meta-weights gave momentum+macro too much voice in a textbook mean-reversion regime, and even contrarian under-sized the move. **One change to try:** In confirmed overbought-reversion setups (RSI>70 + extended + negative futures), down-weight momentum/macro to near-zero and shift the blend toward min(analyst estimates) minus a reversion-overshoot buffer of ~0.5-1%.

## 2026-07-20 — FAIL (APE 1.24%)
- Predicted 246.9 vs actual 249.99 (prior 247.23); dir hit: False; beat baseline: False; closest analyst: news.
**What went wrong:** The blend was directionally wrong (predicted −0.13%, actual +1.12%), and it lost to the naive baseline. **Root cause:** correlated-analyst herding — technical, momentum, macro, and contrarian all recycled the same 'overbought fade below SMAs' story and held 72% of weight, so the ensemble had no real diversity. The single independent view (news, citing +1% Nasdaq futures on Iran diplomacy and pre-earnings drift) nailed both direction and level but was structurally outvoted. The desk mistook consensus for confidence when it was actually redundancy. **The one change:** detect thesis-collinearity across analysts (e.g., cluster by rationale keywords/direction) and down-weight clusters so any single-source cluster caps at ~40% combined — this would have lifted news' effective weight and pulled the prediction toward 248+, likely beating baseline and hitting direction.

## 2026-07-21 — FAIL (APE 1.45%)
- Predicted 251.15 vs actual 247.55 (prior 249.99); dir hit: False; beat baseline: False; closest analyst: contrarian.
- **What went wrong:** wrong direction; final blend 251.15 missed by 1.45%.
- **Likely culprit:** analyst `news` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `news` under today's conditions and lean on `contrarian`.

## 2026-07-22 — FAIL (APE 1.12%)
- Predicted 247.59 vs actual 244.85 (prior 247.55); dir hit: False; beat baseline: False; closest analyst: news.
## What went wrong
Three analysts (technical 248.47, macro 248.80, momentum 248.10) all leaned on the same stale 'consolidation, mild drift up' read and collectively pulled the blend to a near-flat 247.59, while the actual close fell 1.09% to 244.85. News (245.60) and contrarian (246.80) both nailed the down direction and were far closer, but their votes were diluted.

**Root cause**: the blend treated a live macro catalyst (Nasdaq futures -0.6%, oil surge, rate-hike odds) as equal to three variations of the same 'range-bound' technical thesis — effectively triple-counting a correlated bullish view and burying the one analyst reading the actual news tape.

**One change to try**: when news flags a concrete same-day risk-off catalyst and disagrees with a cluster of correlated technical/momentum/macro bulls, cap the correlated-bull contribution and shift weight toward news (its scorecard already leads on hit_rate and mape). Test: would news-weighted blend have passed here? Yes (~0.30% ape).

## 2026-07-23 — FAIL (APE 4.21%)
- Predicted 243.5 vs actual 233.66 (prior 244.85); dir hit: True; beat baseline: True; closest analyst: news.
**What went wrong:** Directional call was correct but the desk anchored to prior-close support (241-244) and got the magnitude wrong by ~$8. All five analysts clustered tightly, giving false consensus confidence; the news analyst had the right story (stacked bearish catalysts, live down print) but still under-shot because it treated its mid-session ~$241.62 as a floor rather than a midpoint of an accelerating decline. **Root cause:** systematic support-anchoring — analysts assumed the 242-244 zone would hold, but in a multi-catalyst risk-off tape support gives way and selling accelerates into the close. **The one change:** when news flags 2+ compounding negative catalysts on a confirmed-down session, apply a downside-skew multiplier that projects continued intraday velocity past nearby support instead of parking the estimate at it — test by extrapolating the last-hour rate of change rather than clamping to the prior close.

## 2026-07-24 — FAIL (APE 1.20%)
- Predicted 234.9 vs actual 232.11 (prior 233.66); dir hit: False; beat baseline: False; closest analyst: momentum.
**What went wrong:** Meta-judge over-weighted news (0.42) and technical (0.28) on a mean-reversion 'bounce off 233 support' story, producing a +1.24 up-call while the stock closed -1.55 down — a clean directional miss that also lost to baseline. **Root cause:** The news analyst leaned on a soft premarket '+0.5%' signal to override a strong, confirmed downtrend (1d -4.57%, 5d -6.5%, below all SMAs, distribution volume). Two analysts (momentum, macro) correctly read continuation but held only 15% combined weight. The desk systematically underweights momentum despite its 231.5 call being closest to the 232.11 actual. **The one change:** In confirmed downtrends (price below 5/20/50 SMA + negative 5d return), demote premarket-gap-based bull cases to tiebreaker status and floor momentum weight at 0.25 — the trend was the signal, and we faded it.

## 2026-07-29 — FAIL (APE 1.72%)
- Predicted 230.55 vs actual 226.65 (prior 230.86); dir hit: True; beat baseline: True; closest analyst: macro.
**What went wrong:** Directionally right but magnitude-short — we predicted a −0.13% drift when AMZN fell −1.82%. The blend was pulled up by news (+0.85%) and contrarian (+0.71%) betting on a pre-earnings oversold bounce that failed to materialize; together they held 40% weight against a unanimous bearish trend. **Root cause:** Over-weighting mean-reversion (news/contrarian, both hit-rates ~15-30% and MAPE ~1.5-1.6%) on the eve of an earnings print, when pre-earnings positioning drifted the stock DOWN not up, and under-weighting macro (228.50) which best captured the ongoing 4-day decline. RSI 35 was treated as a bounce trigger but a stock can stay oversold and keep falling into a catalyst. **One change:** On earnings-eve sessions with a confirmed downtrend, demote the contrarian/news bounce thesis and let the trend cluster (macro/technical/momentum) set the magnitude — target closer to the most-bearish analyst, not the prior close.

## 2026-07-30 — FAIL (APE 3.89%)
- Predicted 226.35 vs actual 235.5 (prior 226.65); dir hit: False; beat baseline: False; closest analyst: macro.
## Failure reflection
**What went wrong:** We shipped a near-flat 226.35 into a +3.9% rally, missing both direction and magnitude. Momentum (0.34 weight) was the only bearish voice and it dominated the blend, overriding four analysts who correctly called 'up' off a 27.4 RSI and -7.4% 5-day slide.
**Root cause:** The meta-judge over-trusted trailing-trend momentum at a statistical extreme — exactly where trend-continuation is weakest. Momentum's scorecard (23% hit, 0.017 MAPE) didn't justify its 0.34 weight, and the oversold mean-reversion signal was structurally underweighted. Even the bulls capped upside at +1.2%, so the desk never had a path to +3.9%.
**One change to try:** Add a regime override — when RSI < 30 and price > 6% below SMA20, force momentum weight down to ≤0.15 and raise contrarian/macro; test whether this recovers directional hits on oversold-bounce days without hurting trending days.

## 2026-07-31 — FAIL (APE 13.21%)
- Predicted 235.7 vs actual 271.5799865722656 (prior 235.5); dir hit: True; beat baseline: True; closest analyst: news.
## What Went Wrong

**Direction correct, magnitude catastrophically short.** We predicted +0.2 into a +36 move. The single analyst who correctly read the day — news, citing an ~11% earnings gap to ~$263 with 0.78 confidence — was buried at 0.12 weight, while momentum (0.28) and technical (0.27) dominated the blend with pre-gap chart levels (SMA5=231, RSI=40) that the earnings report had already invalidated.

**Root cause:** The meta-judge applied normal-regime weighting to an earnings-day regime. It rewarded low-MAPE chart analysts whose signals are structurally useless the morning after a blowout print, and discounted the one analyst pricing the actual overnight news.

**The one change:** Add an earnings-gap regime detector — when news flags a >5% premarket gap at high confidence, hard-floor news weight to 0.6+ and cap momentum/technical to 0.1 each. This one fix likely turns 13.2% APE into ~3%.

## 2026-08-04 — FAIL (APE 2.26%)
- Predicted 283.69 vs actual 277.42 (prior 284.02); dir hit: True; beat baseline: True; closest analyst: contrarian.
## What went wrong
The desk got direction right (down) but massively under-shot magnitude: predicted -0.12%, actual -2.32%. The blend was diluted by momentum's contrarian +284.5 up-call carrying 0.24 weight — the second-highest — despite four analysts unanimously flagging exhaustion at a 252-week high after a +22% surge with a $4.07B Bezos insider-sale overhang.

**Root cause:** the ensemble averaged toward the prior close instead of respecting a strong consensus overextension signal; momentum's low-conviction (0.45) up-call should never have offset four down-calls, two of which (news, contrarian) targeted 279-280 — much closer to the 277.42 outcome.

**One change to try:** when analysts show ≥80% directional agreement backed by a concrete supply catalyst, drop the dissenting analyst's weight to near-zero and anchor the blend to the median of the agreeing down-targets (~280.1), not the confidence-weighted mean.

## 2026-08-05 — FAIL (APE 1.34%)
- Predicted 276.3 vs actual 272.65 (prior 277.42); dir hit: True; beat baseline: True; closest analyst: contrarian.
- **What went wrong:** right direction, magnitude off; final blend 276.3 missed by 1.34%.
- **Likely culprit:** analyst `news` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `news` under today's conditions and lean on `contrarian`.

## 2026-08-10 — FAIL (APE 1.37%)
- Predicted 274.29 vs actual 278.09 (prior 274.48); dir hit: False; beat baseline: False; closest analyst: news.
**What went wrong:** Directional AND magnitude fail — blend said flat-to-down (274.29) vs actual +1.31% (278.09), missing baseline too. The bearish cluster (contrarian/macro/technical/momentum all ≤273.8) dragged the blend below prior close, when the correct read was a bull-flag breakout above the 272-278 chop. **Root cause:** every analyst anchored to the same 'RSI 62.93 + extended above SMA20' mean-reversion thesis; news correctly saw upside catalysts (Zoox launch, positive futures) but capped itself at SMA-5 276.17 despite noting price already tagged 278.31. **One change:** when analyst directions are ≥80% one-sided on pure technical-extension logic (no fresh catalyst), cap the crowd's weight and let the single catalyst-driven (news) analyst set the directional sign, then extend its target past the noted intraday high rather than anchoring to SMA-5.

## 2026-08-11 — FAIL (APE 2.16%)
- Predicted 278.15 vs actual 272.27 (prior 278.09); dir hit: False; beat baseline: False; closest analyst: contrarian.
**What went wrong:** The blend was flat (278.15) on a day AMZN fell to 272.27. News (0.34) and momentum (0.26) both called 'up' on trend/post-earnings momentum and dominated, drowning out contrarian and technical which correctly called 'down' from an overextended RSI 66 / +10% above SMA20 setup. **Root cause:** Meta-judge over-trusted news despite its rationale being anchored to a stale intraday +1.6% quote ('trading at 278.85') that had no forward information — a lookahead-flavored anchor, not a catalyst. Momentum reward for a strongly-stretched name ignored that stretch is precisely the mean-reversion risk the contrarian flagged. **The one change:** When RSI>65 AND price >8% above SMA20, down-weight momentum and news by half and let contrarian/technical drive; test this gate on the next 10 extended-stretch days.

## 2026-08-12 — FAIL (APE 1.77%)
- Predicted 272.01 vs actual 267.28 (prior 272.27); dir hit: True; beat baseline: True; closest analyst: contrarian.
**What went wrong:** Unanimous down-call was right on sign but the blend (-0.10%) captured a fraction of the actual -1.83% drop. The panel clustered in a 2-point band anchored to a '270-271 support' that failed to hold, and the meta-blend averaged toward prior-close.

**Root cause:** Consensus support-level anchoring in a 4%-vol regime — analysts named the same floor as a target rather than a level that could break, so magnitude was systematically compressed toward zero.

**One change to try:** When direction is unanimous, override the blend to at least 0.5x the trailing realized-vol move in that direction rather than snapping to the nearest cited support; test whether magnitude-scaling on high-conviction consensus days reduces MAPE without hurting the (already correct) hit rate.

## 2026-08-19 — FAIL (APE 2.89%)
- Predicted 258.15 vs actual 265.84 (prior 259.45); dir hit: False; beat baseline: False; closest analyst: macro.
**What went wrong:** The blend was directionally and magnitudinally wrong — predicted -0.5%, actual +2.46%. Bearish herding (4/5 analysts within 258±0.7) drowned out the lone correct up-call from macro, which had the right thesis (oversold snapback) but was penalized to 7% weight for its poor historical record.

**Root cause:** A -4.7% 5-day decline was treated as trend-continuation evidence by momentum/technical/contrarian/news alike, when it was actually setting up an oversold bounce that overshot. The desk had no mechanism to detect that unanimous bearishness itself was the contrarian tell.

**One change to try:** Add a 'consensus-crowding' override — when analyst predictions cluster within 1% AND the setup is a multi-day oversold decline, cap the consensus direction's weight and boost the dissenting mean-reversion analyst, testing whether crowded bearish agreement systematically precedes reversals.

## 2026-08-20 — FAIL (APE 2.23%)
- Predicted 265.91 vs actual 260.11 (prior 265.84); dir hit: False; beat baseline: False; closest analyst: contrarian.
**What went wrong:** We predicted +0.07pt (flat) into a -2.16% drop — both direction and magnitude wrong. The blend was dragged bullish by news+macro+momentum (62% weight, all up), while the two down-calls (contrarian, technical) that correctly read mean-reversion were under-weighted at 38%.

**Root cause:** The +6.39pt prior-session bounce was mistaken for durable momentum when it was a corrective bounce inside a downtrend (5d return negative, extended vs SMAs, RSI 66.6). News catalysts (Rosenblatt, drone) were priced as fresh upside but were already stale/discounted. Even contrarian's 263.5 undershot 260.11 — nobody sized the reversal aggressively enough.

**One change:** When a >2% single-day bounce occurs after a multi-day selloff with RSI>65 and price >5% above SMA50, boost contrarian+technical combined weight above 0.50 and discount same-day news initiations as non-catalytic. That single tilt would have pulled the blend toward 263.5 and cut the error nearly in half.

## 2026-08-24 — FAIL (APE 1.37%)
- Predicted 258.49 vs actual 262.07 (prior 258.63); dir hit: False; beat baseline: False; closest analyst: contrarian.
**What went wrong:** The blend predicted a flat-to-down close (258.49) into a +1.33% up day. Contrarian was the only analyst with the right thesis and magnitude (262.5 vs 262.07) but its 0.18 weight was swamped by news (0.26) and momentum (0.24), both of which extrapolated the recent downtrend and ignored the RSI-24 exhaustion signal. **Root cause:** the meta-weighting rewards long-run MAPE (news/momentum score well on average) but is blind to regime — deeply oversold conditions are exactly when trend-following breaks and mean-reversion pays, yet the desk gave the mean-reversion voice minority weight AND ran low confidence (0.36) instead of leaning in. Also note 4-of-5 analysts said 'up' but the blend printed down — a majority-direction override was absent. **One change:** add a regime gate — when RSI<25 and analyst-direction majority is 'up', dynamically boost contrarian weight to at least 0.30 and demote momentum, rather than using static MAPE-based weights.

## 2026-08-31 — FAIL (APE 2.35%)
- Predicted 265.87 vs actual 259.77 (prior 266.43); dir hit: True; beat baseline: True; closest analyst: news.
**What went wrong:** Directionally correct (all down/flat) but magnitude collapsed — predicted -0.2%, actual -2.5%. **Root cause:** Four of five analysts anchored to prior_close and SMA20, framing a genuine breakdown as harmless 'profit-taking'; the RSI=38.71 'oversold, room to bounce' narrative created a false floor and momentum even voted up. Only news read the live tape (~$261 mid-session drag) and it was still too conservative. The blend averaged real information (news) against four anchored guesses. **The one change:** On days where the news analyst is already quoting a live intraday price materially below prior_close, treat that as a hard prior — set the floor near news's estimate and cut mean-reversion analysts' weight in half rather than averaging them in.

## 2026-09-01 — FAIL (APE 1.57%)
- Predicted 258.91 vs actual 254.92 (prior 259.77); dir hit: True; beat baseline: True; closest analyst: news.
**What went wrong:** Blend landed 258.91 vs actual 254.92 — correct direction, magnitude off by 4pts because contrarian+macro (both 261.5, betting on an RSI-38 oversold bounce) and a lukewarm technical pulled the mean up. **Root cause:** The news analyst had ground-truth — AMZN was *already* trading -1.9% mid-session — but its 0.30 weight let two counterfactual bounce-bets (0.14+0.12=0.26 combined, plus 0.24 technical) dilute a signal that was effectively observed, not predicted. We treated a live-price observation as just another opinion. **One change:** Add a rule that when news anchors to a real-time intraday quote already >1.5% off prior close, boost its weight to >=0.45 and discount any analyst predicting reversal against that observed move.

## 2026-09-03 — FAIL (APE 1.62%)
- Predicted 254.7 vs actual 258.9 (prior 254.98); dir hit: False; beat baseline: False; closest analyst: contrarian.
**What went wrong:** The blend was a bearish monoculture — technical, momentum, macro, and news all recited the same downtrend/RSI-39.9 evidence and landed 253.5-253.7, while AMZN rallied +1.54% to 258.9. **Root cause:** false consensus. The four bearish analysts weren't independent signals; they were one trend signal counted four times, and the meta-judge rewarded that redundancy with 84% aggregate weight. The contrarian correctly flagged RSI-39.9 as an oversold bounce setup near SMA50 support but was drowned out. **The one change:** implement a correlation penalty — when the top-N analysts share the same core inputs (detected by rationale overlap or predictions within 0.3%), cap their combined weight and force the dissenting view to at least 30%, especially with RSI in the 35-42 mean-reversion band.

## 2026-09-09 — FAIL (APE 1.60%)
- Predicted 256.44 vs actual 252.4 (prior 256.97); dir hit: True; beat baseline: True; closest analyst: news.
- **What went wrong:** right direction, magnitude off; final blend 256.44 missed by 1.60%.
- **Likely culprit:** analyst `contrarian` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `contrarian` under today's conditions and lean on `news`.

## 2026-09-11 — FAIL (APE 1.97%)
- Predicted 251.72 vs actual 256.78 (prior 251.89); dir hit: False; beat baseline: False; closest analyst: news.
**What went wrong:** The blend leaned bearish (net -0.07%) into a +1.94% mean-reversion rally, so it lost both direction and magnitude. The trend trio (momentum/macro/technical) dominated at ~64% weight and all extrapolated the multi-day downtrend, ignoring the setup they themselves flagged: RSI 40.5, price 2.9% below SMA20, and green futures after a 4-day slide. **Root cause:** classic downtrend-continuation bias in a stretched-oversold regime — the analysts recognized bounce conditions verbally but priced only ~0.3-0.5% moves, and the meta-weights over-trusted trend followers whose hit rates (technical 17%, macro 12.5%) are actually the worst on the board. **The one change:** in oversold-bounce setups (RSI<45 + >2.5% below SMA20 + green premarket after multi-day losses), cap the combined trend-analyst weight at ~40% and let news/contrarian drive with a widened move band (~1.5%), since those two had the correct direction this time and carry the highest hit rates.

## 2026-09-15 — FAIL (APE 1.62%)
- Predicted 252.45 vs actual 248.42 (prior 253.54); dir hit: True; beat baseline: True; closest analyst: momentum.
**What went wrong:** Direction was right (down) but we badly undersized the drop — predicted -1.09, actual -5.12, a 1.62% APE. The bearish analysts (momentum, news both at 251.20) were themselves too timid, and contrarian/macro's up-calls (255+) pulled the blend even higher. **Root cause:** we treated a 40.85 RSI as a two-sided coin and let 26% of weight bet on a bounce that had no catalyst against an accelerating downtrend with a confirmed -0.70% premarket. **The one change:** in confirmed accelerating downtrends with negative premarket, suppress reversion analysts and let the momentum/news consensus set the magnitude — and lean it slightly *beyond* their point estimate since trend days overshoot, not undershoot.

## 2026-09-17 — FAIL (APE 2.42%)
- Predicted 245.1 vs actual 251.19 (prior 245.96); dir hit: False; beat baseline: False; closest analyst: news.
**What went wrong:** the blend printed a down-day (245.1) into a +2.1% up-day, a directional and magnitude miss. Three trend-followers (momentum/macro/technical) all clustered ~243.5-244.2 and outvoted the two correct up-callers, dragging the consensus below prior_close. **Root cause:** the ensemble over-weighted momentum-continuation signals in a textbook oversold-bounce setup — RSI 36, 5-day losing streak, AND green futures were all present, the exact conditions where continuation fails. The scorecards already flagged this: macro/technical/momentum have the worst hit rates yet still moved the blend. **The one change:** implement a regime gate — when RSI<40 and index futures are positive, invert or halve the weight on the trend-continuation trio and let news/contrarian drive the call; had news (0.2246) plus contrarian led, we'd have printed ~248 and cut APE to ~1.3%.

## 2026-09-21 — FAIL (APE 1.28%)
- Predicted 255.15 vs actual 258.45 (prior 253.71); dir hit: True; beat baseline: True; closest analyst: news.
**What went wrong:** Directionally correct but we captured only ~30% of the actual move; the +0.57% blend was smothered by macro/technical bearishness anchored to a stale RSI-36 mean-reversion read. **Root cause:** four of five analysts recited the same oversold/below-SMA technicals as a REASON, so they weren't independent votes — they were one correlated bearish signal diluting the single analyst (news) who saw the +1% futures/AI-rally catalyst. Weighting treated them as diverse when they were redundant. **One change:** when news flags a quantified index-level tailwind (futures >0.75%), cap the combined weight of RSI-driven mean-reversion analysts at ~0.15 and let news drive; test whether this improves magnitude capture on catalyst days without hurting quiet days.

## 2026-09-22 — FAIL (APE 1.74%)
- Predicted 259.42 vs actual 254.98 (prior 258.45); dir hit: False; beat baseline: False; closest analyst: contrarian.
**What went wrong:** The ensemble was directionally wrong AND lost to baseline because every analyst except contrarian echoed identical bullish inputs (1d +1.87%, above-SMA, flat premarket). That's not five independent signals — it's one signal counted five times, so the blend had zero real diversity to protect it. **Root cause:** Momentum-flavored analysts (momentum/macro/technical) treated a two-day recovery bounce as a trend, mistaking exhaustion for accumulation; RSI at 48.5 was neutral, not bullish, yet was cited as 'room to run' by three of them. Contrarian correctly flagged 'mild exhaustion near SMA resistance' but hedged to only -0.25%. **The one change:** Add a correlation-penalty — when analyst rationales share the same 2-3 core facts, collapse their effective weight and let the highest-conviction dissenter set the tilt; here that would have pulled the blend below prior_close and salvaged direction.

## 2026-09-23 — FAIL (APE 1.44%)
- Predicted 252.85 vs actual 249.27 (prior 254.98); dir hit: True; beat baseline: True; closest analyst: news.
**What went wrong:** Correct direction (down) but we stopped short by $3.58 — the blend was pulled up by macro (256.50) and momentum (256.20), both leaning on a stale +2.6% 5d momentum/mean-reversion story that was already invalidated by live intraday data showing AMZN down −1.6% by midday. **Root cause:** the meta-judge kept 21% weight on up-biased analysts on a day with a clear active-selloff signal from news, and even news assumed a phantom late-day recovery to 251.20. We priced a bounce that had no catalyst. **One change to try:** when the news analyst reports confirmed intraday directional selling with regulatory + analyst-downgrade context, override the blend by capping any up-biased analyst weight to near-zero AND shade the news number toward the observed intraday low rather than assuming reversion.

## 2026-09-28 — FAIL (APE 1.53%)
- Predicted 249.91 vs actual 246.15 (prior 249.67); dir hit: False; beat baseline: False; closest analyst: news.
**What went wrong:** Directionally we blended to flat when the correct call was clearly down; three of five analysts nailed direction but all understated magnitude (max -0.4% vs actual -1.4%), and the mean aggregator let contrarian (+0.6%) and macro (+0.5%) reversion bets cancel the correct bearish lean. **Root cause:** In a confirmed downtrend (price below 5/20/50 SMA, negative 5d/20d returns, RSI 40), the desk systematically treats 'oversold' as a bounce signal — but RSI 40 is not oversold, and mean-reversion analysts (contrarian hit_rate 0.20, macro 0.12) are the two WORST performers on the scorecard yet still got equal weight. **One change:** Switch from equal-mean to hit-rate-weighted aggregation AND when trend indicators unanimously confirm a direction, floor the magnitude at the trend-followers' consensus rather than averaging in counter-trend calls that historically underperform.

## 2026-10-06 — FAIL (APE 1.52%)
- Predicted 252.4 vs actual 256.29 (prior 251.4); dir hit: True; beat baseline: True; closest analyst: news.
**What went wrong:** We were directionally right but magnitude-blind — predicted +0.4% vs actual +1.95%. The four technical/momentum/macro/contrarian analysts all anchored to 'consolidating above SMA20, modest drift' and herded into a ~252.3–252.8 cluster, while news (253.10, best MAPE on the book at 0.0129) correctly flagged Prime Big Deal Days as a live demand catalyst. **Root cause:** the mean aggregator plus a `negative_edge_shrink` gate actively pulled the final number from 252.84 down to 252.40, shrinking toward the prior close exactly when a known event justified expanding the move — the gate punished the one high-signal analyst. **One change:** on confirmed catalyst days, gate off the shrink and overweight news (its weight_hint 0.2281 is already highest; let it drive, not average), sizing the move to at least 1-sigma (0.0167) rather than collapsing to a timid drift.

## 2026-10-07 — FAIL (APE 1.02%)
- Predicted 257.26 vs actual 259.92 (prior 256.29); dir hit: True; beat baseline: True; closest analyst: momentum.
**What went wrong:** correct direction (up) but we only captured 0.97 of a 3.63 move — a 73% magnitude undershoot. **Root cause:** equal-weight mean let the lone contrarian (254.80) pull the blend down, and the `negative_edge_shrink` gate then nudged us *further* toward the anchor, stacking two downward biases on a strongly trending up-day where price broke the SMA50 cap all analysts treated as resistance. The blend clustered the four bulls' 257.6–258.2 range down to 257.3 and then shrank it. **One change:** on high-agreement days (≥4/5 same direction), exclude the dissenting analyst and disable negative-edge shrink, anchoring instead on the momentum analyst's target — that alone would have moved us to ~258.2 and cut APE from 1.02% to ~0.66%.

## 2026-10-08 — FAIL (APE 2.43%)
- Predicted 260.24 vs actual 254.06 (prior 259.92); dir hit: False; beat baseline: False; closest analyst: contrarian.
## What Went Wrong
The blend leaned mildly bullish (+0.12%) into a 2.26% down day — wrong direction and wrong magnitude. **Root cause**: the mean aggregator gave near-equal voice to macro/momentum/technical, the three lowest-hit-rate analysts, all of which mechanically extrapolated the 7-day uptrend and misread a negligible +0.11% premarket gap as 'continuation.' The two analysts who correctly flagged downside (contrarian, news — also the two *best* scorecards) were diluted to irrelevance. **The one change**: switch from simple mean to hit-rate / MAPE-weighted aggregation so news (0.325 hit) and contrarian (0.229) dominate over macro (0.108) and technical (0.133), especially on overbought flat-gap setups where momentum analysts have a documented overshoot bias.

## 2026-10-09 — FAIL (APE 2.85%)
- Predicted 254.94 vs actual 262.43 (prior 254.06); dir hit: True; beat baseline: True; closest analyst: macro.
**What went wrong:** Pure magnitude miss — correct direction (up), but blend predicted +0.35% vs actual +2.9%. All five analysts anchored to the +0.32% premarket gap and a low 1.49% vol reading, producing a 253.5–255.5 huddle that left no room for a real rally. **Root cause:** Over-reliance on the live premarket anchor (254.88) as a near-fixed point; the 'mean' aggregator then just averaged five tightly-clustered timid estimates, and judge_adjustment was 0.0 so nothing stretched the forecast. Every analyst *verbally* flagged post-reversal mean-reversion pressure but none sized it — a classic rationale/number disconnect. **The one change:** On days following a sharp prior-session reversal with positive premarket, widen the magnitude by applying at least +1σ (here ~1.7%) to the bounce direction instead of defaulting to gap-sized moves — and let the judge override the timid cluster when all analysts agree on direction but under-size.

## 2026-10-12 — FAIL (APE 1.10%)
- Predicted 262.39 vs actual 259.53 (prior 262.43); dir hit: True; beat baseline: True; closest analyst: contrarian.
**What went wrong:** Direction was right but we captured only 1.4% of a 2.9-pt down move because the mean blend anchored us flat. **Root cause:** Momentum and macro both posted identical +264.80 by naively extrapolating the 5-day return off one large Prime-Day spike (10/09 +3.3%) — a move the news analyst correctly noted was 'fully absorbed' pre-open. Equal-weight averaging let these two low-hit-rate analysts (momentum 0.20, macro 0.12 hit-rate, worst MAPE in the book) cancel out contrarian's 259.50 bullseye and news' 261.00. We paid full price for signals our own scorecard says are the weakest. **One change:** Replace the flat mean with a scorecard-weighted blend using the existing weight_hints (news 0.229, technical 0.208 > macro 0.180) — and when post-spike mean-reversion is the dominant thesis, apply an additional penalty to pure trend-extrapolation analysts whose target is just prior_close × (1 + recent daily rate).

## 2026-10-14 — FAIL (APE 1.26%)
- Predicted 257.27 vs actual 254.08 (prior 258.58); dir hit: True; beat baseline: True; closest analyst: contrarian.
**What went wrong:** directional call was correct but we captured only 29% of the actual move (1.31 of 4.50). All five analysts anchored to the -0.31% premarket gap and predicted a near-flat close, producing a tight 256.5–258.1 cluster that the mean aggregator flattened further to 257.27.

**Root cause:** anchor-hugging groupthink — every model treated the premarket gap as the terminal price rather than an early waypoint on a trend-continuation day, and the mean blend rewarded the timid majority over the (still too-conservative) contrarian. A same-day CPI print was a flagged volatility catalyst that no analyst sized for.

**One change to try:** on days with unanimous directional agreement plus a scheduled macro catalyst, replace the mean with a magnitude-amplified blend (e.g., weight toward the most-extreme analyst or multiply the consensus delta-from-prior by ~1.5x) to stop systematically under-shooting continuation moves.

## 2026-10-15 — FAIL (APE 1.55%)
- Predicted 250.82 vs actual 254.76 (prior 254.08); dir hit: False; beat baseline: False; closest analyst: contrarian.
**What went wrong:** All five analysts anchored to the -1.43% premarket gap (250.45) and predicted down; the stock instead fully reversed and closed +0.27%. The blend had no dispersion to protect against consensus error, and the 'winning_strategy: contrarian' at 251.5 was still directionally wrong. **Root cause:** Gap-anchoring groupthink — a large overnight gap on neutral RSI (55.56) was misread as directional conviction when it was a fade candidate; prior close would have won by 5x. **One change:** Add a gap-fade rule — when |premarket gap| > 1% and RSI is neutral (45-60), pull the blend at least halfway back toward prior close instead of anchoring on the gap, and cap p_up/p_down extremity when the gap is the dominant signal.

## 2026-10-16 — FAIL (APE 1.15%)
- Predicted 252.88 vs actual 250.0 (prior 254.76); dir hit: True; beat baseline: True; closest analyst: technical.
## What went wrong
Direction was correct (down) but we badly underestimated magnitude: predicted -0.74%, actual -1.87%. The blend herded — four analysts sat at 252.47–252.50, all leaning on the -0.64% premarket gap and SMA20 (~253.41) as a support floor that price blew straight through. News at 253.80 pulled the mean *up*, compounding the shortfall.

**Root cause:** shared mean-reversion anchoring. Every analyst saw the same lower-highs series (263.70→255.60) but treated SMA20 as a landing zone instead of a level to break, and ignored that 1.5%+ realized vol made a 1.87% down-day ordinary.

**One change to try:** on high-consensus directional days, override the tight cluster by scaling the move toward the vol-implied range (sigma_pct ≈ 1.7% here) — a 1.3x stretch would have landed near 251.5, cutting the error below the 1% gate.

## 2026-10-19 — FAIL (APE 5.47%)
- Predicted 248.1 vs actual 262.45 (prior 250.0); dir hit: False; beat baseline: False; closest analyst: contrarian.
**What went wrong:** momentum/macro/technical/news all extrapolated the -4.7% 5d slide downward, and the mean aggregator plus a -0.15 judge nudge compounded the herd into 248.1 while the actual snapped +5.0% to 262.45 — directional AND magnitude miss, worse than baseline carry-forward. **Root cause:** four analysts ran the identical 'below all SMAs + gap down = more down' logic, giving false diversification; nobody priced the reversal risk inherent in an oversold -4.7% week, and the only analyst who saw the bounce (contrarian, the day's winner) was averaged into irrelevance. **One change to try:** when the top-2 scorecard analysts (news, technical) agree with the crowd AND the move is >4% extended, replace the plain mean with a conviction-dampened blend that up-weights the dissenting mean-reversion vote and zero out same-direction judge nudges — test whether this recovers oversold-reversal days without hurting trend days.

## 2026-10-22 — FAIL (APE 4.49%)
- Predicted 261.61 vs actual 250.38 (prior 262.37); dir hit: True; beat baseline: True; closest analyst: contrarian.
**What went wrong:** The blend was directionally correct but magnitude-blind — predicted -0.29%, actual -4.6%. No analyst entertained a large down move; all five anchored to premarket -0.37% and recited identical technical talking points (RSI 63, extended above SMA20), producing a degenerate consensus around 261. **Root cause:** Shared over-reliance on premarket gap + static technical overextension signals, with zero mechanism to detect or price a tail event (likely news/sector-driven gap down ahead of Oct 29 earnings). The analysts are not independent — they're paraphrasing the same three indicators, so the committee has no diversity to catch a regime break, and sigma=1.92% was far too narrow. **The one change:** Introduce a regime/tail-risk gate that detects analyst clustering (all predictions within ~0.7%) and, when the pre-earnings window or sector volatility is elevated, fattens sigma and pulls the point estimate toward the more aggressive contrarian leg rather than the mean — the mean-blend actively diluted the only analyst leaning toward a bigger move.

## 2026-10-27 — FAIL (APE 1.09%)
- Predicted 250.33 vs actual 253.1 (prior 249.09); dir hit: True; beat baseline: True; closest analyst: contrarian.
**What went wrong:** Direction was right (up) but we captured only ~1.3 of the actual 1.6% move — a magnitude failure driven by the mean aggregator averaging three low-hit-rate bearish trend analysts (macro/technical/momentum) against the two correct mean-reversion reads (news 251.1, contrarian 251.5).

**Root cause:** Unconditional mean weighting ignored regime. This was a textbook pre-earnings oversold bounce where news (32% hit-rate) and contrarian (26%) should dominate, yet macro (11% hit-rate, predicting *down*) got nearly equal vote and pulled the blend back toward prior_close.

**One change to try:** When within 3 days of earnings AND price is >2% below SMA20, drop or halve macro/technical weight and set the blend to the max of news/contrarian targets rather than the mean — this would have printed ~251.5+ and roughly halved the error.

## 2026-10-29 — FAIL (APE 3.70%)
- Predicted 252.81 vs actual 243.79 (prior 254.6); dir hit: True; beat baseline: True; closest analyst: news.
**What went wrong:** All five analysts anchored to the pre-open 253.82 and modeled a gentle mean-reversion drift, producing a tight 253.4-254.2 consensus against a 243.79 actual — the miss was pure magnitude underestimation, not direction. **Root cause:** The `news` analyst explicitly flagged Alphabet's AI-spending miss dragging Nasdaq futures ~1.2% lower, but then diluted that signal with 'analyst positioning / earnings-day optimism provides partial support' and landed at a timid -0.5% from anchor; the mean aggregator then blended it with four technical-drift analysts that had zero catalyst awareness, washing out the one correct thematic read. Sigma (1.99%) was too narrow to accommodate a -4% day. **One change to try:** When the news analyst identifies a quantified index-futures move from a sector catalyst, let it set a *floor* on the blend's magnitude (scale catalyst % to the stock's beta) rather than averaging it against drift-based peers — and inflate sigma on catalyst days so the judge can extend toward the tail.

## 2026-10-30 — FAIL (APE 5.23%)
- Predicted 227.77 vs actual 240.35 (prior 243.79); dir hit: True; beat baseline: False; closest analyst: macro.
**What went wrong:** The desk anchored all five analysts to the -7.3% premarket print and predicted a shallow partial gap-fill (227.77); the stock instead recovered nearly the entire gap to 240.35. Direction was correct but magnitude was off by 5.2%, worse than the naive prior-close baseline (1.4%). **Root cause:** Treating the live premarket anchor as a near-certain floor (p_up=0.025) on an earnings-driven oversold gap, where sharp intraday reversals are common — the positive AWS/margin fundamentals were acknowledged in rationale but never priced in. Zero analyst dispersion removed any protection against the bounce scenario. **One change:** On >5% gap days with RSI<40, blend the premarket anchor with the prior close (e.g., 50/50) rather than anchoring fully to premarket, and raise the p_up floor to capture oversold mean-reversion risk.

## 2026-11-03 — FAIL (APE 1.07%)
- Predicted 248.0 vs actual 250.69 (prior 245.63); dir hit: True; beat baseline: True; closest analyst: contrarian.
## What Went Wrong

The miss was **pure magnitude, not direction** — all analysts were up, but the whole cone (246.5–248.5) sat below the actual 250.69. The blend got pinned to the pre-market gap (+0.46%) and the 5d SMA at 247.49, which every analyst named as resistance; none priced resistance as a level the stock overshoots on an oversold snapback.

**Root cause:** gap-anchoring compressed dispersion precisely when conditions (RSI 39.78, 3.3% below SMA20/50, post-2-day-selloff) favored a large reversion move. The judge's +0.64 nudge to 248.0 was directionally right but an order of magnitude too small.

**One change:** in confirmed oversold-reversion setups, widen the upside target to ~1.5x the pre-market gap and let the 5d SMA act as a magnet to pierce, not a ceiling — and raise confidence/sizing when 4+ analysts agree on direction off a stretched RSI.

## 2026-11-04 — FAIL (APE 6.69%)
- Predicted 248.22 vs actual 266.03 (prior 250.69); dir hit: False; beat baseline: False; closest analyst: contrarian.
- **What went wrong:** wrong direction; final blend 248.22 missed by 6.69%.
- **Likely culprit:** analyst `momentum` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `momentum` under today's conditions and lean on `contrarian`.

## 2026-11-05 — FAIL (APE 1.06%)
- Predicted 262.97 vs actual 260.21 (prior 266.03); dir hit: True; beat baseline: True; closest analyst: news.
- **What went wrong:** right direction, magnitude off; final blend 262.97 missed by 1.06%.
- **Likely culprit:** analyst `technical` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `technical` under today's conditions and lean on `news`.

## 2026-11-09 — FAIL (APE 2.48%)
- Predicted 260.31 vs actual 266.93 (prior 259.3); dir hit: True; beat baseline: True; closest analyst: momentum.
- **What went wrong:** right direction, magnitude off; final blend 260.31 missed by 2.48%.
- **Likely culprit:** analyst `contrarian` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `contrarian` under today's conditions and lean on `momentum`.

## 2026-11-10 — FAIL (APE 1.38%)
- Predicted 267.13 vs actual 270.87 (prior 266.93); dir hit: True; beat baseline: True; closest analyst: momentum.
**What went wrong:** Right direction (up), but we predicted +0.07% when the stock moved +1.48% — a pure magnitude under-call. **Root cause:** Equal-weight mean let contrarian's 264.5 (a -0.9% bet contradicting a strong, confirmed uptrend) pull the blend down ~1.3 pts, even though momentum/macro/news clustered tightly at 269.5-269.8 and nailed it. The desk over-weighted mean-reversion fear ('extended above SMA20', gap-day loss aversion) in a tape that had just gone +8.7% in 5 days on a JPM catalyst with a benign CPI — exactly the regime where momentum continues. **One change:** On high-agreement days (4+ analysts same direction), trim the lone contrarian outlier and blend the agreeing cluster's median; here that yields ~269.5, cutting APE from 1.38% to ~0.5% and passing.

## 2026-11-11 — FAIL (APE 2.62%)
- Predicted 273.14 vs actual 266.17 (prior 270.87); dir hit: False; beat baseline: False; closest analyst: contrarian.
**What went wrong:** The blend was a one-sided long consensus (273.14) built entirely on trailing momentum; AMZN instead mean-reverted hard to 266.17, reversing the +8% run. **Root cause:** herding — momentum/macro/technical/news all cited the *same* signals (5d +8%, +0.4% gap, price above SMAs), so the mean aggregator just averaged five correlated bullish bets with no independent diversity, and the judge added +0.12σ *into* the crowd rather than hedging it. Price being 6% above SMA20/50 was the exhaustion tell everyone dismissed as 'constructive.' **One change:** when the top-weighted analysts share identical bullish rationale AND price sits >5% above SMA20 after a >6% 5-day move, down-weight the correlated longs and lean the blend toward contrarian (the highest-hit-rate directional analyst here at 27%), anchoring near prior close instead of extrapolating the gap.

## 2026-11-16 — FAIL (APE 2.25%)
- Predicted 263.56 vs actual 257.75 (prior 266.66); dir hit: True; beat baseline: True; closest analyst: macro.
- **What went wrong:** right direction, magnitude off; final blend 263.56 missed by 2.25%.
- **Likely culprit:** analyst `technical` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `technical` under today's conditions and lean on `macro`.

## 2026-11-18 — FAIL (APE 2.82%)
- Predicted 260.2 vs actual 267.74 (prior 257.89); dir hit: True; beat baseline: True; closest analyst: None.
- **What went wrong:** right direction, magnitude off; final blend 260.2 missed by 2.82%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-11-19 — FAIL (APE 5.42%)
- Predicted 271.32 vs actual 257.37 (prior 267.74); dir hit: False; beat baseline: False; closest analyst: None.
- **What went wrong:** wrong direction; final blend 271.32 missed by 5.42%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-11-20 — FAIL (APE 3.87%)
- Predicted 256.37 vs actual 246.82 (prior 257.37); dir hit: True; beat baseline: True; closest analyst: None.
- **What went wrong:** right direction, magnitude off; final blend 256.37 missed by 3.87%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-11-23 — FAIL (APE 1.72%)
- Predicted 251.0 vs actual 255.39 (prior 246.82); dir hit: True; beat baseline: True; closest analyst: None.
- **What went wrong:** right direction, magnitude off; final blend 251.0 missed by 1.72%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-11-27 — FAIL (APE 2.89%)
- Predicted 246.77 vs actual 254.1199951171875 (prior 244.43); dir hit: True; beat baseline: True; closest analyst: None.
- **What went wrong:** right direction, magnitude off; final blend 246.77 missed by 2.89%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-11-30 — FAIL (APE 1.43%)
- Predicted 255.05 vs actual 258.74 (prior 254.12); dir hit: True; beat baseline: True; closest analyst: None.
- **What went wrong:** right direction, magnitude off; final blend 255.05 missed by 1.43%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-12-07 — FAIL (APE 1.28%)
- Predicted 252.0 vs actual 255.26 (prior 254.52); dir hit: False; beat baseline: False; closest analyst: None.
- **What went wrong:** wrong direction; final blend 252.0 missed by 1.28%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-12-08 — FAIL (APE 1.19%)
- Predicted 256.33 vs actual 259.43 (prior 255.26); dir hit: True; beat baseline: True; closest analyst: None.
- **What went wrong:** right direction, magnitude off; final blend 256.33 missed by 1.19%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-12-10 — FAIL (APE 1.72%)
- Predicted 254.19 vs actual 249.89 (prior 257.55); dir hit: True; beat baseline: True; closest analyst: None.
- **What went wrong:** right direction, magnitude off; final blend 254.19 missed by 1.72%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-12-11 — FAIL (APE 1.17%)
- Predicted 249.44 vs actual 252.39 (prior 249.89); dir hit: False; beat baseline: False; closest analyst: None.
- **What went wrong:** wrong direction; final blend 249.44 missed by 1.17%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-12-15 — FAIL (APE 1.25%)
- Predicted 254.0 vs actual 250.87 (prior 253.28); dir hit: False; beat baseline: False; closest analyst: None.
- **What went wrong:** wrong direction; final blend 254.0 missed by 1.25%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-12-17 — FAIL (APE 3.50%)
- Predicted 250.36 vs actual 259.42999267578125 (prior 250.29); dir hit: True; beat baseline: True; closest analyst: None.
- **What went wrong:** right direction, magnitude off; final blend 250.36 missed by 3.50%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-12-18 — FAIL (APE 2.10%)
- Predicted 258.82 vs actual 264.38 (prior 259.43); dir hit: False; beat baseline: False; closest analyst: None.
- **What went wrong:** wrong direction; final blend 258.82 missed by 2.10%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-12-21 — FAIL (APE 1.28%)
- Predicted 266.17 vs actual 269.62 (prior 264.38); dir hit: True; beat baseline: True; closest analyst: None.
- **What went wrong:** right direction, magnitude off; final blend 266.17 missed by 1.28%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.

## 2026-12-22 — FAIL (APE 1.36%)
- Predicted 269.11 vs actual 272.83 (prior 269.62); dir hit: False; beat baseline: False; closest analyst: None.
- **What went wrong:** wrong direction; final blend 269.11 missed by 1.36%.
- **Likely culprit:** analyst `None` was furthest from actual and pulled the blend.
- **Try next:** reduce weight on `None` under today's conditions and lean on `None`.
