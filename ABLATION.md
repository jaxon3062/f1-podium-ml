# Why is the F1 podium hard to predict? An ablation study

**Question.** The podium model barely beats "just use the grid order". Is that because data is missing, because the interactions are too subtle for the model, or because races are mostly luck?

**Setup** (`uv run python -m f1_ml.ablation`, output in `data/ablation.json`):

- 92 races (2023 R1 to 2026 R22), walk-forward: each race is predicted by a model trained only on earlier races (2022 onward, with 2026 rows weighted ×4 as in production).
- Base model: the production Ridge model on pre-race features (grid, quali gap, driver/team form, team DNF rate, track character).
- **Hindsight oracles:** signals from the race itself (actual weather, pit stops, lap-1 position, fastest-lap rank, who retired) are added as features. They are not available on Saturday, so each one is an **upper bound** on what a perfect pre-race version of that data source could be worth.
- Metric: podium drivers right, out of 3. Δ is the change against the base, with a 95% race-level bootstrap CI. Spearman ρ covers the whole order.

## Results

### A. What the current features are worth

| Run | Podium hits | Δ hits [95% CI] | Winner | ρ |
|---|---|---|---|---|
| **Base (Ridge, pre-race)** | **1.99** | | 61% | 0.685 |
| Grid order only | 2.00 | +0.01 [−0.11, +0.13] | 61% | 0.654 |
| − grid & quali gap | 1.55 | **−0.43** [−0.57, −0.30] | 41% | 0.597 |
| − driver & team form | 2.00 | +0.01 [−0.11, +0.13] | 60% | 0.657 |
| − team DNF rate | 1.99 | 0.00 [−0.05, +0.05] | 62% | 0.684 |
| − track character | 1.99 | 0.00 [0, 0] | 61% | 0.686 |

Qualifying carries nearly all the podium signal. Form improves the midfield order (ρ) but not the podium. Track character changes nothing: a value that is the same for every car in a race cannot reorder an additive ranker.

Structural fact: **67% of podium finishers started in the top 3 and 91% in the top 6. The polesitter won 61% of races.** The grid already contains most of the answer.

### B. Uncaptured data: hindsight upper bounds

| Added signal (from the race itself) | Podium hits | Δ hits [95% CI] | ρ |
|---|---|---|---|
| + weather (stands in for a forecast) | 1.99 | 0.00 [0, 0] | 0.688 |
| + weather, with grid × rain/track interactions | 2.01 | +0.02 [0, +0.05] | 0.687 |
| + pit strategy (stops, pit time) | 1.97 | −0.02 [−0.08, +0.03] | 0.688 |
| + race pace (fastest-lap rank) | 1.99 | 0.00 [−0.17, +0.16] | 0.729 |
| + lap-1 position (start chaos) | 2.17 | **+0.18** [+0.09, +0.28] | 0.699 |
| + who retired (DNF) | 2.12 | **+0.13** [+0.05, +0.21] | 0.874 |
| **+ all hindsight signals** | **2.26** | **+0.27** [+0.14, +0.41] | 0.888 |

Even a model that **knows how the race went** (who retired, lap-1 order, pit stops, weather, fastest laps) gets 2.26 of 3 podium drivers right. It picks the winner 62% of the time and the exact podium only 16% of the time. The hindsight data explains the midfield well (ρ 0.69 → 0.89), but not the front. The order among two or three near-equal cars comes down to tenths of a second that none of these signals capture.

The two signals that do help are **lap-1 incidents and retirements**, and both are largely random.

### C. Are the interactions too subtle? No.

| Model (pre-race features) | Podium hits | Δ hits [95% CI] |
|---|---|---|
| Ridge + hand-made interactions (grid × track, grid × rain, grid × team DNF) | 2.00 | +0.01 [0, +0.03] |
| GBM depth 1 (additive) | 1.91 | −0.08 [−0.16, +0.01] |
| GBM depth 3 | 1.77 | **−0.22** [−0.35, −0.09] |
| GBM depth 6 | 1.74 | **−0.25** [−0.38, −0.12] |
| GBM depth 1, all hindsight | 2.26 | +0.27 |
| GBM depth 6, all hindsight | 2.25 | +0.26 |

More capacity makes the model **worse**: it overfits about 20 cars × about 90 races. With the hindsight signals included, additive and deep trees are equal. No interaction structure is left for a model to find. The limits are information and noise.

### D. Where the base model's misses come from

Of 276 predicted podium spots, 93 were wrong:

| Cause | Misses | Share |
|---|---|---|
| Started top 3, beaten on pace/strategy | 33 | 35% |
| Started P4+, model overrated their race pace | 27 | 29% |
| Retired | 24 | 26% |
| Lost 3+ places on lap 1 | 9 | 10% |

## Conclusion

1. **Is it difficult? Yes, but the difficulty is mostly not something ML can fix.** Qualifying already puts car pace and driver skill into one number. Models reproduce the grid order (1.99 vs 2.00 hits), and even perfect hindsight only reaches about 2.3 of 3.
2. **The interactions are not too subtle.** Explicit interactions add nothing, deeper trees overfit, and with full information additive ≈ deep. Better algorithms are not the lever.
3. **Data is uncaptured, but the largest missing pieces are luck.** Retirements and lap-1 incidents cause about **36% of misses** and are the two largest hindsight gains. Nobody can collect them before the race. The right response is to model them as probabilities, which the Monte Carlo already does, and to score the model on probabilities instead of a single guess.
4. **The gap that can be closed is race pace versus qualifying pace (64% of misses).** It is the drivers whose Sunday long-run pace or tyre life differs from their Saturday lap. This study could only use fastest-lap rank as a stand-in for race pace, and that is a weak stand-in (fastest laps come on fresh tyres and low fuel). It raised ρ but not podium hits, so the value of real long-run data is **untested, not refuted**.

## What would actually help

**From F1 / FIA / Pirelli (disclosure):**

- **Keep practice timing public and archived.** Long-run pace and tyre degradation from FP2 are the best pre-race view of Sunday pace. This project lost that signal when the F1 live-timing service stopped serving practice data. Highest priority.
- **Remaining tyre sets per driver after qualifying** (new softs/mediums/hards left). Teams and TV graphics have this; a public feed would give a clean strategy signal.
- **Power-unit and gearbox component usage/mileage per driver.** The FIA publishes element counts in stewards' documents, but not in machine-readable form or with mileage. This is the only realistic pre-race handle on the 26% of misses that are retirements.
- **Per-lap energy deployment / battery state in the 2026 regulations.** Energy management now decides race pace far more than one-lap pace does, and it is invisible to the public.

**Auxiliary signals we can collect ourselves:**

- **Start skill:** each driver's and team's historical lap-1 gain (grid − lap-1 position). This is already in `data/extras.parquet` and is the cheapest next experiment. It targets the single largest hindsight gain.
- **Betting-market odds** as a feature and as a benchmark. Markets combine paddock information, such as upgrades, penalties and long-run reads, that public data lacks.
- **Pirelli's pre-race strategy notes** (predicted number of stops, compound windows) and **grid penalties announced before the race.**
- **Safety-car propensity per circuit.** It drives both lap-1 chaos and strategy upsets, and can be derived from race-control messages in FastF1.

**For evaluation:** with 92 races, the CI on podium hits is about ±0.12, so any honest improvement smaller than that is undetectable within one season. Score podium **probabilities** (Brier/log-loss) instead of top-3 hits to measure the small, real gains these signals can give.
