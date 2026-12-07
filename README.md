# F1 Podium Predictor: Abu Dhabi GP 2026

Can a computer call the podium after qualifying on Saturday?

This project learns from every Formula 1 race from 2018 to 2026 and predicts who will finish **P1, P2 and P3** at the 2026 Abu Dhabi Grand Prix. It gives a chance of a podium for every driver on the grid, not just one guess.

Open [`report.html`](report.html) in a browser to see the full story with charts.

## The prediction and what happened

| | P1 | P2 | P3 |
|---|---|---|---|
| **Model** (made after qualifying) | Antonelli | Hadjar | Russell |
| **Actual race** | Verstappen | Piastri | Antonelli |

The model got 1 of 3 podium drivers right. It put the right 8 drivers in the top 8, but it had the order within the front four teams wrong, and that order decided the podium. The front was very close: no driver had more than a 19% chance of winning.

## How it thinks, in F1 terms

For each driver, the model looks at:

- **Grid slot and qualifying gap:** where they start, and how far off pole they were.
- **Driver form:** average finish over their last 5 races.
- **Team form and reliability:** how the car has been finishing this season, and how often it retires.
- **Track character:** how much the grid order usually holds at this circuit. Overtaking is hard at some tracks and easy at others.
- **New-era flag:** 2026 cars are a new generation, so 2026 races count more than older ones.

Then it replays the race **20,000 times**, each time with random luck and retirements added, and counts how often each driver ends up on the podium.

**Is it any better than "the grid order"?** It was tested on 20 races of the 2026 season, each predicted using only data from before that race:

| Approach | Winner right | Podium drivers right (of 3) |
|---|---|---|
| Just use the grid order | 65% | 1.75 |
| Just use recent driver form | 30% | 1.15 |
| **This model** | 60% | **1.80** |

The model gets slightly more podium drivers right than the grid order. It picks the winner a little less often. F1 qualifying already tells you most of the story.

## For engineers

**Stack:** Python 3.12, [uv](https://docs.astral.sh/uv/), FastF1, pandas, scikit-learn, matplotlib.

```
src/f1_ml/
  data.py     fetch: race + quali results (Jolpica/Ergast, paged, 429 back-off) -> data/results.parquet
              FP long-run pace (FastF1 timing) -> data/fp_longrun.parquet
              race extras: pit stops, lap-1 position, race-hour weather (Open-Meteo) -> data/extras.parquet
  model.py    features + walk-forward experiments + Monte Carlo -> data/features.parquet, data/results.json
  report.py   results.json + charts (base64 PNG) -> report.html
tests/        leakage test: in-season features use only earlier races
```

- **Target:** finishing position, as regression. Drivers are ranked by predicted position, with grid position breaking ties.
- **Leakage control:** rolling form and DNF rate are `shift(1)` within each season. `circuit_corr`, the Spearman correlation between grid and finish at a circuit, uses prior seasons only.
- **Models compared:** grid and form baselines, Ridge, histogram GBM, a Ridge+GBM ensemble, different training windows and 2026 weightings, and ablations without track or qualifying features. The final model is picked by mean podium hits, with Spearman correlation as the tie-break.
- **Model used:** Ridge, trained on 2022–26 with 2026 rows weighted ×4.
- **Uncertainty:** the walk-forward residual σ (≈4.5 positions) is added as noise, together with each team's empirical DNF rate, and the race is simulated 20,000 times.
- **Practice pace** was dropped. The F1 live-timing service stopped serving practice data, so only 2022 could be downloaded.

### Run it

```bash
uv sync
uv run python -m f1_ml.data     # download (slow: API rate limits; outputs are committed in data/)
uv run python -m f1_ml.model    # features, validation, prediction
uv run python -m f1_ml.report   # writes report.html
uv run python -m f1_ml.ablation # why the podium is hard: see ABLATION.md
uv run pytest
```

### What's next

**Why is it hard?** [`ABLATION.md`](ABLATION.md) is an ablation study over 92 races. Even with full hindsight of the race, a model only reaches about 2.3 of 3 podium drivers. Deeper models overfit instead of finding interactions. About a third of misses are retirements and lap-1 chaos. The fixable gap is Sunday race pace, which needs public practice long-run data.

After the race, a study using `data/extras.parquet` found that a **GBM with race-day air temperature** ranks drivers better than the current Ridge model (Spearman 0.73 vs 0.70 over 85 races). It would also have picked Verstappen to win in Abu Dhabi. That model is not wired into `model.py` yet.
