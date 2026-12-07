"""Ablation study: why is the podium hard to predict? Missing data, model capacity, or luck?

Walk-forward over every 2023-2026 race (train on all earlier races). Three families of runs:
  A. remove pre-race feature groups        -> what the current signal is worth
  B. add *hindsight* race-day signals      -> upper bound on what each uncaptured data source could add
  C. change model capacity (additive..deep) -> are interactions the bottleneck?
plus an attribution of every podium miss of the base model to retirement / lap-1 / race pace.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from f1_ml.data import DATA, results
from f1_ml.model import FEATURES, build, make, score

FORM = ["drv_form", "team_form"]
WEATHER = ["air_temp", "rain_mm", "humidity", "wind"]  # race-hour actuals: stand-in for a pre-race forecast
# hindsight signals, each a perfect stand-in for a data source we do not have before lights-out
ORACLES = {
    "+ weather (forecastable)": WEATHER,
    "+ pit strategy: stops, pit time": ["stops", "pit_dur"],
    "+ race pace (fastest-lap rank)": ["fl_rank"],
    "+ lap-1 position (start chaos)": ["lap1_pos"],
    "+ retirement known (DNF)": ["dnf"],
}
ALL_ORACLE = sum(ORACLES.values(), [])
# race-level values (track, weather) are constant within a race, so a linear ranker can only use them via interactions
INTER = ["grid_x_track", "gap_x_track", "grid_x_rain", "gap_x_rain", "grid_x_dnf"]
RIDGE = lambda: make("ridge")  # noqa: E731


def gbm(depth):
    return lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_depth=depth,
                                                 min_samples_leaf=20, l2_regularization=1.0, random_state=0)


RUNS = {  # name: (family, model factory, features)
    "Base: Ridge, pre-race features": ("base", lambda: make("ridge"), FEATURES),
    "Grid order only": ("A", None, ["grid"]),
    "- grid & quali gap": ("A", lambda: make("ridge"), [f for f in FEATURES if f not in ("grid", "quali_gap")]),
    "- driver & team form": ("A", lambda: make("ridge"), [f for f in FEATURES if f not in FORM]),
    "- team DNF rate": ("A", lambda: make("ridge"), [f for f in FEATURES if f != "team_dnf"]),
    "- track character": ("A", lambda: make("ridge"), [f for f in FEATURES if f != "circuit_corr"]),
    **{k: ("B", RIDGE, FEATURES + v) for k, v in ORACLES.items()},
    "+ weather, with grid x weather interactions": ("B", RIDGE, FEATURES + WEATHER + INTER),
    "+ all hindsight signals": ("B", RIDGE, FEATURES + ALL_ORACLE),
    "Ridge + hand-made interactions": ("C", RIDGE, FEATURES + INTER),
    "GBM depth 1 (additive, no interactions)": ("C", gbm(1), FEATURES),
    "GBM depth 3": ("C", gbm(3), FEATURES),
    "GBM depth 6": ("C", gbm(6), FEATURES),
    "GBM depth 1, all hindsight": ("C", gbm(1), FEATURES + ALL_ORACLE),
    "GBM depth 6, all hindsight": ("C", gbm(6), FEATURES + ALL_ORACLE),
}


def load():
    df = build(results(), pd.read_parquet(DATA / "fp_longrun.parquet"))
    df = df.merge(pd.read_parquet(DATA / "extras.parquet"), on=["season", "round", "driverId"], how="left")
    df["fl_rank"] = df.fastestLapRank
    df["dnf"] = df.dnf.astype(float)
    rain = df.rain_mm.gt(0).astype(float)
    df = df.assign(grid_x_track=df.grid * df.circuit_corr, gap_x_track=df.quali_gap * df.circuit_corr,
                   grid_x_rain=df.grid * rain, gap_x_rain=df.quali_gap * rain, grid_x_dnf=df.grid * df.team_dnf)
    return df


def run(df, races):
    rows, misses = [], []
    train_all = df[(df.season >= 2022) & df.position.notna()]
    for key in races:
        test = df[(df.race_key == key) & df.position.notna()]  # drop non-starters
        tr = train_all[train_all.race_key < key]
        sw = np.where(tr.season == 2026, 4.0, 1.0)  # same 2026 weighting as the production model
        for name, (fam, factory, feats) in RUNS.items():
            if factory is None:
                pred = test.grid.to_numpy(float)
            else:
                m = factory()
                kw = {"ridge__sample_weight": sw} if hasattr(m, "steps") else {"sample_weight": sw}
                pred = m.fit(tr[feats], tr.position, **kw).predict(test[feats])
            rows.append({"race": key, "run": name, "family": fam, **score(test, pred)})
            if fam == "base":
                misses += attribute(test, pred, key)
    return pd.DataFrame(rows), pd.DataFrame(misses)


def attribute(test, pred, key):
    """Why did each predicted-podium driver miss the podium? First matching cause wins."""
    t = test.assign(pred=pred).sort_values(["pred", "grid"])
    actual = set(test.nsmallest(3, "position").driverCode)
    out = []
    for r in t.head(3).itertuples():
        if r.driverCode in actual:
            continue
        if r.dnf:
            cause = "retired"
        elif r.lap1_pos - r.grid >= 3:
            cause = "lost 3+ places on lap 1"
        elif r.grid > 3:
            cause = "started P4+, model overrated race pace"
        else:
            cause = "started top 3, beaten on pace/strategy"
        out.append({"race": key, "driver": r.driverCode, "grid": r.grid, "finish": r.position, "cause": cause})
    return out


def paired_ci(wf, metric="podium_hits", n=4000, seed=0):
    """Per-run mean delta vs base with a race-level bootstrap 95% CI."""
    piv = wf.pivot(index="race", columns="run", values=metric).astype(float)
    d = piv.sub(piv["Base: Ridge, pre-race features"], axis=0)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    boots = np.nanmean(d.to_numpy()[idx], axis=1)  # a race with constant preds has NaN Spearman
    return pd.DataFrame({"delta": d.mean(), "lo": np.percentile(boots, 2.5, axis=0),
                         "hi": np.percentile(boots, 97.5, axis=0)}, index=d.columns)


def main():
    df = load()
    races = sorted(df[(df.season >= 2023) & df.position.notna()].race_key.unique())
    wf, misses = run(df, races)
    summ = (wf.groupby("run", sort=False)
              .agg(family=("family", "first"), winner=("winner", "mean"), podium_hits=("podium_hits", "mean"),
                   exact=("exact_podium", "mean"), spearman=("spearman", "mean")))
    summ = summ.join(paired_ci(wf).add_prefix("d_hits_")).join(paired_ci(wf, "spearman").add_prefix("d_rho_"))
    pod = df[df.race_key.isin(races) & (df.position <= 3)]
    struct = {"races": len(races),
              "podium_from_grid_top3": float((pod.grid <= 3).mean()),
              "podium_from_grid_top6": float((pod.grid <= 6).mean()),
              "winner_from_pole": float(((pod.position == 1) & (pod.grid == 1)).sum() / len(races))}
    causes = misses.cause.value_counts()
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(), struct, causes, sep="\n\n")
    (DATA / "ablation.json").write_text(json.dumps({
        "summary": summ.reset_index().to_dict("records"), "structure": struct,
        "miss_causes": causes.to_dict(), "misses": misses.to_dict("records")}, indent=1, default=float))


if __name__ == "__main__":
    main()
