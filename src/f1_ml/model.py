"""Feature engineering, walk-forward experiments and the Abu Dhabi 2026 podium prediction."""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1_ml.data import DATA, TARGET, results

# fp_longrun excluded: F1 live-timing refused FP downloads on race day (only 2022 fetched)
FEATURES = ["grid", "quali_gap", "drv_form", "team_form", "team_dnf",
            "circuit_corr", "is_2026"]
RNG = np.random.default_rng(2026)


def build(df, fp):
    df = df.copy()
    df["position"] = pd.to_numeric(df["position"], errors="coerce")
    st = df["status"].fillna("").astype(str)
    df["finished"] = st.eq("Finished") | st.str.startswith("+") | st.eq("Lapped")
    df["dnf"] = (~df["finished"]) & df["position"].notna()
    field = df.groupby(["season", "round"]).driverId.transform("size")
    df["grid"] = pd.to_numeric(df["grid"], errors="coerce")
    df.loc[df.grid.eq(0), "grid"] = field  # pit-lane start
    df["grid"] = df["grid"].fillna(df["quali_pos"])  # target race: grid = qualifying order
    best = df[["Q1", "Q2", "Q3"]].apply(lambda c: pd.to_timedelta(c).dt.total_seconds()).min(axis=1)
    df["quali_gap"] = (best / best.groupby([df.season, df["round"]]).transform("min") - 1) * 100
    df = df.merge(fp.astype({"fp_longrun": float}), on=["season", "round", "driverCode"], how="left")
    df = df.sort_values(["season", "round"]).reset_index(drop=True)

    # in-season form, only from races strictly before this one
    g = df.groupby(["season", "driverId"]).position
    df["drv_form"] = g.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    t = (df.groupby(["season", "round", "constructorId"])
           .agg(tpos=("position", "mean"), tdnf=("dnf", "mean")).reset_index()
           .sort_values(["season", "round"]))
    tg = t.groupby(["season", "constructorId"])
    t["team_form"] = tg.tpos.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    t["team_dnf"] = tg.tdnf.transform(lambda s: s.shift(1).expanding().mean())
    df = df.merge(t[["season", "round", "constructorId", "team_form", "team_dnf"]],
                  on=["season", "round", "constructorId"], how="left")

    # track character: how strongly grid order survives to the flag at this circuit, prior seasons only
    c = (df[df.finished].groupby(["circuitId", "season"])
           .apply(lambda d: spearmanr(d.grid, d.position).statistic, include_groups=False)
           .rename("corr").reset_index())
    # include un-run races (no corr yet) so they still get the prior-season mean
    c = (df[["circuitId", "season"]].drop_duplicates().merge(c, how="left").sort_values("season"))
    c["circuit_corr"] = c.groupby("circuitId")["corr"].transform(lambda s: s.shift(1).expanding().mean())
    df = df.merge(c[["circuitId", "season", "circuit_corr", "corr"]], on=["circuitId", "season"], how="left")
    df["is_2026"] = (df.season == 2026).astype(int)
    df["race_key"] = df.season * 100 + df["round"]
    return df


class Ensemble(RegressorMixin, BaseEstimator):
    """Mean of Ridge and GBM predictions."""

    def fit(self, X, y, sample_weight=None):
        self.parts_ = [make("ridge").fit(X, y, ridge__sample_weight=sample_weight),
                       make("gbm").fit(X, y, sample_weight=sample_weight)]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.parts_], axis=0)


def make(kind):
    if kind == "ens":
        return Ensemble()
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(1.0))
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_depth=3,
                                         min_samples_leaf=20, l2_regularization=1.0, random_state=0)


EXPERIMENTS = {  # name: (model, feature set, training years, weight on 2026 rows)
    "Grid order (baseline)": ("grid", None, None, None),
    "Driver form only (baseline)": ("form", None, None, None),
    "Ridge, all features": ("ridge", FEATURES, 2022, 4.0),
    "Ridge+GBM ensemble, x4": ("ens", FEATURES, 2022, 4.0),
    "GBM, 2022-26 unweighted": ("gbm", FEATURES, 2022, 1.0),
    "GBM, 2022-26, 2026 rows x4": ("gbm", FEATURES, 2022, 4.0),
    "GBM, 2026 only": ("gbm", FEATURES, 2026, 1.0),
    "GBM x4, no track feature": ("gbm", [f for f in FEATURES if f != "circuit_corr"], 2022, 4.0),
    "GBM x4, no quali pace": ("gbm", [f for f in FEATURES if f not in ("quali_gap", "grid")], 2022, 4.0),
}


def fit_predict(df, train_mask, test, spec):
    kind, feats, start, w = spec
    if kind == "grid":
        return test.grid.to_numpy(float), None
    if kind == "form":
        return test.drv_form.fillna(test.grid).to_numpy(float), None
    tr = df[train_mask & (df.season >= start) & df.position.notna()]
    feats = [f for f in feats if tr[f].notna().any()]  # HGB cannot bin an all-NaN column
    m = make(kind)
    sw = np.where(tr.season == 2026, w, 1.0)
    m.fit(tr[feats], tr.position, **({"ridge__sample_weight": sw} if kind == "ridge" else {"sample_weight": sw}))
    m.feats_ = feats
    return m.predict(test[feats]), m


def score(test, pred):
    order = test.assign(pred=pred).sort_values(["pred", "grid"])
    actual = test.sort_values("position")
    p3, a3 = list(order.driverCode[:3]), list(actual.driverCode[:3])
    return {"winner": p3[0] == a3[0], "podium_hits": len(set(p3) & set(a3)), "exact_podium": p3 == a3,
            "spearman": spearmanr(test.position, pred).statistic, "mae": np.abs(test.position - pd.Series(pred, index=test.index).rank()).mean()}


def walk_forward(df, races):
    rows, resid = [], {n: [] for n in EXPERIMENTS}
    for key in races:
        test = df[df.race_key == key]
        for name, spec in EXPERIMENTS.items():
            pred, _ = fit_predict(df, df.race_key < key, test, spec)
            rows.append({"race": key, "model": name, **score(test, pred)})
            resid[name] += list(test.position - pred)
    return pd.DataFrame(rows), resid


def monte_carlo(target, pred, sigma, n=20000):
    # DNF chance: team's 2026 rate, shrunk toward the field rate (few races per team)
    p_dnf = (0.5 * target.team_dnf.fillna(target.team_dnf.mean()) + 0.5 * target.team_dnf.mean()).to_numpy()
    sims = pred[None, :] + RNG.normal(0, sigma, (n, len(pred)))
    sims += (RNG.random((n, len(pred))) < p_dnf) * 100
    ranks = sims.argsort(axis=1)
    codes = target.driverCode.to_numpy()
    p = pd.DataFrame({f"P{k + 1}": pd.Series(codes[ranks[:, k]]).value_counts() / n for k in range(3)}).fillna(0)
    p["P_podium"] = p.sum(axis=1)
    top3 = pd.Series(["-".join(codes[r[:3]]) for r in ranks]).value_counts(normalize=True).head(5)
    return p.sort_values("P_podium", ascending=False), top3


def main():
    raw = results()
    df = build(raw, pd.read_parquet(DATA / "fp_longrun.parquet"))
    tkey = TARGET[0] * 100 + TARGET[1]
    target = df[df.race_key == tkey].copy()
    hist = df[df.race_key < tkey]
    assert len(target) == 22 and target.position.isna().all(), "target race should be un-run with 22 qualifiers"
    assert target.circuit_corr.notna().all() and target.drv_form.notna().all()

    races_2026 = sorted(hist[(hist.season == 2026) & (hist["round"] >= 3)].race_key.unique())
    wf, resid = walk_forward(hist, races_2026)
    summary = (wf.groupby("model", sort=False)
                 .agg(winner=("winner", "mean"), podium_hits=("podium_hits", "mean"),
                      exact=("exact_podium", "mean"), spearman=("spearman", "mean"), mae=("mae", "mean")))
    print(summary.round(3))
    # pick the configuration with most podium drivers right; Spearman breaks ties
    best = summary.sort_values(["podium_hits", "spearman"], ascending=False).index[0]
    learned = best if EXPERIMENTS[best][0] not in ("grid", "form") else "Ridge, all features"
    print("best:", best)
    sigma = float(np.std(resid[best]))

    # Abu Dhabi back-test: each past Yas Marina race predicted from data before it
    ad = []
    for key in sorted(hist[(hist.circuitId == "yas_marina") & (hist.season >= 2022)].race_key.unique()):
        test = hist[hist.race_key == key]
        pred, _ = fit_predict(hist, hist.race_key < key, test, EXPERIMENTS[best])
        o = test.assign(pred=pred).sort_values(["pred", "grid"])
        ad.append({"season": key // 100, "predicted": list(o.driverCode[:3]),
                   "actual": list(test.sort_values("position").driverCode[:3]), **score(test, pred)})

    pred, _ = fit_predict(df, df.race_key < tkey, target, EXPERIMENTS[best])
    _, model = fit_predict(df, df.race_key < tkey, target, EXPERIMENTS[learned])
    imp = permutation_importance(model, hist[hist.season == 2026][model.feats_], hist[hist.season == 2026].position,
                                 n_repeats=5, random_state=0, scoring="neg_mean_absolute_error")
    probs, top3 = monte_carlo(target, pred, sigma)
    target = target.assign(pred=pred).sort_values(["pred", "grid"])
    print(target[["driverCode", "constructorId", "grid", "pred"]].head(8).to_string())
    print(probs.head(6).round(3), top3, sep="\n")

    out = {
        "sigma": sigma, "walk_forward": summary.reset_index().to_dict("records"),
        "walk_forward_races": wf.to_dict("records"),
        "abu_dhabi_backtest": ad,
        "best": best, "importance_model": learned,
        "importance": dict(zip(model.feats_, imp.importances_mean)),
        "prediction": target[["driverCode", "constructorId", "grid", "quali_gap", "fp_longrun", "drv_form",
                              "team_form", "team_dnf", "circuit_corr", "pred"]].to_dict("records"),
        "probs": probs.reset_index(names="driver").to_dict("records"),
        "top3_combos": top3.to_dict(),
    }
    (DATA / "results.json").write_text(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o), indent=1))
    df.to_parquet(DATA / "features.parquet")


if __name__ == "__main__":
    main()
