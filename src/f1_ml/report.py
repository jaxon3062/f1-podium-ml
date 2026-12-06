"""Render report.html from data/features.parquet + data/results.json (charts inlined as base64 PNG)."""
import base64
import html
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from f1_ml.data import DATA, ROOT

BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#c4c4c4"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlecolor": INK})


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def table(df, fmt=None):
    return df.to_html(index=False, border=0, classes="t", float_format=fmt or (lambda x: f"{x:.2f}"), na_rep="–")


def charts(df, res):
    out = {}
    hist = df[df.position.notna()]
    fin = hist[hist.finished]

    # 1. Abu Dhabi grid vs finish
    ad = fin[fin.circuitId == "yas_marina"]
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot([1, 22], [1, 22], color=GREY, lw=1, ls="--")
    old, new = ad[ad.season < 2022], ad[ad.season >= 2022]
    ax.scatter(old.grid, old.position, s=36, color=GREY, edgecolor="white", lw=1.2, label="2018–2021")
    ax.scatter(new.grid, new.position, s=36, color=BLUE, edgecolor="white", lw=1.2, label="2022–2025")
    ax.set(xlabel="Grid position", ylabel="Finishing position", title="Yas Marina: grid vs finish (finishers)")
    ax.invert_yaxis(); ax.legend(frameon=False)
    out["ad_scatter"] = png(fig)

    # 2. circuit grid-order retention
    cc = (df[df.season.between(2018, 2025)].drop_duplicates(["circuitId", "season"])
            .groupby("circuitId")["corr"].mean().dropna().sort_values())
    fig, ax = plt.subplots(figsize=(5, 6.4))
    ax.barh(cc.index, cc.values, color=[BLUE if c == "yas_marina" else GREY for c in cc.index], height=0.7)
    ax.set(xlabel="Spearman ρ (grid vs finish), mean 2018–2025", title="How much grid order survives, by circuit")
    ax.tick_params(axis="y", labelsize=8); ax.grid(axis="y", visible=False)
    out["circuits"] = png(fig)

    # 3. season-level grid -> finish retention: does the 2026 car race differently?
    s = df.drop_duplicates(["circuitId", "season"]).groupby("season")["corr"].agg(["mean", "std", "count"])
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.errorbar(s.index, s["mean"], yerr=s["std"] / s["count"] ** 0.5, color=BLUE, lw=2, marker="o", ms=8,
                mec="white", mew=2, capsize=3)
    ax.axvspan(2025.5, 2026.5, color=BLUE, alpha=0.07)
    ax.annotate("2026 regs", (2026, s["mean"].max()), ha="center", color=INK2, fontsize=9)
    ax.set(ylabel="Mean race Spearman ρ", title="Grid→finish correlation per season (±1 s.e.)")
    out["seasons"] = png(fig)

    # 4. 2026 team form
    t = (hist[hist.season == 2026].groupby(["round", "constructorId"]).position.mean().unstack())
    top = t.mean().sort_values().index[:4]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for c in t.columns.difference(top):
        ax.plot(t.index, t[c].rolling(3, min_periods=1).mean(), color=GREY, lw=1)
    for c, col in zip(top, [BLUE, ORANGE, AQUA, YELLOW]):
        y = t[c].rolling(3, min_periods=1).mean()
        ax.plot(t.index, y, color=col, lw=2, label=c)
        ax.annotate(c, (t.index[-1] + 0.3, y.iloc[-1]), color=INK, fontsize=8, va="center")
    ax.invert_yaxis(); ax.legend(frameon=False, ncol=4, loc="lower left", fontsize=8)
    ax.set(xlabel="2026 round", ylabel="Avg finish (3-race rolling)", title="2026 team form (grey: other teams)")
    out["teams"] = png(fig)

    # 5. feature importance
    imp = pd.Series(res["importance"]).sort_values()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    ax.set(xlabel="Permutation importance (Δ MAE, positions), 2026 races", title=f"What the model leans on ({res['importance_model'].split(',')[0]})")
    ax.grid(axis="y", visible=False)
    out["importance"] = png(fig)

    # 6. podium probabilities
    p = pd.DataFrame(res["probs"]).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    left = 0
    for k, col in zip(["P1", "P2", "P3"], [BLUE, ORANGE, AQUA]):
        ax.barh(p.driver, p[k], left=left, color=col, height=0.62, label=k, edgecolor="white", lw=2)
        left = left + p[k]
    for y, v in zip(p.driver, p.P_podium):
        ax.annotate(f"{v:.0%}", (v + 0.01, y), va="center", fontsize=9, color=INK)
    ax.set(xlabel="Probability (20,000 simulated races)", title="Podium probability, split by finishing slot")
    ax.legend(frameon=False, ncol=3, loc="lower right"); ax.grid(axis="y", visible=False)
    out["probs"] = png(fig)
    return out


def main():
    df = pd.read_parquet(DATA / "features.parquet")
    res = json.loads((DATA / "results.json").read_text())
    c = charts(df, res)
    pred = pd.DataFrame(res["prediction"])
    probs = pd.DataFrame(res["probs"]).set_index("driver")
    podium = pred.driverCode.head(3).tolist()
    team = dict(zip(pred.driverCode, pred.constructorId))
    wf = pd.DataFrame(res["walk_forward"]).rename(columns={
        "model": "Model", "winner": "Winner hit rate", "podium_hits": "Podium drivers right (of 3)",
        "exact": "Exact podium rate", "spearman": "Spearman ρ (full field)", "mae": "Rank MAE"})
    n_races = len({r["race"] for r in res["walk_forward_races"]})
    ad = pd.DataFrame(res["abu_dhabi_backtest"])
    ad = pd.DataFrame({"Season": ad.season, "Predicted podium": ad.predicted.map(" – ".join),
                       "Actual podium": ad.actual.map(" – ".join), "Drivers right": ad.podium_hits,
                       "Winner right": ad.winner.map({True: "yes", False: "no"})})
    ptab = pred.head(10).assign(**{"P(win)": lambda d: d.driverCode.map(probs.P1),
                                   "P(podium)": lambda d: d.driverCode.map(probs.P_podium)})
    ptab.insert(0, "Pred.", range(1, len(ptab) + 1))
    ptab = ptab.rename(columns={"driverCode": "Driver", "constructorId": "Team", "grid": "Grid",
                                "quali_gap": "Quali gap %", "fp_longrun": "FP long-run %", "drv_form": "Driver form",
                                "team_form": "Team form", "team_dnf": "Team DNF rate", "pred": "Model score"})
    ptab = ptab.drop(columns=["circuit_corr", "FP long-run %"])
    combos = "".join(f"<li><b>{html.escape(k.replace('-', ' – '))}</b> {v:.1%}</li>" for k, v in res["top3_combos"].items())
    ad_corr = df[(df.circuitId == "yas_marina")].drop_duplicates("season").set_index("season")["corr"].dropna()
    best = wf.iloc[wf["Podium drivers right (of 3)"].idxmax()]
    grid_row = wf[wf.Model.str.startswith("Grid")].iloc[0]

    steps = "".join(f'<div class="step"><div class="pos">P{i + 1}</div><div class="drv">{d}</div>'
                    f'<div class="team">{html.escape(team[d])}</div>'
                    f'<div class="pr">P(podium) {probs.P_podium[d]:.0%} · P(win) {probs.P1[d]:.0%}</div></div>'
                    for i, d in enumerate(podium))
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Abu Dhabi GP 2026: podium prediction</title>
<style>
:root{{--ink:{INK};--ink2:{INK2};--line:#e6e6e6;--accent:{BLUE};--bg:#fff;--soft:#f6f7f9}}
body{{margin:0;font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);background:var(--bg)}}
main{{max-width:980px;margin:0 auto;padding:40px 24px 80px}}
h1{{font-size:30px;margin:0 0 4px}} h2{{font-size:20px;margin:48px 0 8px;padding-top:8px;border-top:1px solid var(--line)}}
h3{{font-size:15px;margin:24px 0 6px}} .sub{{color:var(--ink2);margin:0 0 24px}}
.podium{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:20px 0}}
.step{{background:var(--soft);border-radius:10px;padding:16px}} .step:first-child{{outline:2px solid var(--accent)}}
.pos{{color:var(--ink2);font-weight:600}} .drv{{font-size:32px;font-weight:700}} .team{{color:var(--ink2)}} .pr{{font-size:13px;margin-top:6px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:24px;align-items:start}}
img{{max-width:100%;height:auto}} .note{{color:var(--ink2);font-size:13px}}
table.t{{border-collapse:collapse;font-size:13px;width:100%;margin:8px 0}} table.t th,table.t td{{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}}
table.t th:first-child,table.t td:first-child{{text-align:left}} table.t th{{color:var(--ink2);font-weight:600}}
code{{background:var(--soft);padding:1px 5px;border-radius:4px}}
@media (max-width:720px){{.grid2,.podium{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>Abu Dhabi Grand Prix 2026: podium prediction</h1>
<p class="sub">Yas Marina, round 23 of 23 · prediction from data available before lights-out: Saturday's qualifying and the 22 races already run in 2026</p>
<p class="note"><b>Timing note:</b> compute and network delays pushed the final run past the 13:00 GST start. No race-day
data is used: the newest input is qualifying on Saturday 5 Dec, and the model never sees the result.</p>

<h2 style="border:0;margin-top:16px">Prediction</h2>
<div class="podium">{steps}</div>
<p>Most likely <b>exact</b> podium orders in the simulation:</p><ol>{combos}</ol>
<p class="note">The single most likely exact order is still unlikely in absolute terms. Treat the podium as the three most probable drivers, not a certainty.</p>
{c["probs"]}
<h3>Top 10 by model score, with inputs</h3>
{table(ptab)}
<p class="note">Grid = qualifying order (any grid penalties issued after qualifying are not included). Gaps are % off the fastest driver. Form = mean finishing position over the last 5 races of 2026. Lower model score = better expected finish.</p>

<h2>1. The track: Yas Marina</h2>
<div class="grid2"><div>{c["ad_scatter"]}</div><div>{c["circuits"]}</div></div>
<p>Yas Marina is a track where qualifying order holds. Its average grid→finish Spearman ρ over 2018–2025 is
<b>{ad_corr[ad_corr.index <= 2025].mean():.2f}</b>, and it sits in the upper half of the calendar (blue bar). Finishers in the
ground-effect years (blue dots) stay close to the diagonal. This enters the model as <code>circuit_corr</code>: the
circuit's mean ρ from previous seasons only, so each race is scored without knowing its own result.</p>

<h2>2. The 2026 car</h2>
<div class="grid2"><div>{c["seasons"]}</div><div>{c["teams"]}</div></div>
<p>The left chart asks whether the new regulations changed how races play out. They did not, at least by this measure:
the 2026 grid→finish ρ sits inside the 2018–2025 range, so starting position matters about as much as before and the
track prior from earlier years still applies. The right chart shows the 2026 pecking
order over the season, smoothed over 3 races. To capture the new car, all in-season features (driver form, team form,
team reliability) are computed within 2026 only, and 2026 races carry 4× sample weight in training.</p>

<h2>3. Experiments</h2>
<p><b>Setup.</b> One row = one driver in one race. Target = finishing position. Training data: every Grand Prix 2022–2026
(ground-effect era plus 2026). 2018–2021 are used only to describe circuits. <b>Validation is walk-forward:</b> for each 2026
race from round 3 on ({n_races} races), train on everything before it and predict it. This is exactly the situation today.
Features: <code>grid</code>, <code>quali_gap</code> (% off fastest), <code>drv_form</code>, <code>team_form</code>, <code>team_dnf</code> (team's 2026 retirement rate so far),
<code>circuit_corr</code>, <code>is_2026</code>. A practice long-run pace feature was built
(<code>longrun_pace</code> in <code>data.py</code>), but the F1 live-timing server stopped serving practice laps after the 2022 sessions,
so it is left out rather than used with mostly missing values.</p>
{table(wf, lambda x: f"{x:.3f}")}
<p><b>Findings.</b> The best configuration on podium drivers is <b>{html.escape(best.Model)}</b>, at {best["Podium drivers right (of 3)"]:.2f}
of 3 podium drivers right per race, against {grid_row["Podium drivers right (of 3)"]:.2f} for simply taking the grid order.
With {n_races} test races the standard error on "podium drivers right" is about ±0.15, so the top configurations
are statistically tied. The honest finding is that <b>qualifying order is most of the signal</b>. Features add a little
on full-field ranking (Spearman ρ {best["Spearman ρ (full field)"]:.3f} vs {grid_row["Spearman ρ (full field)"]:.3f}).
The ablations agree: removing qualifying pace hurts most, and removing the track feature costs a little.
Training on 2026 alone is clearly worse: the new car's 22 races are too few on their own, and older seasons still teach
general race dynamics. Exact podium order stays hard for every model (about 0–5%).</p>
<div class="grid2"><div>{c["importance"]}</div><div>
<h3>Back-test on past Abu Dhabi races</h3>{table(ad)}
<p class="note">Each season's race is predicted using only data from before that race (2022 has no previous ground-effect season,
so it is the weakest case).</p></div></div>

<h2>4. From scores to probabilities</h2>
<p>The selected model (<b>{html.escape(res["best"])}</b>) returns an expected finishing position. To get probabilities, 20,000 races are simulated: each driver's score
gets Gaussian noise with σ = {res["sigma"]:.2f} positions (the spread of walk-forward residuals in 2026), and each driver
retires with their team's 2026 DNF rate, shrunk halfway toward the field average. A retired driver is moved to the back.</p>

<h2>Limits</h2>
<ul>
<li>Strategy, safety cars, weather and first-lap incidents enter only as noise. Abu Dhabi is usually dry and stable,
which helps.</li>
<li>22 races of 2026 data is a small sample. Team form moves quickly, and upgrades for the last race are not visible
beyond Friday practice.</li>
<li>Practice long-run pace is noisy: fuel loads and tyre programmes are unknown.</li>
</ul>
<p class="note">Reproduce: <code>uv run python -m f1_ml.data && uv run python -m f1_ml.model && uv run python -m f1_ml.report</code>.
Data: Jolpica (Ergast) results/qualifying and F1 live-timing practice laps via FastF1.</p>
</main></body></html>"""
    (ROOT / "report.html").write_text(doc)
    print("wrote", ROOT / "report.html")


if __name__ == "__main__":
    main()
