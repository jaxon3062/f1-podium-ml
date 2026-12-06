"""Fetch race + qualifying results (Jolpica/Ergast via FastF1) and FP long-run pace (FastF1 timing)."""
from pathlib import Path
import time

import fastf1
import fastf1.exceptions
import pandas as pd
from fastf1.ergast import Ergast

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CACHE = ROOT / "cache"
SEASONS = range(2018, 2027)
TARGET = (2026, 23)  # Abu Dhabi 2026

fastf1.Cache.enable_cache(str(CACHE))
fastf1.set_log_level("ERROR")
erg = Ergast(result_type="pandas", auto_cast=True, limit=100)


def _paged(fn, season):
    """Jolpica caps pages at 100 rows; walk offsets and flatten to one frame."""
    frames, offset = [], 0
    while True:
        for wait in (0, 5, 20, 60, 120):
            time.sleep(wait)
            try:
                r = fn(season=season, offset=offset)
                break
            except fastf1.exceptions.ErgastInvalidRequestError:  # 429 Too Many Requests -> back off
                continue
        else:
            raise RuntimeError(f"Jolpica kept refusing {season} offset {offset}")
        for desc, content in zip(r.description.itertuples(), r.content):
            frames.append(content.assign(season=season, round=desc.round, circuitId=desc.circuitId,
                                         raceName=desc.raceName))
        offset += 100
        if offset >= r.total_results:
            break
        time.sleep(1.0)  # Jolpica burst limit
    # a race can straddle two pages -> same round appears twice; concat handles it
    return pd.concat(frames, ignore_index=True)


def results():
    out = DATA / "results.parquet"
    if out.exists():
        return pd.read_parquet(out)
    rows = []
    for s in SEASONS:
        r = _paged(erg.get_race_results, s)
        q = _paged(erg.get_qualifying_results, s)
        q = q[["season", "round", "circuitId", "raceName", "driverId", "driverCode", "constructorId",
               "position", "Q1", "Q2", "Q3"]].rename(columns={"position": "quali_pos"})
        m = r.merge(q, on=["season", "round", "driverId"], how="outer", suffixes=("", "_q"))
        # the target race has quali rows but no race rows yet: take meta from the quali side
        for c in ["circuitId", "raceName", "driverCode", "constructorId"]:
            m[c] = m[c].fillna(m.pop(c + "_q"))
        rows.append(m)
        print(s, len(r), len(q))
    df = pd.concat(rows, ignore_index=True)
    DATA.mkdir(exist_ok=True)
    df.to_parquet(out)
    return df


def longrun_pace(season, rnd):
    """Median clean-lap time per driver on stints >= 5 laps in FP2 (FP1 on sprint weekends), in % off best driver."""
    ev = fastf1.get_event(season, rnd)
    name = "Practice 2" if ev.EventFormat == "conventional" else "Practice 1"
    try:
        s = fastf1.get_session(season, rnd, name)
        s.load(laps=True, telemetry=False, weather=False, messages=False)
        laps = s.laps.pick_quicklaps(1.07).pick_wo_box()
    except Exception as e:  # missing timing data for a session -> feature is NaN, model handles it
        print("  no FP data", season, rnd, type(e).__name__)
        return pd.DataFrame(columns=["season", "round", "driverCode", "fp_longrun"])
    laps = laps[laps.groupby(["Driver", "Stint"]).LapNumber.transform("size") >= 5]
    med = laps.groupby("Driver").LapTime.median().dt.total_seconds()
    pct = (med / med.min() - 1) * 100
    return pd.DataFrame({"season": season, "round": rnd, "driverCode": pct.index, "fp_longrun": pct.values})


def fp_pace(df):
    out = DATA / "fp_longrun.parquet"
    have = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["season", "round"])
    done = set(zip(have.season, have["round"]))
    todo = sorted({(s, r) for s, r in zip(df.season, df["round"]) if s >= 2022} - done)
    parts = [have]
    for s, r in todo:
        print("FP", s, r)
        parts.append(longrun_pace(s, r))
        pd.concat(parts, ignore_index=True).to_parquet(out)  # checkpoint: download is slow
    return pd.concat(parts, ignore_index=True)



if __name__ == "__main__":
    d = results()
    print(d.groupby("season")["round"].nunique())
    fp_pace(d)
