"""Fetch race + qualifying results (Jolpica/Ergast via FastF1)."""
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



if __name__ == "__main__":
    d = results()
    print(d.groupby("season")["round"].nunique())
