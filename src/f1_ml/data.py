"""Fetch race + qualifying results (Jolpica/Ergast via FastF1) and FP long-run pace (FastF1 timing)."""
from pathlib import Path
import time

import fastf1
import fastf1.exceptions
import pandas as pd
import requests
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


def _retry(fn, **kw):
    for wait in (0, 5, 20, 60, 120, 600, 900, 1200):
        time.sleep(wait)
        try:
            return fn(**kw)
        # 429 from Jolpica, or FastF1's own 200 calls/h client-side cap -> back off
        except (fastf1.exceptions.ErgastInvalidRequestError, fastf1.exceptions.RateLimitExceededError):
            continue
    raise RuntimeError(f"Jolpica kept refusing {kw}")


def _weather(lat, lon, start):
    """Open-Meteo hourly weather over the 2 race hours (archive lags ~5 days -> forecast API for recent races)."""
    day = start.strftime("%Y-%m-%d")
    q = dict(latitude=lat, longitude=lon, start_date=day, end_date=day, timezone="GMT",
             hourly="temperature_2m,precipitation,relative_humidity_2m,wind_speed_10m")
    recent = pd.Timestamp.now(tz="UTC") - start < pd.Timedelta(days=7)
    url = "https://api.open-meteo.com/v1/forecast" if recent else "https://archive-api.open-meteo.com/v1/archive"
    h = pd.DataFrame(requests.get(url, params=q, timeout=30).json()["hourly"])
    h = h[pd.to_datetime(h.time).dt.hour.isin([start.hour, start.hour + 1])]
    return {"air_temp": h.temperature_2m.mean(), "rain_mm": h.precipitation.sum(),
            "humidity": h.relative_humidity_2m.mean(), "wind": h.wind_speed_10m.mean()}


def race_extras(seasons=range(2022, 2027)):
    """Per driver-race: lap-1 position, pit stops (count, median duration), race-hour weather. Checkpointed."""
    out = DATA / "extras.parquet"
    have = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["season", "round"])
    done = set(zip(have.season, have["round"]))
    parts = [have]
    for s in seasons:
        sched = _retry(erg.get_race_schedule, season=s)
        for ev in sched.itertuples():
            start = pd.Timestamp(f"{ev.raceDate:%Y-%m-%d} {'13:00:00' if pd.isna(ev.raceTime) else ev.raceTime}"[:19], tz="UTC")
            if (s, ev.round) in done or start > pd.Timestamp.now(tz="UTC"):
                continue
            l1 = _retry(erg.get_lap_times, season=s, round=ev.round, lap_number=1)
            if not l1.content:  # race not run / not published yet
                continue
            d = l1.content[0][["driverId", "position"]].rename(columns={"position": "lap1_pos"})
            ps = _retry(erg.get_pit_stops, season=s, round=ev.round, limit=100)
            if ps.content and len(ps.content[0]):
                p = ps.content[0].assign(dur=lambda x: x.duration.dt.total_seconds())
                d = d.merge(p.groupby("driverId").agg(stops=("stop", "max"), pit_dur=("dur", "median")).reset_index(),
                            how="left")
            d["stops"] = d.get("stops", pd.Series(dtype=float)).fillna(0)
            parts.append(d.assign(season=s, round=ev.round, **_weather(ev.lat, ev.long, start)))
            pd.concat(parts, ignore_index=True).to_parquet(out)  # checkpoint
            print("extras", s, ev.round)
            time.sleep(1.0)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    d = results()
    print(d.groupby("season")["round"].nunique())
    fp_pace(d)
    race_extras()
