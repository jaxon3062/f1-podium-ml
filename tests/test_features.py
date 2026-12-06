"""Leakage checks: in-season features must only use races strictly before the current one."""
import pandas as pd

from f1_ml.model import build


def _race(rnd, order, status="Finished"):
    return [{"season": 2026, "round": rnd, "circuitId": f"c{rnd}", "raceName": "x", "driverId": d,
             "driverCode": d.upper()[:3], "constructorId": "t1" if d in "ab" else "t2", "position": i + 1,
             "grid": i + 1, "status": status if i == 3 else "Finished", "quali_pos": i + 1,
             "Q1": pd.Timedelta(seconds=80 + i), "Q2": None, "Q3": None} for i, d in enumerate(order)]


def test_form_uses_only_previous_races():
    raw = pd.DataFrame(_race(1, ["a", "b", "c", "d"], "Engine") + _race(2, ["d", "c", "b", "a"]))
    fp = pd.DataFrame(columns=["season", "round", "driverCode", "fp_longrun"])
    df = build(raw, fp).set_index(["round", "driverId"])
    assert df.drv_form.loc[(1, "a")] != df.drv_form.loc[(1, "a")]  # NaN: no prior race
    assert df.drv_form.loc[(2, "a")] == 1 and df.drv_form.loc[(2, "d")] == 4
    assert df.team_dnf.loc[(2, "d")] == 0.5 and df.team_dnf.loc[(2, "a")] == 0  # d retired in round 1
    assert abs(df.quali_gap.loc[(1, "b")] - 1.25) < 1e-9  # 81/80 - 1
