"""Miss attribution: each predicted-podium driver who missed gets exactly one cause, in priority order."""
import pandas as pd

from f1_ml.ablation import attribute


def test_attribute_causes():
    test = pd.DataFrame({
        "driverCode": ["A", "B", "C", "D", "E", "F", "G"],
        "grid":       [1, 2, 5, 3, 4, 6, 7],
        "lap1_pos":   [1, 6, 5, 3, 4, 6, 7],
        "position":   [20, 8, 9, 1, 2, 3, 4],
        "dnf":        [1.0, 0, 0, 0, 0, 0, 0],
    })
    pred = [1, 2, 3, 4, 5, 6, 7]  # model picks A, B, C; actual podium is D, E, F
    out = pd.DataFrame(attribute(test, pred, 1)).set_index("driver").cause
    assert out.to_dict() == {"A": "retired", "B": "lost 3+ places on lap 1",
                             "C": "started P4+, model overrated race pace"}
    test.loc[2, "grid"] = 3  # C started top 3 but simply finished behind
    assert attribute(test, pred, 1)[2]["cause"] == "started top 3, beaten on pace/strategy"
