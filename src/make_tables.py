import numpy as np
import pandas as pd

P = pd.read_csv("data/processed/predictions.csv",
                parse_dates=["datetime_utc"], index_col="datetime_utc")
MODELS = ["persistence", "climatology", "linear", "rf", "xgb"]

parts = []
for h in [1, 24, 72]:
    for label, sub in [("all", P[P.horizon == h]),
                       ("Nov-Mar", P[(P.horizon == h) & (P.cold == 1)])]:
        rows = {}
        for m in MODELS:
            e = sub[m] - sub["y_true"]
            rows[m] = {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean())}
        t = pd.DataFrame(rows).T
        t["MAE_vs_persistence_pct"] = 100 * (t["MAE"] / t.loc["persistence", "MAE"] - 1)
        t.insert(0, "n", len(sub))
        t.insert(0, "subset", label)
        t.insert(0, "horizon_h", h)
        parts.append(t.reset_index().rename(columns={"index": "model"}))
T = pd.concat(parts).round(2)
T.to_csv("reports/table1_main_results.csv", index=False)
print(T.to_string(index=False))

rows = []
for (h, f), g in P.groupby(["horizon", "fold"]):
    r = {"horizon_h": h, "fold": f, "n": len(g)}
    for m in MODELS:
        r[m] = (g[m] - g["y_true"]).abs().mean()
    rows.append(r)
F = pd.DataFrame(rows).round(2)
F.to_csv("reports/table2_fold_mae.csv", index=False)
print()
print(F.to_string(index=False))
