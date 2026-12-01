import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from splits import walk_forward

HORIZONS = [1, 24, 72]
MODELS = ["persistence", "climatology", "linear", "rf", "xgb"]

df = pd.read_csv("data/processed/features.csv",
                 parse_dates=["datetime_utc"], index_col="datetime_utc")
feat_cols = [c for c in df.columns if not c.startswith("y_h") and c != "season"]


def make_models():
    return {
        "linear": make_pipeline(StandardScaler(), LinearRegression()),
        "rf": RandomForestRegressor(n_estimators=150, min_samples_leaf=10,
                                    max_features=0.5, n_jobs=-1, random_state=42),
        "xgb": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                            tree_method="hist", n_jobs=-1, random_state=42),
    }


def climatology(h, train_mask, test_mask):
    tt = (df.index + pd.Timedelta(hours=h)).tz_convert("Asia/Tashkent")
    key = pd.Series((tt.month * 100 + tt.hour).to_numpy(), index=df.index)
    ytr = df.loc[train_mask, f"y_h{h}"]
    table = ytr.groupby(key[train_mask]).mean()
    return key[test_mask].map(table).fillna(ytr.mean()).to_numpy()


preds = []
for h in HORIZONS:
    ycol = f"y_h{h}"
    ok = df[feat_cols + [ycol]].notna().all(axis=1).to_numpy()
    for s, tr, te in walk_forward(df.index):
        trm, tem = tr & ok, te & ok
        Xtr, ytr = df.loc[trm, feat_cols], df.loc[trm, ycol]
        Xte, yte = df.loc[tem, feat_cols], df.loc[tem, ycol]
        out = pd.DataFrame({"horizon": h, "fold": f"{s}/{str(s + 1)[2:]}",
                            "y_true": yte.to_numpy(),
                            "cold": df.loc[tem, "cold_season"].to_numpy()}, index=Xte.index)
        out["persistence"] = Xte["pm25_now"].to_numpy()
        out["climatology"] = climatology(h, trm, tem)
        for name, model in make_models().items():
            t0 = time.time()
            model.fit(Xtr, ytr)
            out[name] = np.clip(model.predict(Xte), 0, None)
            print(f"h={h:>2} fold {s}/{str(s + 1)[2:]} {name:<6} "
                  f"train {len(Xtr)} test {len(Xte)}  {time.time() - t0:.0f}s", flush=True)
        preds.append(out)

P = pd.concat(preds)
P.to_csv("data/processed/predictions.csv")


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


for h in HORIZONS:
    Ph = P[P.horizon == h]
    Pc = Ph[Ph.cold == 1]
    print(f"\n=========== horizon {h} h ===========")
    per_fold = pd.DataFrame({m: {f: mae(g.y_true, g[m]) for f, g in Ph.groupby("fold")}
                             for m in MODELS}).T
    per_fold["pooled"] = [mae(Ph.y_true, Ph[m]) for m in MODELS]
    print("MAE per fold:")
    print(per_fold.round(1).to_string())
    summ = pd.DataFrame({m: {
        "MAE": mae(Ph.y_true, Ph[m]), "RMSE": rmse(Ph.y_true, Ph[m]),
        "MAE_NovMar": mae(Pc.y_true, Pc[m]), "RMSE_NovMar": rmse(Pc.y_true, Pc[m]),
    } for m in MODELS}).T
    print("\nPooled (all test hours, and Nov-Mar only):")
    print(summ.round(1).to_string())
