import numpy as np
import pandas as pd

P = pd.read_csv("data/processed/predictions.csv",
                parse_dates=["datetime_utc"], index_col="datetime_utc")
P = P[P.horizon == 24].copy()
MODELS = ["persistence", "climatology", "linear", "rf"]

# A) xato yo'nalishi kuzatilgan darajaga qarab (prognoz - kuzatuv)
bins = [0, 25, 50, 100, 150, 1e9]
labels = ["0-25", "25-50", "50-100", "100-150", ">150"]
P["level"] = pd.cut(P["y_true"], bins=bins, labels=labels, include_lowest=True)
bias = pd.DataFrame({m: (P[m] - P["y_true"]).groupby(P["level"], observed=True).mean()
                     for m in MODELS})
bias.insert(0, "n_hours", P.groupby("level", observed=True).size())
print("Mean error (prediction - observed) by observed PM2.5 level, h=24:")
print(bias.round(1).to_string())

# B) chegaradan oshish: recall va precision (soatma-soat, mustaqil hodisalar emas)
rows = []
for label, sub in [("all", P), ("Nov-Mar", P[P["cold"] == 1])]:
    for T in [50, 100, 150]:
        obs = sub["y_true"] > T
        for m in MODELS:
            pred = sub[m] > T
            tp = int((obs & pred).sum())
            fn = int((obs & ~pred).sum())
            fp = int((~obs & pred).sum())
            rows.append({"subset": label, "threshold": T, "model": m,
                         "obs_hours": int(obs.sum()),
                         "recall": tp / (tp + fn) if tp + fn else np.nan,
                         "precision": tp / (tp + fp) if tp + fp else np.nan})
R = pd.DataFrame(rows).round(2)
print("\nExceedance forecasting, h=24:")
print(R.to_string(index=False))
R.to_csv("reports/table3_exceedance_h24.csv", index=False)

# C) qishdagi juda past qiymatlar (sensor xatosi gumoni)
d = pd.read_csv("data/processed/tashkent_hourly_clean.csv",
                parse_dates=["datetime_utc"], index_col="datetime_utc")
cold = np.isin(d.index.month, [11, 12, 1, 2, 3])
low = d[(d["pm25"] < 5) & cold]
print("\nNov-Mar hours with PM2.5 < 5:", len(low), "of", int(d["pm25"][cold].notna().sum()))
print(low["pm25"].groupby(low.index.date).size().sort_values(ascending=False).head(10))
print("\nPM2.5 around 2024-01-10:")
print(d["pm25"]["2024-01-09 12:00":"2024-01-10 12:00"].round(1).to_string())
