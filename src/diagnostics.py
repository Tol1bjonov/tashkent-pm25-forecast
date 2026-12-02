import numpy as np
import pandas as pd

P = pd.read_csv("data/processed/predictions.csv",
                parse_dates=["datetime_utc"], index_col="datetime_utc")
P = P[P.horizon == 24]

# 1) kalibrovka: PROGNOZ darajasi bo'yicha guruhlash
bins = [0, 25, 50, 75, 100, 1e9]
labels = ["0-25", "25-50", "50-75", "75-100", ">100"]
for m in ["persistence", "linear", "rf"]:
    lvl = pd.cut(P[m], bins=bins, labels=labels, include_lowest=True)
    g = pd.DataFrame({"pred": P[m], "obs": P["y_true"],
                      "obs_gt100": P["y_true"] > 100}).groupby(lvl, observed=True).agg(
        n=("obs", "size"), mean_pred=("pred", "mean"),
        mean_obs=("obs", "mean"), share_obs_gt100=("obs_gt100", "mean"))
    print(f"\nCalibration, {m}, h=24 (grouped by PREDICTED level):")
    print(g.round(2).to_string())

# 2) bir xil qiymat >= 4 soat ketma-ket (xom ma'lumotda)
d = pd.read_csv("data/processed/tashkent_hourly_clean.csv",
                parse_dates=["datetime_utc"], index_col="datetime_utc")
s = d["pm25_raw"]
grp = (s.ne(s.shift()) | s.isna()).cumsum()
info = pd.DataFrame({"v": s, "g": grp}).dropna()
r = info.groupby("g").agg(value=("v", "first"), hours=("v", "size"))
r["start"] = info.reset_index().groupby("g")["datetime_utc"].first()
flat = r[r.hours >= 4].sort_values("hours", ascending=False)
print("\nFlat runs (same value >= 4 h):", len(flat),
      "| of them with value < 5:", int((flat.value < 5).sum()))
print(flat.head(12).to_string())

# 3) past qiymatli kunlar (Toshkent vaqti) va ob-havo
cold = np.isin(d.index.month, [11, 12, 1, 2, 3])
day = d.index.tz_convert("Asia/Tashkent").date
x = d[cold].copy()
x["low"] = x["pm25"] < 5
x["day"] = day[cold]
agg = x.groupby("day").agg(low_hours=("low", "sum"), pm25_mean=("pm25", "mean"),
                           precip_mm=("precipitation", "sum"),
                           wind_ms=("wind_speed_10m", "mean"),
                           rh=("relative_humidity_2m", "mean"))
print("\nNov-Mar days with >= 6 low hours:")
print(agg[agg.low_hours >= 6].round(1).to_string())
print("\nTypical Nov-Mar day (median):")
print(agg[["pm25_mean", "precip_mm", "wind_ms", "rh"]].median().round(1).to_string())
