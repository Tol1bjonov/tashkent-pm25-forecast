import numpy as np
import pandas as pd

from splits import walk_forward

HORIZONS = [1, 24, 72]
LAGS = [1, 2, 3, 6, 12, 24, 48, 168]
WINDOWS = [6, 24, 72, 168]

df = pd.read_csv("data/processed/tashkent_hourly_clean.csv",
                 parse_dates=["datetime_utc"], index_col="datetime_utc")

# setka uzluksiz va soatma-soat bo'lsa, shift(n) aynan n soat degani
steps = df.index.to_series().diff().dropna()
assert (steps == pd.Timedelta(hours=1)).all(), "setka uzluksiz emas"
print("was_spike:", int(df["was_spike"].sum()), "(kutilgan: 20)")

p = df["pm25"]
X = pd.DataFrame(index=df.index)

# PM2.5 tarixi (faqat t va undan oldingi)
X["pm25_now"] = p
for l in LAGS:
    X[f"pm25_lag{l}"] = p.shift(l)
for w in WINDOWS:
    X[f"pm25_mean{w}"] = p.rolling(w, min_periods=int(w * 0.6)).mean()
X["pm25_max24"] = p.rolling(24, min_periods=15).max()
X["pm25_std24"] = p.rolling(24, min_periods=15).std()

# ob-havo (faqat t momentdagi kuzatuv)
t = df["temperature_2m"]
X["temp"] = t
X["rh"] = df["relative_humidity_2m"]
X["pressure"] = df["surface_pressure"]
X["wind"] = df["wind_speed_10m"]
wd = np.deg2rad(df["wind_direction_10m"])
X["wind_sin"] = np.sin(wd)
X["wind_cos"] = np.cos(wd)
X["precip"] = df["precipitation"]
X["cloud"] = df["cloud_cover"]
X["temp_d24"] = t - t.shift(24)
X["pressure_d24"] = df["surface_pressure"] - df["surface_pressure"].shift(24)
X["wind_mean24"] = df["wind_speed_10m"].rolling(24, min_periods=18).mean()
X["precip_sum24"] = df["precipitation"].rolling(24, min_periods=18).sum()

# kalendar (Toshkent vaqti)
loc = df.index.tz_convert("Asia/Tashkent")
hour = loc.hour.to_numpy()
doy = loc.dayofyear.to_numpy()
dow = loc.dayofweek.to_numpy()
month = loc.month.to_numpy()
X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
X["dow"] = dow
X["is_weekend"] = (dow >= 5).astype(int)
X["cold_season"] = np.isin(month, [11, 12, 1, 2, 3]).astype(int)

# target'lar va mavsum (mavsum faqat bo'lish uchun, feature emas)
Y = pd.DataFrame({f"y_h{h}": p.shift(-h) for h in HORIZONS}, index=df.index)
out = pd.concat([X, Y], axis=1)
out["season"] = np.where(df.index.month >= 7, df.index.year, df.index.year - 1)
out.to_csv("data/processed/features.csv")

# leakage tekshiruvi: lag va target smenasi to'g'rimi
rng = np.random.default_rng(0)


def same(a, b):
    return (np.isnan(a) and np.isnan(b)) or a == b


for i in rng.integers(200, len(out) - 200, 500):
    assert same(out["pm25_lag24"].iloc[i], p.iloc[i - 24])
    assert same(out["pm25_lag168"].iloc[i], p.iloc[i - 168])
    assert same(out["y_h24"].iloc[i], p.iloc[i + 24])
    assert same(out["y_h72"].iloc[i], p.iloc[i + 72])
print("leakage-tekshiruv o'tdi")

# namunalar soni
feat_cols = list(X.columns)
print("\nfeature soni:", len(feat_cols))
for h in HORIZONS:
    ok = out[feat_cols + [f"y_h{h}"]].notna().all(axis=1)
    print(f"h={h:>2}: to'liq namunalar {int(ok.sum())} / {len(out)} ({ok.mean():.1%})")

ok24 = out[feat_cols + ["y_h24"]].notna().all(axis=1)
m = ok24.to_numpy()
cold = (out["cold_season"] == 1).to_numpy()
print("\nWalk-forward foldlar (h=24, to'liq namunalar):")
for s, tr, te in walk_forward(out.index):
    print(f"test {s}/{str(s + 1)[2:]}: train {int((tr & m).sum()):>6} | "
          f"test {int((te & m).sum()):>5} (shundan Nov-Mar: {int((te & m & cold).sum())})")

# harorat oraliqlari bo'yicha soatlar soni (3-rasm uchun)
bins = pd.cut(df["temperature_2m"], bins=range(-20, 45, 5))
print("\nHarorat oraliqlari:")
print(df.assign(bin=bins).groupby("bin", observed=True)
        .agg(hours=("temperature_2m", "size"), valid_pm25=("pm25", "count")))
