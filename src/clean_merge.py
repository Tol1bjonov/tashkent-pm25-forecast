import pandas as pd

raw = pd.read_csv("data/raw/pm25_tashkent_hourly.csv", parse_dates=["datetime_utc"])
w = pd.read_csv("data/raw/weather_tashkent_hourly.csv", parse_dates=["datetime_utc"])

s = raw.set_index("datetime_utc")["pm25"]
grid = pd.date_range(s.index.min(), s.index.max(), freq="h")
s = s.reindex(grid)
s.index.name = "datetime_utc"
df = pd.DataFrame({"pm25_raw": s})

# 1-2) nol va yakka sakrashlar
med = s.rolling(13, center=True, min_periods=5).median()
df["was_zero"] = s == 0
df["was_spike"] = (s > 300) & (s > 4 * med)
clean = s.mask(df["was_zero"] | df["was_spike"])

# 3) faqat <= 6 soatlik bo'shliqlarni interpolatsiya qilish
na = clean.isna()
run_id = (na != na.shift()).cumsum()
run_len = na.groupby(run_id).transform("sum")
short = na & (run_len <= 6)
interp = clean.interpolate(limit_area="inside")
filled = clean.copy()
filled[short] = interp[short]
df["pm25"] = filled
df["was_interpolated"] = short & filled.notna()

# 4) ob-havo va mahalliy vaqt
df = df.join(w.set_index("datetime_utc"), how="left")
df["datetime_local"] = df.index.tz_convert("Asia/Tashkent")
df.to_csv("data/processed/tashkent_hourly_clean.csv")

# hisobot
print("grid:", len(df), "| valid raw:", int(df.pm25_raw.notna().sum()),
      "| valid clean:", int(df.pm25.notna().sum()))
print("zeros->NaN:", int(df.was_zero.sum()), "| spikes->NaN:", int(df.was_spike.sum()),
      "| interpolated:", int(df.was_interpolated.sum()))
print("weather NaN:", int(df["temperature_2m"].isna().sum()))

print("\nFlagged spikes:")
print(pd.DataFrame({"raw": s[df.was_spike], "local_median": med[df.was_spike]}).to_string())

print("\nMonthly PM2.5 (all years):")
print(df["pm25"].groupby(df.index.month).agg(["mean", "median", "count"]).round(1))

print("\nMean PM2.5 by local hour:")
print(df["pm25"].groupby(df["datetime_local"].dt.hour).mean().round(1).to_dict())
