import pandas as pd

df = pd.read_csv("data/raw/pm25_tashkent_hourly.csv", parse_dates=["datetime_utc"])
s = df.set_index("datetime_utc")["pm25"]
full = pd.date_range(s.index.min(), s.index.max(), freq="h")
s = s.reindex(full)

print("grid hours:", len(full), "| valid:", int(s.notna().sum()), f"({s.notna().mean():.1%})")
print("zeros:", int((s == 0).sum()), "| >300:", int((s > 300).sum()), "| >500:", int((s > 500).sum()))

print("\nTop 10 values:")
print(s.nlargest(10))

print("\nValid share by year:")
print(s.notna().groupby(s.index.year).mean().round(3))

na = s.isna()
run = (na != na.shift()).cumsum()
runs = pd.DataFrame({"na": na, "run": run}).reset_index()
g = (runs[runs["na"]]
     .groupby("run")
     .agg(start=("index", "first"), end=("index", "last"), hours=("index", "size")))
print("\nLongest gaps:")
print(g.sort_values("hours", ascending=False).head(5))
