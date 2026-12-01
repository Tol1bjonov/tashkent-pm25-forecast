import time
import pandas as pd
import requests

LAT, LON = 41.31, 69.28
VARS = ["temperature_2m", "relative_humidity_2m", "surface_pressure",
        "wind_speed_10m", "wind_direction_10m", "precipitation", "cloud_cover"]
URL = "https://archive-api.open-meteo.com/v1/archive"

frames = []
for year in range(2018, 2026):
    start = f"{year}-01-01" if year > 2018 else "2018-11-01"
    end = f"{year}-12-31" if year < 2025 else "2025-03-05"
    params = {
        "latitude": LAT, "longitude": LON,
        "start_date": start, "end_date": end,
        "hourly": ",".join(VARS),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    for attempt in range(6):
        try:
            r = requests.get(URL, params=params, timeout=90)
            r.raise_for_status()
            break
        except requests.RequestException as e:
            wait = min(60, 5 * 2 ** attempt)
            print(f"   retry {attempt + 1}/6 in {wait}s ({e})")
            time.sleep(wait)
    else:
        raise SystemExit(f"{year}: FAILED")
    h = r.json()["hourly"]
    frames.append(pd.DataFrame(h))
    print(year, len(h["time"]), "rows")
    time.sleep(1)

w = pd.concat(frames, ignore_index=True)
w["datetime_utc"] = pd.to_datetime(w.pop("time"), utc=True)
w = w.drop_duplicates("datetime_utc").sort_values("datetime_utc")
w = w[["datetime_utc"] + VARS]
w.to_csv("data/raw/weather_tashkent_hourly.csv", index=False)
print(w.shape)
print(w.head(3))
print(w.tail(3))
print(w.isna().sum())
