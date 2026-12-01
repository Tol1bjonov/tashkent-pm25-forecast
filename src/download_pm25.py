import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
HEADERS = {"X-API-Key": os.getenv("OPENAQ_API_KEY")}
SENSOR_ID = 25916
URL = f"https://api.openaq.org/v3/sensors/{SENSOR_ID}/hours"
LIMIT = 1000
START = pd.Timestamp("2018-11-01", tz="UTC")
END = pd.Timestamp("2025-03-05", tz="UTC")

CHUNK_DIR = Path("data/raw/chunks")
CHUNK_DIR.mkdir(parents=True, exist_ok=True)


def fetch(start, end):
    params = {
        "datetime_from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datetime_to": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": LIMIT,
        "page": 1,
    }
    for attempt in range(6):
        try:
            r = requests.get(URL, headers=HEADERS, params=params, timeout=90)
            if r.status_code in (408, 429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()["results"]
        except requests.RequestException as e:
            wait = min(60, 5 * (2 ** attempt))
            print(f"   retry {attempt + 1}/6 in {wait}s ({e})")
            time.sleep(wait)
    return None


failed = []
for m in pd.date_range(START, END, freq="MS"):
    nxt = min(m + pd.offsets.MonthBegin(1), END)
    f = CHUNK_DIR / f"{m:%Y-%m}.csv"
    if f.exists():
        continue
    results = fetch(m, nxt)
    if results is None:
        print(f"{m:%Y-%m}: FAILED")
        failed.append(f"{m:%Y-%m}")
        continue
    rows = []
    for x in results:
        period = x.get("period") or {}
        ts = (period.get("datetimeFrom") or {}).get("utc")
        cov = (x.get("coverage") or {}).get("percentComplete")
        rows.append({"datetime_utc": ts, "pm25": x.get("value"), "coverage_pct": cov})
    pd.DataFrame(rows, columns=["datetime_utc", "pm25", "coverage_pct"]).to_csv(f, index=False)
    print(f"{m:%Y-%m}: {len(rows)} rows")
    time.sleep(1.2)

parts = [pd.read_csv(f) for f in sorted(CHUNK_DIR.glob("*.csv"))]
parts = [p for p in parts if len(p)]
df = pd.concat(parts, ignore_index=True)
df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
df = df.drop_duplicates("datetime_utc").sort_values("datetime_utc")
df.to_csv("data/raw/pm25_tashkent_hourly.csv", index=False)

if failed:
    print("\nYuklanmagan oylar:", failed, "-> skriptni qayta yur")
print(df.shape)
print(df.head(3))
print(df.tail(3))
print(df["pm25"].describe())
