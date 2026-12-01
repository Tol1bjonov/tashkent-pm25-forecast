import os
import requests
from dotenv import load_dotenv

load_dotenv()
HEADERS = {"X-API-Key": os.getenv("OPENAQ_API_KEY")}

r = requests.get(
    "https://api.openaq.org/v3/locations",
    headers=HEADERS,
    params={"coordinates": "41.31,69.28", "radius": 25000, "limit": 100},
    timeout=30,
)
r.raise_for_status()

for loc in r.json()["results"]:
    first = (loc.get("datetimeFirst") or {}).get("utc")
    last = (loc.get("datetimeLast") or {}).get("utc")
    print(f"\nLOCATION {loc['id']} | {loc['name']} | {first} -> {last}")
    for s in loc.get("sensors", []):
        print(f"   sensor {s['id']}: {s['parameter']['name']} ({s['parameter']['units']})")
