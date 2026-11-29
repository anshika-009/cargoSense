"""
CargoSense | scripts/preflight.py
Purpose: check, before a demo, that the API, the public services it depends on and the map file are all working.
Input: none. CARGOSENSE_API sets the API address (default http://127.0.0.1:8000). Run from the repo root:
python -m scripts.preflight
Output: one PASS or FAIL line per check and a short summary. Exit code 0 when the API and a sample prediction work.
Notes: OSRM, Open-Meteo and Nominatim are free public services. If one fails, the app still runs (straight-line road
estimate, zero weather penalty with a message), but the numbers differ from a normal run, so prefer the backup video.
Used by: the demo checklist in docs/DEMO.md.
"""
import os
import sys
from pathlib import Path

import requests

API_URL = os.environ.get("CARGOSENSE_API", "http://127.0.0.1:8000")
MAP_FILE = Path(__file__).resolve().parent.parent / "data" / "india_states_v2.json"
TIMEOUT_SECONDS = 15
SAMPLE_ORDER = {
    "order_quantity": 1,
    "sales_per_customer": 5000.0,
    "product_price": 1000.0,
    "shipping_mode": "Standard Class",
    "scheduled_shipping_days": 3,
    "destination_city": "Jaipur",
    "destination_state": "Rajasthan",
    "destination_lat": 26.9124,
    "destination_lon": 75.7873,
}
CHECKS = [
    ("OSRM routing", "https://router.project-osrm.org/route/v1/driving/77.1,28.7;75.78,26.91?overview=false", {}),
    (
        "Open-Meteo forecast",
        "https://api.open-meteo.com/v1/forecast?latitude=28.6&longitude=77.2&daily=precipitation_sum&forecast_days=1",
        {},
    ),
    (
        "Nominatim geocoding",
        "https://nominatim.openstreetmap.org/search?q=Jaipur&format=json&limit=1",
        {"User-Agent": "CargoSense-preflight"},
    ),
]


def report(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    return ok


def check_url(name, url, headers):
    try:
        response = requests.get(url, headers=headers, timeout=TIMEOUT_SECONDS)
        return report(name, response.ok, f"HTTP {response.status_code}")
    except requests.RequestException as error:
        return report(name, False, type(error).__name__)


def check_api():
    try:
        health = requests.get(f"{API_URL}/health", timeout=TIMEOUT_SECONDS)
    except requests.RequestException as error:
        return report(f"API health ({API_URL})", False, f"{type(error).__name__}. Start it: uvicorn api.main:app --reload")
    if not report(f"API health ({API_URL})", health.ok, f"HTTP {health.status_code}"):
        return False
    try:
        response = requests.post(f"{API_URL}/predict", json=SAMPLE_ORDER, timeout=TIMEOUT_SECONDS * 4)
    except requests.RequestException as error:
        return report("Sample /predict (Jaipur, 3 days)", False, type(error).__name__)
    if not response.ok:
        return report("Sample /predict (Jaipur, 3 days)", False, f"HTTP {response.status_code}")
    data = response.json()
    detail = f"score {data['risk_score_pct']} / {data['status']} / road source {data['road_source']} / weather {'ok' if data['weather_available'] else 'unavailable'}"
    return report("Sample /predict (Jaipur, 3 days)", True, detail)


def main():
    print(f"CargoSense preflight, API at {API_URL}\n")
    api_ok = check_api()
    service_results = [check_url(name, url, headers) for name, url, headers in CHECKS]
    map_ok = report("Map borders file (offline)", MAP_FILE.exists(), str(MAP_FILE.name))
    print()
    if api_ok and all(service_results) and map_ok:
        print("All checks passed. Safe to present live.")
    elif api_ok:
        print("API works, but a public service or the map file failed. The app will run with fallbacks; keep the backup video ready.")
    else:
        print("The API is not working. Fix it before presenting, or use the backup video.")
    return 0 if api_ok else 1


if __name__ == "__main__":
    sys.exit(main())
