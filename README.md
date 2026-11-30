# CargoSense

**Predictive Supply Chain and Delay Risk Engine**

CargoSense scores each shipment's chance of missing its SLA _before dispatch_, so operators can act before a breach occurs. Most logistics dashboards report a delay after the SLA is already missed. CargoSense moves that to proactive risk scoring for inter-state road transfers from the Delhi hub.

A rule-based delay-risk score is served by a FastAPI endpoint and shown in a Streamlit dashboard. The score is a **planning estimate in rule-based points, not a measured probability of being late**. An XGBoost model was built and evaluated first; it is documented below as an offline study and is not part of the live score (see [Why the model is not in the score](#why-the-model-is-not-in-the-score)).

## How the score works

```
days needed  = handling days + road km / (mode speed x terrain factor)
coverage     = promised days / days needed
window risk  = points from the coverage curve (0 to 70), or Infeasible
weather      = 0 to 25 points from the forecast along the route
risk score   = window risk + weather, capped at 95
```

| Shipping mode  | Speed (km/day) | Handling days |
| -------------- | -------------- | ------------- |
| Standard Class | 450            | 0.5           |
| Second Class   | 550            | 0.4           |
| First Class    | 700            | 0.3           |
| Same Day       | 800            | 0.1           |

- **Terrain factor** slows hill and ghat corridors: Himalayan 0.70, Ghats 0.85, Coastal 0.95, Plains 1.00, eased in over the first 800 km so short hops are barely affected.
- **Window risk** from coverage: 1.25 or more scores 0, exactly enough days (1.0) scores 25, 0.85 scores 45, 0.7 scores 70. Below 0.7 the window is labelled **INFEASIBLE WINDOW** and no percentage is given (the score is pinned at 95).
- **Status bands:** STABLE OPTIMAL ROUTE below 25, MODERATE CAUTION ZONE from 25, CRITICAL SLA RISK from 50, INFEASIBLE WINDOW when the window is far too short.
- **Recommended days:** the shortest whole window with 25% to spare. The corridor page shows days needed and days short or spare for every hub.
- **Road distance** comes from OSRM; if it does not answer, road km is estimated as straight-line x 1.25 and the response says so (`road_source`).

All constants (speeds, handling days, terrain factors, the curve and the bands) are team-chosen planning assumptions, not learned or validated. They are listed in the dashboard sidebar and defined in `core/shipping_modes.py`, `core/route_penalty.py` and `core/scoring.py`.

Quantity, sales and price are accepted for the dashboard's order-value and SLA-exposure figures. They do not change the risk score, and the dashboard says so next to those fields.

## Features

- **Decoupled architecture:** the FastAPI backend (`POST /predict`, `POST /predict/batch`) is independent of the Streamlit UI, with strict Pydantic request and response schemas.
- **Route weather:** the API fetches road routes (OSRM), samples points along each route, dates each point by spreading the route evenly over the scheduled transit days, and takes the Open-Meteo forecast for each point and day. Each point-day gets a rule-based penalty, averaged per route and then across routes. The worst point is reported too.
- **Snow label:** a route point is labelled SNOW (❄️ in the dashboard) when its forecast maximum temperature is 2 °C or below and it has at least 1 mm of precipitation. Snow is a label only: the penalty treats the precipitation as it does rain.
- **Dispatch date:** the weather window starts on a chosen dispatch date (default today) and must end within 15 days from today, the forecast range.
- **Root-cause attribution:** the score is split into a window risk (route, mode and terrain) and a weather penalty (rain, wind and heat), each shown in points.
- **Infeasible windows and recommended days:** a window that is far too short is flagged instead of scored, with the days the route needs.
- **Plus-one-day what-if:** the simulator shows how the score changes if the window is one day longer.
- **Network scan:** the Network Corridor Intelligence page has a "Run Network Scan" button that scores every hub through `POST /predict/batch`, each with its own route weather and window risk. Without a scan, hubs other than the live route show the window risk alone, without weather.
- **Physical feasibility checks:** zero-day transit, past dispatch dates and arrivals beyond the forecast range are rejected in both the UI and the API.
- **Weather unavailable state:** if a forecast cannot be fetched, the weather penalty is 0, `weather_available` is `false` and the dashboard says so. No weather values are invented.
- **Operational dashboard:** two pages, a Pre-Dispatch Risk Simulator with a 3D route map, and Network Corridor Intelligence, with a sidebar that lists the scoring rules and a summary of the offline ML study.

## How It Works

```
Streamlit input -> POST /predict -> Pydantic validation
   -> OSRM routes (road distance, driving time) -> sampled points -> Open-Meteo forecast per point and day -> weather penalty
   -> days needed (road km, mode speed, terrain) vs promised days -> window risk
   -> risk score = window risk + weather penalty -> status band
   -> PredictResponse (score, penalty splits, days needed and short, road distance, weather values, status) -> dashboard
```

## Tech Stack

| Layer                  | Technology                                    |
| ---------------------- | --------------------------------------------- |
| Language               | Python 3.9+                                   |
| Scoring                | Rules in `core/` (no ML in the score)         |
| Data                   | pandas                                        |
| API                    | FastAPI, Pydantic                             |
| Dashboard              | Streamlit, pydeck                             |
| Geocoding and distance | Geopy (Nominatim), geodesic distance          |
| Routing                | OSRM public server (free, no key)             |
| Weather                | Open-Meteo API                                |
| ML study (offline)     | XGBoost, scikit-learn (`requirements-ml.txt`) |

## Project Structure

```
app.py                Streamlit dashboard (entry point)
api/
  main.py             prediction API: /predict, /predict/batch, /health
core/                 rules and lookups, no web code
  scoring.py          the risk score and status bands
  shipping_modes.py   speed and handling days per mode
  route_penalty.py    days needed, window risk, terrain, recommended days
  route_weather.py    route-based weather penalty (throttle and cache)
  weather_utils.py    single-point arrival-day forecast
  weather_penalty.py  rain, wind and heat rules
  geo_utils.py        geocoding and geodesic distance
  states_cities.py    destination cities and coordinates
dashboard/            Streamlit screens
  api_client.py       calls to the API, network scan client
  corridor.py         Network Corridor Intelligence page and method sidebar
  simulator_view.py   Pre-Dispatch Risk Simulator page
  map.py              3D route map
  theme.py            colours, CSS, header
ml/                   offline ML study
  feature_data.py     feature selection, leakage guard and encoding
  inference.py        model loading and scoring
  model_training.py   training and evaluation
  EDA.py              exploratory analysis
  experiments/        accuracy experiments, leakage demo, weather diagnostics, XGBoost tuning study
models/               model files, defaults.json, metrics.json, experiments.json
reports/              eda_output.txt, training_output.txt, leakage_demo.txt
scripts/
  preflight.py        pre-demo check of the API and public services
tests/                unit and API tests (no network needed)
data/                 india_states_v2.json (offline map borders); DataCo CSVs are not in the repo
docs/                 DEVLOG.md, DEMO.md
requirements.txt, requirements-ml.txt
```

## Getting Started

```bash
git clone https://github.com/anshika-009/cargoSense
cd cargoSense
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Run the API and the dashboard in two separate terminals, API first:

```bash
uvicorn api.main:app --reload
streamlit run app.py
```

The dashboard calls the API at `http://127.0.0.1:8000`. Set the `CARGOSENSE_API` environment variable to point it elsewhere.

Before a demo, check that everything works:

```bash
python -m scripts.preflight
```

To run the tests (they use fake responses, so no internet is needed; the API tests need `httpx`; the ML tests skip themselves when `xgboost` is not installed):

```bash
pip install httpx
python -m unittest discover -s tests -t . -v
```

To repeat the ML study (needs `pip install -r requirements-ml.txt` and the DataCo CSVs in `data/`):

```bash
python -m ml.model_training --cv
python -m ml.experiments.improve_model
python -m ml.experiments.leakage_demo
python -m ml.experiments.tune_xgb --quick   # tuning study; drop --quick for the full run (pip install optuna is optional)
```

No API keys are needed. Open-Meteo, OSRM and Nominatim are free public services with usage limits, so avoid rapid repeated requests. Geocoding results are cached in memory. See `docs/DEMO.md` for the demo script and the backup plan.

## API

`POST /predict`

Request:

```json
{
  "order_quantity": 1,
  "sales_per_customer": 5000,
  "product_price": 1000,
  "shipping_mode": "Standard Class",
  "scheduled_shipping_days": 4,
  "destination_city": "Mumbai",
  "destination_state": "Maharashtra",
  "destination_lat": 19.076,
  "destination_lon": 72.8777,
  "origin_hub": "Delhi Hub (North HQ)",
  "dispatch_date": "2026-11-29"
}
```

`destination_state`, `destination_lat`, `destination_lon` and `dispatch_date` are optional. Latitude and longitude must be sent together; if they are missing the city is geocoded. Money fields are in INR and do not change the score. `scheduled_shipping_days` is 1 to 15.

Response (illustrative values):

```json
{
  "risk_score_pct": 38.4,
  "status": "MODERATE CAUTION ZONE",
  "weather_delay_penalty_pct": 5.0,
  "weather_rain_pct": 5.0,
  "weather_wind_pct": 0.0,
  "weather_heat_pct": 0.0,
  "weather_worst_penalty_pct": 10.0,
  "route_penalty_pct": 33.4,
  "days_needed": 4.3,
  "min_days": 5,
  "days_short": 1,
  "coverage": 0.94,
  "feasible": true,
  "terrain_class": "ghats",
  "terrain_speed_factor": 0.85,
  "shipping_mode": "Standard Class",
  "mode_km_per_day": 450.0,
  "mode_handling_days": 0.5,
  "weather_available": true,
  "weather_reason": null,
  "weather_source": "osrm",
  "weather_dispatch_date": "2026-11-29",
  "weather_arrival_date": "2026-12-03",
  "weather": {
    "precip_mm_avg": 6.0, "wind_kmh_avg": 14.0, "temp_c_avg": 29.0,
    "worst_date": "2026-12-01", "worst_lat": 21.1, "worst_lon": 76.9,
    "worst_precip_mm": 12.0, "worst_wind_kmh": 18.0
  },
  "distance_km": 1153.0,
  "road_km": 1442.0,
  "road_hours": 21.5,
  "road_source": "osrm"
}
```

`route_penalty_pct` is the window risk. When `feasible` is `false` the status is `INFEASIBLE WINDOW` and `risk_score_pct` is pinned at 95. The API computes the weather penalty itself; a client-supplied penalty is ignored. `weather_source` is `osrm`, or `geodesic` when routing failed and a straight line was used. `road_source` is `osrm` or `estimated`. `api/main.py` is the source of truth for the fields.

### Network scan: `POST /predict/batch`

Scores many destinations in one call, each through the same pipeline as `/predict`. Shipment fields are sent once; each hub needs `city`, `lat` and `lon` (and optionally `state`). Up to 60 hubs per call.

```json
{
  "order_quantity": 1, "sales_per_customer": 5000, "product_price": 1000,
  "shipping_mode": "Standard Class",
  "scheduled_shipping_days": 4,
  "dispatch_date": "2026-11-29",
  "hubs": [{"city": "Chennai", "state": "Tamil Nadu", "lat": 13.0827, "lon": 80.2707}]
}
```

`scheduled_shipping_days` is optional. If sent, it is the common window for every hub (shows which corridors break at that promise). If omitted, each hub gets its own `recommended_days`.

The response has `as_of`, `dispatch_date`, `common_window`, `count`, `failed` and `items`. Each item has `city`, `state`, `ok`, `error`, `recommended_days`, `scheduled_shipping_days`, `days_capped` (true when the recommendation did not fit the forecast range) and `result`, which has the same fields as a `/predict` response. A hub whose forecast failed still returns a `result` with `weather_available: false` and a zero weather penalty. A hub that cannot be scored returns `ok: false`, an `error` and no `result`. A past dispatch date or an invalid common window rejects the whole call with HTTP 422. Hubs are scored by a few worker threads; outbound requests are throttled and cached in memory (route geometry for 24 hours, forecasts for 1 hour), and `as_of` tells the client how fresh the scan is.

Invalid input returns HTTP 422. Interactive docs are available at `http://localhost:8000/docs` while the API is running.

## ML study (offline reference)

An XGBoost classifier was trained on the DataCo Smart Supply Chain dataset (roughly 2015 to 2018, mostly US order regions) to predict `Late_delivery_risk`. It lives in `ml/` and `models/` and is **not used by the API or the dashboard**.

- **Split:** the provided `train.csv` and `test.csv` share 23,645 `Order Id` values, because one order has several item rows. Using them as given would leak, so they are pooled and re-split grouped by `Order Id` (StratifiedGroupKFold): 120,346 train, 24,069 validation and 36,104 test rows. All numbers below are from the re-split test part.
- **Features (11):** payment type, shipping mode, scheduled shipping days, sales per customer, item quantity, product price, item discount, customer segment, department, market, and the same-day order hour.
- **Leakage prevention:** `Days for shipping (real)`, `Delivery Status`, the shipping date and any field known only after dispatch are excluded, and a guard in `ml/feature_data.py` enforces this.

### Test results (XGBoost, threshold 0.5)

| Metric    | Before (10 features) | Final (+ same-day order hour) |
| --------- | -------------------- | ----------------------------- |
| ROC-AUC   | 0.7426               | **0.7718**                    |
| Accuracy  | 69.4%                | **71.7%**                     |
| F1        | 0.6578               | **0.6910**                    |
| Precision | 0.8500               | **0.8607**                    |
| Recall    | 0.5365               | **0.5773**                    |

Train ROC-AUC is 0.7813 against 0.7705 validation and 0.7718 test, so there is no sign of overfitting. 5-fold grouped cross-validation gives ROC-AUC 0.7719 (std 0.0010) and accuracy 71.9% (std 0.0022). A logistic regression with the same features reaches 0.7712, so the information in the data is the limit, not the model type.

### Why the accuracy is at its ceiling

| Shipping mode  | Test rows | Late rate | Accuracy before | Accuracy now |
| -------------- | --------- | --------- | --------------- | ------------ |
| First Class    | 5,552     | 96.3%     | 96.3%           | 96.3%        |
| Same Day       | 1,845     | 46.7%     | 53.3%           | **98.3%**    |
| Second Class   | 6,832     | 76.4%     | 76.4%           | 76.4%        |
| Standard Class | 21,875    | 38.3%     | 61.7%           | 61.7%        |

The whole improvement is Same Day orders. For the other three modes the model already matches the best guess the data allows (always predict the mode's majority outcome). The best accuracy this dataset allows is about 71.9%. In DataCo the real transit days within First, Second and Standard Class look randomly drawn, so no dispatch-time feature can predict them.

### Experiments

Each change was tested alone against the baseline with `python -m ml.experiments.improve_model` (results in `models/experiments.json`):

| Change                                           | Test ROC-AUC | Test accuracy | Kept          |
| ------------------------------------------------ | ------------ | ------------- | ------------- |
| Baseline (10 features)                           | 0.7426       | 69.4%         |               |
| + raw order hour                                 | 0.7692       | 71.7%         | no            |
| + raw hour, month, weekday                       | 0.7674       | 71.7%         | no            |
| + same-day order hour                            | 0.7718       | 71.7%         | **yes**       |
| + same-day hour, drop cancelled and fraud orders | 0.7587       | 71.7%         | no            |
| + same-day hour, product category                | 0.7714       | 71.7%         | no            |
| + same-day hour, order region                    | 0.7718       | 71.7%         | no            |
| + same-day hour, deeper trees                    | 0.7720       | 71.7%         | no            |

### Where very high scores come from

The problem statement reports ROC-AUC 0.91 and accuracy 89.4%. We could not reach those with information known at dispatch. `python -m ml.experiments.leakage_demo` compares four feature sets on the same split (run with scikit-learn's HistGradientBoostingClassifier; the saved output is in `reports/leakage_demo.txt`):

| Feature set                                                   | Test ROC-AUC | Test accuracy |
| ------------------------------------------------------------- | ------------ | ------------- |
| Project features (known at dispatch)                          | 0.7724       | 71.7%         |
| + every other dispatch-time column (product, place, date parts) | 0.7663     | 71.5%         |
| + shipping date (encodes the real transit time)               | 0.9929       | 97.5%         |
| + Days for shipping (real) (the outcome)                      | 0.9929       | 97.5%         |

Adding more legitimate columns does not help. Scores near 0.99 appear only when a column that encodes the real transit time is added. The PS figures were not reached by any dispatch-time feature set we tried, so they most likely rely on information that is not known at dispatch.

### Why the model is not in the score

- It was trained on DataCo orders that are not Indian and never saw the destination.
- In that data each shipping mode has one scheduled-day count (Same Day 0, First Class 1, Second Class 2, Standard Class 4) and the order hour matters only for Same Day, so the model mostly looked up the mode and added a flat amount to every hub. It could not say anything about an Indian corridor.
- First Class shows about 0.998 late in this dataset, which is a dataset quirk, not a real-world fact.
- We did not add synthetic Indian data, since invented outcomes would make the model look India-ready when it is not.

## Limitations

- The score is a planning estimate, not a probability. Every constant is an assumption, and none has been validated against real Indian deliveries.
- The ML study was evaluated on the same historical dataset, so its performance on Indian routes is unmeasured.
- Route weather assumes the shipment covers the same share of the route each day of the scheduled window. There is no truck tracking, so a late truck meets different weather than scored.
- Weather adds little in dry months, and the maximum weather penalty (25) alone can never reach Critical.
- OSRM and Nominatim are public services that can be slow or rate limited. When routing fails a straight-line estimate is used, and the response says so.
- Same Day cannot cover long corridors realistically; it is not restricted by distance yet.
- Terrain is set per state, not from elevation.
- Snow is detected from the daily maximum temperature and precipitation, and has no separate penalty rule.
- Destination hubs cover 28 states plus Jammu and Kashmir (Srinagar and Jammu). Ladakh and the other union territories are not included.

## Roadmap

- Log live predictions with their weather inputs and compare them with real delivery outcomes
- Calibrate the speeds, handling days and bands from those outcomes, then bring a model back
- Elevation-based terrain, a monsoon and fog calendar factor
- Best-dispatch-date search and editable SLA rate and expedite cost
