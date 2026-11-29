# CargoSense Demo Guide

A checklist and script for the live demo, with a backup plan.

## Before you present (30 minutes)

1. Start the API in one terminal, from the repo root: `uvicorn api.main:app --reload`
2. Run the preflight in a second terminal: `python -m scripts.preflight`
   - All lines PASS: safe to present live.
   - A public service fails (OSRM, Open-Meteo or Nominatim): the app still runs, with a straight-line road estimate or a zero weather penalty, and says so. Numbers will differ from the table below. Prefer the backup video.
   - The API fails: fix it first (`pip install -r requirements.txt`, then restart).
3. Start the dashboard in a third terminal: `streamlit run app.py`
4. Click through the four routes below once, so every forecast is cached for the demo.
5. Record the backup video (screen recording of the four routes, about 90 seconds) and save screenshots of each result.

## The four demo routes (Standard Class, Delhi hub)

Expected values are offline estimates from the rule engine (road distance estimated as straight line x 1.25). With live OSRM the days needed shift slightly, and weather adds 0 to 25 points, so a status can move one band.

| Route | Window | Days needed | Window points | Expected status | What to say |
| --- | --- | --- | --- | --- | --- |
| Delhi to Jaipur | 3 days | about 1.2 | 0 | STABLE OPTIMAL ROUTE | A short hop with plenty of slack: no window risk. |
| Delhi to Mumbai | 4 days | about 4.3 | about 33 | MODERATE CAUTION ZONE | Barely enough days. Use the +1 day what-if to show the effect of adding a day. |
| Delhi to Mumbai | 3 days | about 4.3 | about 70 | CRITICAL SLA RISK | One day fewer and the window is not safe. |
| Delhi to Chennai | 3 days | about 5.7 | 95 (pinned) | INFEASIBLE WINDOW | The window cannot be met. We do not invent a percentage; the page shows the recommended days (8). |

Then open Network Corridor Intelligence, set Standard Class and 4 days, press Run Network Scan, and point at the days short or spare per hub.

## Talking points for judges

- The score is a planning estimate in rule-based points, not a measured probability of being late. All constants (km per day, terrain factors, bands) are team-chosen assumptions and are listed in the sidebar.
- We built and tested an XGBoost model first (ROC-AUC 0.772, accuracy 71.7%, 5-fold grouped CV 0.772). Legitimate dispatch-time features plateau there. Adding product, place and date columns did not help (0.766). Adding the shipping date jumps it to 0.993, which shows where very high scores come from. See `reports/leakage_demo.txt`.
- We removed the model from the live score because it was trained on non-Indian orders and could not see the destination, so it added the same flat amount to every hub. The ML work stays in `ml/` and `models/` as a documented study.
- What we would do next: log live predictions with weather and compare them with real Indian delivery outcomes, then calibrate the constants and bring a model back.

## If something goes wrong

| Problem | What you will see | What to do |
| --- | --- | --- |
| Internet is down | Road source "estimated", weather unavailable | Switch to the backup video. |
| OSRM is slow or rate limited | Road source "estimated" | Carry on; the dashboard says the road distance is estimated. |
| Open-Meteo fails | Weather penalty 0 and a message | Carry on; say weather is unavailable, not zero risk. |
| Map borders missing | Map without state outlines | Make sure `data/india_states_v2.json` is in the repo (it is not ignored). |
| Dashboard says the service is not reachable | Red message | Start the API: `uvicorn api.main:app --reload`. |
| Page looks stale | Old values | Press R in the browser, or restart `streamlit run app.py`. |
