"""
CargoSense | api/main.py
Purpose: serve POST /predict. The risk score is a planning estimate built from rules: how many days the route
needs (road distance, shipping mode, terrain) against the days promised, plus a weather penalty for conditions
along the route. The XGBoost late-delivery probability is returned beside the score as ml_base_risk_pct (reference only, not
added to the score or the status; it depends only on the shipping mode, and the dispatch hour for Same Day).
A window that needs far more days than promised is returned as infeasible (feasible is false, the
status is INFEASIBLE WINDOW and the score is pinned at the scale's maximum).
Input: order fields, destination (city, optional state or coordinates), optional dispatch date.
Output: risk score, status, ML base risk (reference only), days needed and days short, window risk, weather penalty and its split, road distance,
weather values, availability.
Notes: if weather cannot be fetched the weather penalty is 0 and weather_available is False. The road distance
comes from OSRM when it answers; otherwise it is estimated from the straight-line distance and road_source
says "estimated". Quantity, sales and price are accepted for the dashboard's order-value maths and do not
change the score. The shipping mode sets the speed and handling days used by the route penalty
(core/shipping_modes.py).
POST /predict/batch scores many destinations in one call (the network scan). Shipment fields are shared;
each hub is scored with the same pipeline as /predict. scheduled_shipping_days is optional there: when it is
sent it is the common window for every hub (the dashboard always sends it), otherwise each hub gets
route_penalty.recommended_days().
Hubs are processed by a few worker threads; outbound requests are throttled and cached in route_weather.
Run: uvicorn api.main:app --reload
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from datetime import date, datetime
from typing import List, Literal, Optional
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from core import geo_utils, route_penalty, route_weather, scoring
from core.shipping_modes import mode_rule

app = FastAPI(title="CargoSense API", version="3.0")
INDIA_TZ = ZoneInfo("Asia/Kolkata")
MAX_BATCH_HUBS = 60
BATCH_WORKERS = 8
ModeName = Literal["Standard Class", "Second Class", "First Class", "Same Day"]


@lru_cache(maxsize=1)
def load_ml():
    """Load the XGBoost model once. Returns (artifacts, None) or (None, reason) when it cannot be loaded."""
    try:
        from ml import inference

        model, columns, defaults = inference.load_artifacts()
    except Exception as error:  # xgboost missing, model file missing or unreadable
        return None, f"{type(error).__name__}: {error}"
    return {"inference": inference, "model": model, "columns": columns, "defaults": defaults}, None


def ml_base_risk(mode, hour=None):
    """The model's late probability (percent) for the shipping mode. Reference only: never part of the score."""
    loaded, reason = load_ml()
    if loaded is None:
        return {"available": False, "pct": None, "reason": reason, "model": None}
    try:
        inference = loaded["inference"]
        pct = inference.base_risk_for_mode(loaded["model"], loaded["columns"], loaded["defaults"], mode, hour)
    except Exception as error:
        return {"available": False, "pct": None, "reason": f"{type(error).__name__}: {error}", "model": None}
    return {"available": True, "pct": pct, "reason": None, "model": inference.model_file()}


def dispatch_hour_or_now(hour):
    return hour if hour is not None else datetime.now(INDIA_TZ).hour


class PredictRequest(BaseModel):
    order_quantity: int = Field(ge=1)
    sales_per_customer: float = Field(ge=0, description="INR. Not used by the score")
    product_price: float = Field(ge=0, description="INR. Not used by the score")
    shipping_mode: ModeName
    scheduled_shipping_days: int = Field(
        ge=1, le=route_weather.FORECAST_HORIZON_DAYS, description="Zero-day transit is rejected"
    )
    destination_city: str = Field(min_length=1)
    destination_state: Optional[str] = None
    destination_lat: Optional[float] = Field(default=None, ge=-90, le=90)
    destination_lon: Optional[float] = Field(default=None, ge=-180, le=180)
    origin_hub: str = "Delhi Hub (North HQ)"
    dispatch_date: Optional[date] = Field(default=None, description="Defaults to today")
    dispatch_hour: Optional[int] = Field(
        default=None, ge=0, le=23, description="0 to 23, India time. Defaults to now. Only moves the Same Day ML base risk"
    )

    @model_validator(mode="after")
    def coordinates_come_together(self):
        if (self.destination_lat is None) != (self.destination_lon is None):
            raise ValueError("destination_lat and destination_lon must be sent together")
        return self


class WeatherValues(BaseModel):
    precip_mm_avg: Optional[float]
    wind_kmh_avg: Optional[float]
    temp_c_avg: Optional[float]
    worst_date: Optional[str]
    worst_lat: Optional[float]
    worst_lon: Optional[float]
    worst_precip_mm: Optional[float]
    worst_wind_kmh: Optional[float]
    worst_temp_c: Optional[float] = None


class PredictResponse(BaseModel):
    risk_score_pct: float
    status: str
    weather_delay_penalty_pct: float
    weather_rain_pct: float
    weather_wind_pct: float
    weather_heat_pct: float
    weather_worst_penalty_pct: float
    route_penalty_pct: float
    ml_base_risk_pct: Optional[float] = Field(
        default=None, description="XGBoost late probability for the mode, DataCo data. Reference only, not in the score"
    )
    ml_available: bool = False
    ml_reason: Optional[str] = None
    ml_model: Optional[str] = None
    days_needed: float
    min_days: int
    days_short: int
    coverage: float
    feasible: bool
    terrain_class: str
    terrain_speed_factor: float
    shipping_mode: str
    mode_km_per_day: float
    mode_handling_days: float
    weather_available: bool
    weather_reason: Optional[str]
    weather_source: str
    weather_dispatch_date: date
    weather_arrival_date: date
    weather: WeatherValues
    distance_km: float
    road_km: float
    road_hours: Optional[float]
    road_source: str


class Hub(BaseModel):
    city: str = Field(min_length=1)
    state: Optional[str] = None
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class BatchRequest(BaseModel):
    order_quantity: int = Field(ge=1)
    sales_per_customer: float = Field(ge=0, description="INR. Not used by the score")
    product_price: float = Field(ge=0, description="INR. Not used by the score")
    shipping_mode: ModeName
    scheduled_shipping_days: Optional[int] = Field(
        default=None,
        ge=1,
        le=route_weather.FORECAST_HORIZON_DAYS,
        description="Common window for every hub. Omit to use each hub's recommended days",
    )
    hubs: List[Hub] = Field(min_length=1, max_length=MAX_BATCH_HUBS)
    origin_hub: str = "Delhi Hub (North HQ)"
    dispatch_date: Optional[date] = Field(default=None, description="Defaults to today")
    dispatch_hour: Optional[int] = Field(default=None, ge=0, le=23, description="0 to 23, India time. Defaults to now")


class BatchItem(BaseModel):
    city: str
    state: Optional[str]
    ok: bool
    error: Optional[str]
    recommended_days: int
    scheduled_shipping_days: int
    days_capped: bool
    result: Optional[PredictResponse]


class BatchResponse(BaseModel):
    as_of: str
    dispatch_date: date
    common_window: bool
    count: int
    failed: int
    items: List[BatchItem]


def resolve_destination(req):
    if req.destination_lat is not None:
        return (req.destination_lat, req.destination_lon)
    try:
        lat, lon, _country = geo_utils.geocode_destination(req.destination_city, req.destination_state)
    except geo_utils.GeocodeError as error:
        raise HTTPException(status_code=422, detail=str(error))
    return (lat, lon)


def weather_values(result):
    worst = result["worst_point"] or {}
    averages = result["averages"]
    return WeatherValues(
        precip_mm_avg=averages["precip_mm"],
        wind_kmh_avg=averages["wind_kmh"],
        temp_c_avg=averages["temp_c"],
        worst_date=worst.get("date"),
        worst_lat=worst.get("lat"),
        worst_lon=worst.get("lon"),
        worst_precip_mm=worst.get("precip_mm"),
        worst_wind_kmh=worst.get("wind_kmh"),
        worst_temp_c=worst.get("temp_c"),
    )


@app.get("/health")
def health():
    return {"status": "ok"}


def run_prediction(mode, destination, state, days, dispatch_date, route_options=None, ml=None, hour=None):
    weather = route_weather.get_route_weather(geo_utils.ORIGIN_COORDS, destination, days, dispatch_date)
    distance = geo_utils.distance_km(geo_utils.ORIGIN_COORDS, destination)
    road_km = weather["road_km"]
    if road_km is None and route_options:
        road_km = route_options[0].get("distance_km")
    route = route_penalty.compute_route_penalty(distance, days, state, mode, road_km)
    score = scoring.risk_score(weather["penalty_mean"], route["total"], route["feasible"])
    split = weather["penalty_split"]
    rule = mode_rule(mode)
    ml = ml or ml_base_risk(mode, dispatch_hour_or_now(hour))
    return dict(
        risk_score_pct=score,
        status=scoring.status_from_risk(score, route["feasible"]),
        weather_delay_penalty_pct=weather["penalty_mean"],
        weather_rain_pct=split["rain"],
        weather_wind_pct=split["wind"],
        weather_heat_pct=split["heat"],
        weather_worst_penalty_pct=weather["penalty_worst"],
        route_penalty_pct=route["total"],
        ml_base_risk_pct=ml["pct"],
        ml_available=ml["available"],
        ml_reason=ml["reason"],
        ml_model=ml["model"],
        days_needed=route["days_needed"],
        min_days=route["min_days"],
        days_short=route["days_short"],
        coverage=route["coverage"],
        feasible=route["feasible"],
        terrain_class=route["terrain_class"],
        terrain_speed_factor=route["terrain_speed_factor"],
        shipping_mode=mode,
        mode_km_per_day=rule["km_per_day"],
        mode_handling_days=rule["handling_days"],
        weather_available=weather["available"],
        weather_reason=weather["reason"],
        weather_source=weather["route_source"],
        weather_dispatch_date=weather["dispatch_date"],
        weather_arrival_date=weather["arrival_date"],
        weather=weather_values(weather),
        distance_km=distance,
        road_km=route["road_km"],
        road_hours=weather["road_hours"],
        road_source="osrm" if weather["road_km"] else "estimated",
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    destination = resolve_destination(req)
    try:
        return run_prediction(
            req.shipping_mode,
            destination,
            req.destination_state,
            req.scheduled_shipping_days,
            req.dispatch_date,
            hour=req.dispatch_hour,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


def hub_days(distance, common_days, max_days, mode, state=None, road_km=None):
    recommended = route_penalty.recommended_days(distance, state, mode, road_km)
    if common_days is not None:
        return recommended, common_days, False
    return recommended, min(recommended, max_days), recommended > max_days


def score_hub(req, hub, dispatch, max_days, ml):
    destination = (hub.lat, hub.lon)
    distance = geo_utils.distance_km(geo_utils.ORIGIN_COORDS, destination)
    options, _source = route_weather.fetch_route_options(geo_utils.ORIGIN_COORDS, destination)
    road_hint = options[0]["distance_km"] if options else None
    recommended, days, capped = hub_days(
        distance, req.scheduled_shipping_days, max_days, req.shipping_mode, hub.state, road_hint
    )
    item = {
        "city": hub.city,
        "state": hub.state,
        "ok": False,
        "error": None,
        "recommended_days": recommended,
        "scheduled_shipping_days": days,
        "days_capped": capped,
        "result": None,
    }
    try:
        item["result"] = run_prediction(
            req.shipping_mode, destination, hub.state, days, dispatch, route_options=options, ml=ml
        )
        item["ok"] = True
    except ValueError as error:
        item["error"] = str(error)
    return item


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    today = date.today()
    dispatch = req.dispatch_date or today
    try:
        route_weather.check_window(req.scheduled_shipping_days or 1, dispatch, today)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    max_days = route_weather.FORECAST_HORIZON_DAYS - (dispatch - today).days
    workers = min(BATCH_WORKERS, max(1, len(req.hubs)))
    ml = ml_base_risk(req.shipping_mode, dispatch_hour_or_now(req.dispatch_hour))  # same for every hub
    with ThreadPoolExecutor(max_workers=workers) as pool:
        items = list(pool.map(lambda hub: score_hub(req, hub, dispatch, max_days, ml), req.hubs))
    return {
        "as_of": datetime.now(INDIA_TZ).isoformat(timespec="seconds"),
        "dispatch_date": dispatch,
        "common_window": req.scheduled_shipping_days is not None,
        "count": len(items),
        "failed": sum(1 for item in items if not item["ok"]),
        "items": items,
    }