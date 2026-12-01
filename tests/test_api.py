"""
CargoSense | tests/test_api.py
Purpose: check the /predict and /predict/batch contract end to end with faked weather, routing and geocoding.
"""
import unittest
from datetime import date, timedelta
from unittest import mock

from fastapi.testclient import TestClient

from api import main as api
from core import geo_utils
from core import route_weather

BODY = {
    "order_quantity": 1, "sales_per_customer": 5000, "product_price": 1000,
    "shipping_mode": "Standard Class", "scheduled_shipping_days": 6,
    "destination_city": "Chennai", "destination_lat": 13.0827, "destination_lon": 80.2707,
}


def fake_weather(available=True, penalty=8.0, road_km=None, road_hours=None):
    point = {"date": "2026-11-25", "lat": 20.0, "lon": 78.0, "precip_mm": 30.0, "wind_kmh": 20.0}
    return {
        "available": available, "reason": None if available else "OSError: down", "route_source": "osrm",
        "road_km": road_km, "road_hours": road_hours,
        "dispatch_date": date(2026, 11, 23), "arrival_date": date(2026, 11, 26),
        "penalty_mean": penalty if available else 0.0,
        "penalty_split": {"rain": penalty, "wind": 0.0, "heat": 0.0},
        "penalty_worst": 10.0, "worst_point": point if available else None, "routes": [],
        "averages": {"precip_mm": 12.0, "wind_kmh": 18.0, "temp_c": 30.0} if available else
        {"precip_mm": None, "wind_kmh": None, "temp_c": None},
    }


def fake_options(road_km=None):
    """What route_weather.fetch_route_options returns: one route, with or without OSRM's road distance."""
    return lambda origin, destination, http_get=None: (
        [{"points": [origin, destination], "distance_km": road_km, "duration_h": None}], "osrm" if road_km else "geodesic",
    )


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)

    def post(self, **changes):
        return self.client.post("/predict", json=dict(BODY, **changes))

    def test_contract_and_score_split(self):
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather()):
            r = self.post()
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["weather_available"])
        self.assertEqual(data["weather_delay_penalty_pct"], 8.0)
        self.assertGreater(data["route_penalty_pct"], 0)
        self.assertTrue(data["feasible"])
        self.assertAlmostEqual(data["risk_score_pct"], min(8.0 + data["route_penalty_pct"], 95.0), places=1)
        self.assertEqual(data["min_days"], 6)
        self.assertEqual(data["days_short"], 0)
        self.assertGreater(data["days_needed"], 5.0)
        self.assertLess(data["risk_score_pct"], 100.0)
        self.assertTrue(1700 < data["distance_km"] < 1800)
        self.assertNotIn("base_risk_pct", data)
        self.assertNotIn("late_delivery_risk_prob", data)

    def test_ml_base_risk_is_returned_but_not_in_the_score(self):
        ml_on = {"available": True, "pct": 99.8, "reason": None, "model": "final_xgb_model.json"}
        ml_off = {"available": False, "pct": None, "reason": "ImportError: no xgboost", "model": None}
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather()):
            with mock.patch.object(api, "ml_base_risk", return_value=ml_on):
                on = self.post().json()
            with mock.patch.object(api, "ml_base_risk", return_value=ml_off):
                off = self.post().json()
        self.assertEqual(on["ml_base_risk_pct"], 99.8)
        self.assertTrue(on["ml_available"])
        self.assertFalse(off["ml_available"])
        self.assertIsNone(off["ml_base_risk_pct"])
        self.assertEqual(on["risk_score_pct"], off["risk_score_pct"])
        self.assertEqual(on["status"], off["status"])

    def test_status_comes_from_the_score_bands(self):
        from core import scoring
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather()):
            data = self.post().json()
        self.assertEqual(data["status"], scoring.status_from_risk(data["risk_score_pct"]))

    def test_weather_unavailable_state(self):
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather(available=False)):
            data = self.post().json()
        self.assertFalse(data["weather_available"])
        self.assertEqual(data["weather_delay_penalty_pct"], 0.0)
        self.assertAlmostEqual(data["risk_score_pct"], data["route_penalty_pct"], places=1)

    def test_osrm_road_distance_is_used_when_known(self):
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather(road_km=2300.0, road_hours=36.0)):
            real = self.post().json()
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather()):
            estimated = self.post().json()
        self.assertEqual((real["road_km"], real["road_source"], real["road_hours"]), (2300.0, "osrm", 36.0))
        self.assertEqual(estimated["road_source"], "estimated")
        self.assertEqual(estimated["road_km"], round(estimated["distance_km"] * 1.25, 1))
        self.assertGreater(real["days_needed"], estimated["days_needed"])
        self.assertGreater(real["route_penalty_pct"], estimated["route_penalty_pct"])

    def test_shipping_mode_changes_the_score(self):
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather(penalty=0.0)):
            standard = self.post(shipping_mode="Standard Class").json()
            first = self.post(shipping_mode="First Class").json()
        self.assertGreater(standard["risk_score_pct"], first["risk_score_pct"])
        self.assertGreater(standard["days_needed"], first["days_needed"])
        self.assertEqual(first["shipping_mode"], "First Class")
        self.assertGreater(first["mode_km_per_day"], standard["mode_km_per_day"])

    def test_order_value_fields_do_not_change_the_score(self):
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather()):
            small = self.post(order_quantity=1, sales_per_customer=100, product_price=10).json()
            large = self.post(order_quantity=50, sales_per_customer=90000, product_price=9000).json()
        self.assertEqual(small["risk_score_pct"], large["risk_score_pct"])

    def test_same_request_gives_the_same_answer(self):
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather()):
            first, second = self.post().json(), self.post().json()
        self.assertEqual(first, second)

    def test_a_far_hub_in_one_day_is_infeasible_not_a_number(self):
        from core import scoring
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather(penalty=0.0)):
            data = self.post(scheduled_shipping_days=1).json()
        self.assertFalse(data["feasible"])
        self.assertEqual(data["status"], scoring.STATUS_INFEASIBLE)
        self.assertEqual(data["risk_score_pct"], scoring.MAX_SCORE)
        self.assertGreater(data["days_short"], 0)

    def test_a_window_with_spare_days_reports_no_shortfall(self):
        with mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather(penalty=0.0)):
            data = self.post(scheduled_shipping_days=10).json()
        self.assertTrue(data["feasible"])
        self.assertEqual(data["days_short"], 0)
        self.assertEqual(data["route_penalty_pct"], 0.0)

    def test_unknown_mode_rejected(self):
        self.assertEqual(self.post(shipping_mode="Teleport").status_code, 422)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})

    def test_old_client_request_still_accepted(self):
        old = {k: v for k, v in BODY.items() if k not in ("destination_lat", "destination_lon")}
        old["weather_delay_penalty_pct"] = 99.0
        old["dispatch_hour"] = 9
        with mock.patch.object(geo_utils, "geocode_destination", return_value=(13.0827, 80.2707, "in")), \
                mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather()):
            data = self.client.post("/predict", json=old).json()
        self.assertEqual(data["weather_delay_penalty_pct"], 8.0)

    def test_zero_day_rejected(self):
        self.assertEqual(self.post(scheduled_shipping_days=0).status_code, 422)

    def test_negative_money_rejected(self):
        self.assertEqual(self.post(sales_per_customer=-1).status_code, 422)

    def test_lat_without_lon_rejected(self):
        body = dict(BODY)
        del body["destination_lon"]
        self.assertEqual(self.client.post("/predict", json=body).status_code, 422)

    def test_past_dispatch_rejected(self):
        past = (date.today() - timedelta(days=1)).isoformat()
        self.assertEqual(self.post(dispatch_date=past).status_code, 422)

    def test_geocode_failure_is_422(self):
        body = {k: v for k, v in BODY.items() if k not in ("destination_lat", "destination_lon")}
        with mock.patch.object(geo_utils, "geocode_destination", side_effect=geo_utils.GeocodeError("no")):
            self.assertEqual(self.client.post("/predict", json=body).status_code, 422)


HUBS = [
    {"city": "Jaipur", "state": "Rajasthan", "lat": 26.9124, "lon": 75.7873},
    {"city": "Chennai", "state": "Tamil Nadu", "lat": 13.0827, "lon": 80.2707},
    {"city": "Kochi", "state": "Kerala", "lat": 9.9312, "lon": 76.2673},
]
BATCH = {
    "order_quantity": 1, "sales_per_customer": 5000, "product_price": 1000,
    "shipping_mode": "Standard Class", "hubs": HUBS,
}


class BatchTests(unittest.TestCase):
    def post(self, **changes):
        return self.client.post("/predict/batch", json=dict(BATCH, **changes))

    def setUp(self):
        self.client = TestClient(api.app)
        patch = mock.patch.object(route_weather, "fetch_route_options", side_effect=fake_options())
        patch.start()
        self.addCleanup(patch.stop)

    def patched(self, **kwargs):
        return mock.patch.object(route_weather, "get_route_weather", return_value=fake_weather(**kwargs))

    def test_a_too_short_common_window_is_flagged_infeasible_per_hub(self):
        from core import scoring
        with self.patched(penalty=0.0):
            data = self.post(scheduled_shipping_days=2).json()
        by_city = {i["city"]: i["result"] for i in data["items"]}
        self.assertTrue(by_city["Jaipur"]["feasible"])
        self.assertFalse(by_city["Chennai"]["feasible"])
        self.assertEqual(by_city["Chennai"]["status"], scoring.STATUS_INFEASIBLE)
        self.assertGreater(by_city["Chennai"]["days_short"], 0)

    def test_one_item_per_hub_in_order(self):
        with self.patched():
            data = self.post().json()
        self.assertEqual([i["city"] for i in data["items"]], ["Jaipur", "Chennai", "Kochi"])
        self.assertEqual((data["count"], data["failed"]), (3, 0))
        self.assertTrue(all(i["ok"] and i["result"] for i in data["items"]))

    def test_hubs_get_their_own_recommended_days_by_default(self):
        with self.patched() as weather:
            data = self.post().json()
        days = [i["scheduled_shipping_days"] for i in data["items"]]
        self.assertEqual(days, [i["recommended_days"] for i in data["items"]])
        self.assertLess(days[0], days[1])
        self.assertFalse(data["common_window"])
        self.assertEqual([c.args[2] for c in weather.call_args_list], days)

    def test_common_window_applies_to_every_hub(self):
        with self.patched():
            data = self.post(scheduled_shipping_days=4).json()
        self.assertTrue(data["common_window"])
        self.assertEqual({i["scheduled_shipping_days"] for i in data["items"]}, {4})
        penalties = [i["result"]["route_penalty_pct"] for i in data["items"]]
        self.assertEqual(penalties, sorted(penalties))
        self.assertGreater(penalties[-1], penalties[0])

    def test_batch_item_matches_single_predict(self):
        single_body = dict(BODY, scheduled_shipping_days=4, destination_state="Tamil Nadu")
        with self.patched():
            single = self.client.post("/predict", json=single_body).json()
            batch = self.post(scheduled_shipping_days=4).json()["items"][1]["result"]
        for key in ("risk_score_pct", "route_penalty_pct", "status", "distance_km", "road_km", "feasible", "days_needed"):
            self.assertEqual(single[key], batch[key])

    def test_recommended_days_depend_on_the_shipping_mode(self):
        with self.patched():
            standard = self.post(shipping_mode="Standard Class").json()
            first = self.post(shipping_mode="First Class").json()
        for std, fst in zip(standard["items"], first["items"]):
            self.assertGreaterEqual(std["recommended_days"], fst["recommended_days"])
        self.assertGreater(standard["items"][1]["recommended_days"], first["items"][1]["recommended_days"])

    def test_recommended_days_use_the_osrm_road_distance(self):
        with self.patched(), mock.patch.object(route_weather, "fetch_route_options", side_effect=fake_options(road_km=3000.0)):
            long_roads = self.post().json()
        with self.patched():
            estimated = self.post().json()
        self.assertGreater(long_roads["items"][1]["recommended_days"], estimated["items"][1]["recommended_days"])

    def test_weather_unavailable_hub_is_flagged_not_faked(self):
        with self.patched(available=False):
            data = self.post().json()
        self.assertEqual(data["failed"], 0)
        for item in data["items"]:
            self.assertFalse(item["result"]["weather_available"])
            self.assertEqual(item["result"]["weather_delay_penalty_pct"], 0.0)

    def test_one_failing_hub_does_not_sink_the_batch(self):
        def flaky(origin, destination, days, dispatch):
            if destination[0] < 12:
                raise ValueError("boom")
            return fake_weather()

        with mock.patch.object(route_weather, "get_route_weather", side_effect=flaky):
            data = self.post().json()
        self.assertEqual(data["failed"], 1)
        failed = [i for i in data["items"] if not i["ok"]]
        self.assertEqual(failed[0]["city"], "Kochi")
        self.assertEqual(failed[0]["error"], "boom")
        self.assertIsNone(failed[0]["result"])

    def test_days_are_capped_by_the_forecast_horizon(self):
        far_dispatch = (date.today() + timedelta(days=12)).isoformat()
        with self.patched():
            data = self.post(dispatch_date=far_dispatch).json()
        kochi = data["items"][2]
        self.assertEqual(kochi["scheduled_shipping_days"], 3)
        self.assertTrue(kochi["days_capped"])
        self.assertFalse(data["items"][0]["days_capped"])

    def test_validation(self):
        past = (date.today() - timedelta(days=1)).isoformat()
        self.assertEqual(self.post(dispatch_date=past).status_code, 422)
        self.assertEqual(self.post(hubs=[]).status_code, 422)
        self.assertEqual(self.post(hubs=HUBS * 30).status_code, 422)
        self.assertEqual(self.post(scheduled_shipping_days=0).status_code, 422)
        self.assertEqual(self.post(hubs=[{"city": "X", "lat": 10.0}]).status_code, 422)
        late = (date.today() + timedelta(days=13)).isoformat()
        self.assertEqual(self.post(dispatch_date=late, scheduled_shipping_days=5).status_code, 422)


if __name__ == "__main__":
    unittest.main()
