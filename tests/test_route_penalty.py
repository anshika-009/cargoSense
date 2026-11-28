"""
CargoSense | tests/test_route_penalty.py
Purpose: check days needed, window risk, the infeasible flag, shipping modes and terrain.
"""
import unittest

from core import route_penalty as rp
from core import shipping_modes as sm


class DaysNeededTests(unittest.TestCase):
    def test_days_needed_is_handling_plus_driving(self):
        rule = sm.mode_rule("Standard Class")
        expected = rule["handling_days"] + (1000 * rp.ROAD_FACTOR) / rule["km_per_day"]
        self.assertAlmostEqual(rp.days_needed(1000, "Rajasthan", "Standard Class"), expected)

    def test_osrm_road_km_replaces_the_estimate(self):
        estimated = rp.days_needed(1750, "Tamil Nadu", "Standard Class")
        real = rp.days_needed(1750, "Tamil Nadu", "Standard Class", road_km=2600.0)
        self.assertGreater(real, estimated)

    def test_missing_or_zero_road_km_falls_back_to_the_estimate(self):
        base = rp.days_needed(1000, None, "Standard Class")
        for value in (None, 0, -5):
            self.assertEqual(rp.days_needed(1000, None, "Standard Class", road_km=value), base)

    def test_faster_modes_need_fewer_days(self):
        values = [rp.days_needed(1750, "Tamil Nadu", m) for m in sm.MODES]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertGreater(values[0], values[-1])

    def test_hill_and_ghat_routes_need_more_days_than_plains(self):
        plains = rp.days_needed(1000, "Bihar", "Standard Class")
        ghats = rp.days_needed(1000, "Kerala", "Standard Class")
        hills = rp.days_needed(1000, "Uttarakhand", "Standard Class")
        self.assertLess(plains, ghats)
        self.assertLess(ghats, hills)

    def test_terrain_effect_builds_up_with_distance(self):
        short = rp.terrain_speed_factor("Uttarakhand", 200.0)
        long = rp.terrain_speed_factor("Uttarakhand", 900.0)
        self.assertGreater(short, long)
        self.assertEqual(long, rp.TERRAIN_SPEED["himalayan"])
        self.assertEqual(rp.terrain_speed_factor("Bihar", 900.0), 1.0)

    def test_unknown_state_is_plains(self):
        self.assertEqual(rp.compute_route_penalty(900, 6, None)["terrain_class"], "plains")


class WindowRiskTests(unittest.TestCase):
    def test_a_comfortable_window_has_no_risk(self):
        needed = rp.days_needed(1750, "Tamil Nadu", "Standard Class")
        days = int(needed * rp.COMFORT_COVERAGE) + 1
        result = rp.compute_route_penalty(1750, days, "Tamil Nadu")
        self.assertEqual(result["total"], 0.0)
        self.assertEqual(result["days_short"], 0)
        self.assertTrue(result["feasible"])

    def test_risk_grows_as_the_window_shrinks_and_is_flagged_when_far_too_short(self):
        values = [rp.compute_route_penalty(1750, d, "Tamil Nadu") for d in (9, 8, 7, 6, 5, 4, 3, 2)]
        points = [v["total"] for v in values]
        self.assertEqual(points, sorted(points))
        self.assertTrue(values[0]["feasible"])
        self.assertFalse(values[-1]["feasible"])

    def test_exactly_enough_days_is_moderate(self):
        # coverage 1.0 scores 25 points, the Moderate threshold
        self.assertEqual(rp.interpolate(1.0, rp.COVERAGE_POINTS), 25.0)

    def test_days_short_counts_whole_days(self):
        result = rp.compute_route_penalty(2234, 3, "Kerala")
        self.assertEqual(result["days_short"], result["min_days"] - 3)
        self.assertGreater(result["days_short"], 0)

    def test_a_far_hub_in_one_day_is_infeasible_for_every_mode(self):
        for mode in sm.MODES:
            result = rp.compute_route_penalty(2234, 1, "Kerala", mode)
            self.assertFalse(result["feasible"], mode)
            self.assertEqual(result["total"], rp.INFEASIBLE_POINTS)

    def test_the_scale_stops_below_100(self):
        self.assertLess(rp.MAX_ROUTE_PENALTY, 100.0)
        self.assertLess(rp.INFEASIBLE_POINTS, 100.0)

    def test_a_short_hop_in_one_day_is_not_infeasible(self):
        result = rp.compute_route_penalty(240, 1, "Rajasthan", "Standard Class")
        self.assertTrue(result["feasible"])
        self.assertGreater(result["total"], 0)

    def test_a_better_mode_lowers_the_risk(self):
        values = [rp.compute_route_penalty(1750, 6, "Tamil Nadu", m)["total"] for m in sm.MODES]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertGreater(values[0], values[-1])

    def test_validation(self):
        with self.assertRaises(ValueError):
            rp.compute_route_penalty(-1, 3)
        with self.assertRaises(ValueError):
            rp.compute_route_penalty(100, 0)
        with self.assertRaises(ValueError):
            rp.compute_route_penalty(100, 3, mode="Teleport")


class RecommendedDaysTests(unittest.TestCase):
    def test_recommended_days_leave_comfortable_coverage(self):
        for mode in sm.MODES:
            for km, state in ((240, "Rajasthan"), (1750, "Tamil Nadu"), (2234, "Kerala"), (650, "Jammu and Kashmir")):
                days = rp.recommended_days(km, state, mode)
                result = rp.compute_route_penalty(km, days, state, mode)
                self.assertEqual(result["total"], 0.0, (mode, km))
                if days > 1:
                    shorter = rp.compute_route_penalty(km, days - 1, state, mode)
                    self.assertGreater(shorter["total"], 0.0, (mode, km))

    def test_recommended_days_follow_mode_terrain_and_road_distance(self):
        self.assertGreaterEqual(rp.recommended_days(1750, "Tamil Nadu", "Standard Class"),
                                rp.recommended_days(1750, "Tamil Nadu", "First Class"))
        self.assertGreaterEqual(rp.recommended_days(1000, "Uttarakhand"), rp.recommended_days(1000, "Bihar"))
        self.assertGreaterEqual(rp.recommended_days(1750, "Tamil Nadu", road_km=2600.0),
                                rp.recommended_days(1750, "Tamil Nadu"))
        self.assertGreaterEqual(rp.recommended_days(0), 1)


class ShippingModeTests(unittest.TestCase):
    def test_every_mode_has_a_rule(self):
        for mode in sm.MODES:
            rule = sm.mode_rule(mode)
            self.assertGreater(rule["km_per_day"], 0)
            self.assertGreaterEqual(rule["handling_days"], 0)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            sm.mode_rule("Teleport")


if __name__ == "__main__":
    unittest.main()
