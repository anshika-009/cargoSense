"""
CargoSense | tests/test_scoring.py
Purpose: check the single risk score, the status bands and the infeasible status.
"""
import unittest

from core import route_penalty, scoring


class ScoringTests(unittest.TestCase):
    def test_score_is_the_sum_of_the_two_penalties(self):
        self.assertEqual(scoring.risk_score(3.0, 12.5), 15.5)
        self.assertEqual(scoring.risk_score(0.0, 0.0), 0.0)

    def test_score_stops_at_the_maximum_not_100(self):
        self.assertEqual(scoring.risk_score(25.0, 90.0), scoring.MAX_SCORE)
        self.assertLess(scoring.MAX_SCORE, 100.0)

    def test_infeasible_window_pins_the_score_and_the_status(self):
        score = scoring.risk_score(0.0, 10.0, feasible=False)
        self.assertEqual(score, scoring.MAX_SCORE)
        self.assertEqual(scoring.status_from_risk(score, feasible=False), scoring.STATUS_INFEASIBLE)

    def test_negative_penalty_rejected(self):
        with self.assertRaises(ValueError):
            scoring.risk_score(-1.0, 2.0)

    def test_status_bands(self):
        self.assertEqual(scoring.status_from_risk(0.0), scoring.STATUS_STABLE)
        self.assertEqual(scoring.status_from_risk(scoring.MODERATE_THRESHOLD - 0.1), scoring.STATUS_STABLE)
        self.assertEqual(scoring.status_from_risk(scoring.MODERATE_THRESHOLD), scoring.STATUS_MODERATE)
        self.assertEqual(scoring.status_from_risk(scoring.CRITICAL_THRESHOLD - 0.1), scoring.STATUS_MODERATE)
        self.assertEqual(scoring.status_from_risk(scoring.CRITICAL_THRESHOLD), scoring.STATUS_CRITICAL)

    def test_feasible_windows_can_reach_critical_but_not_infeasible_by_score_alone(self):
        tight = route_penalty.compute_route_penalty(1750, 4, "Tamil Nadu")
        self.assertTrue(tight["feasible"])
        score = scoring.risk_score(0.0, tight["total"], tight["feasible"])
        self.assertEqual(scoring.status_from_risk(score, tight["feasible"]), scoring.STATUS_CRITICAL)

    def test_bad_weather_alone_cannot_reach_critical(self):
        from core import weather_penalty
        self.assertLess(weather_penalty.MAX_PENALTY, scoring.CRITICAL_THRESHOLD)

    def test_exactly_enough_days_is_moderate(self):
        # a plains route whose road distance needs exactly 6 days by Standard Class
        from core import shipping_modes
        rule = shipping_modes.mode_rule("Standard Class")
        road = (6 - rule["handling_days"]) * rule["km_per_day"]
        result = route_penalty.compute_route_penalty(road / route_penalty.ROAD_FACTOR, 6, "Bihar", road_km=road)
        self.assertEqual(result["coverage"], 1.0)
        score = scoring.risk_score(0.0, result["total"], result["feasible"])
        self.assertEqual(scoring.status_from_risk(score), scoring.STATUS_MODERATE)


if __name__ == "__main__":
    unittest.main()
