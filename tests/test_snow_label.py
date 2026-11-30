"""
CargoSense | tests/test_snow_label.py
Purpose: check the SNOW condition label: cold and wet, and unchanged behaviour when no temperature is given.
"""
import unittest

from core.weather_utils import condition_label


class SnowLabelTests(unittest.TestCase):
    def test_cold_and_wet_is_snow(self):
        self.assertEqual(condition_label(5.0, 10.0, 0.5), "SNOW")
        self.assertEqual(condition_label(1.0, 0.0, 2.0), "SNOW")

    def test_cold_but_dry_is_not_snow(self):
        self.assertEqual(condition_label(0.4, 10.0, -3.0), "CLEAR")

    def test_warm_rain_stays_rain(self):
        self.assertEqual(condition_label(20.0, 10.0, 18.0), "MODERATE RAIN")

    def test_without_temperature_nothing_changes(self):
        self.assertEqual(condition_label(20.0, 10.0), "MODERATE RAIN")
        self.assertEqual(condition_label(0.0, 45.0), "STRONG WIND")


if __name__ == "__main__":
    unittest.main()
