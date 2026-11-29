"""
CargoSense | tests/test_simulator_view.py
Purpose: the simulator page must render before an assessment is run, once a destination is picked.
"""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


class SimulatorBeforeAssessmentTests(unittest.TestCase):
    def test_destination_chosen_but_not_scored_renders(self):
        at = AppTest.from_file(APP, default_timeout=60).run()
        self.assertFalse(at.exception)
        at.selectbox[0].select("Kerala").run()
        at.selectbox[1].select("Kochi").run()
        self.assertFalse(at.exception)
        page = " ".join(m.value for m in at.markdown)
        self.assertIn("READY TO SCORE", page)
        self.assertIn("Weather Window", page)


if __name__ == "__main__":
    unittest.main()
