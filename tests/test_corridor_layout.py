"""
CargoSense | tests/test_corridor_layout.py
Purpose: the corridor page shows only what a network scan needs, and switching pages keeps the simulator's choices.
"""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
CORRIDOR = "Network Corridor Intelligence"
SIMULATOR = "Pre-Dispatch Risk Simulator"


def page_text(at):
    return " ".join(m.value for m in at.markdown)


class CorridorLayoutTests(unittest.TestCase):
    def corridor(self):
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state["workspace_view"] = CORRIDOR
        return at.run()

    def test_corridor_page_has_only_scan_controls(self):
        at = self.corridor()
        self.assertFalse(at.exception)
        labels = {b.label for b in at.button}
        self.assertIn("Run Network Scan", labels)
        self.assertNotIn("Run Risk Assessment", labels)
        self.assertEqual({s.label for s in at.selectbox}, {"Shipping Mode", "State", "Sort Order"})
        self.assertEqual(len(at.number_input), 0)
        text = page_text(at)
        self.assertNotIn("Route &amp; Order Controls", text)
        self.assertNotIn("Live /predict", text)
        self.assertNotIn("Live Delay Risk", text)

    def test_simulator_page_keeps_every_control(self):
        at = AppTest.from_file(APP, default_timeout=60).run()
        self.assertFalse(at.exception)
        self.assertIn("Run Risk Assessment", {b.label for b in at.button})
        self.assertEqual(len(at.number_input), 3)
        self.assertIn("Route &amp; Order Controls", page_text(at))

    def test_destination_survives_a_visit_to_the_corridor_page(self):
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.selectbox[0].select("Kerala").run()
        at.selectbox[1].select("Kochi").run()
        at.number_input[0].set_value(4).run()
        at.radio[0].set_value(CORRIDOR).run()
        self.assertFalse(at.exception)
        at.radio[0].set_value(SIMULATOR).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.selectbox[0].value, "Kerala")
        self.assertEqual(at.selectbox[1].value, "Kochi")
        self.assertEqual(at.number_input[0].value, 4)


class ExportButtonPlacementTests(unittest.TestCase):
    def test_export_button_is_on_the_corridor_page(self):
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state["workspace_view"] = CORRIDOR
        at.run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Export Corridors Dispatch CSV" in str(el) for el in at.main))


if __name__ == "__main__":
    unittest.main()
