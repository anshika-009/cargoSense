"""
CargoSense | core/shipping_modes.py
Purpose: what each shipping mode means for an Indian road corridor, as plain rules.
Input: a shipping mode name.
Output: the speed the mode can sustain (km per day) and the days it adds for hub handling.
Notes: these are team-chosen planning assumptions, not learned or validated. The old ML base risk
was trained on non-Indian orders and has been removed from the score; the mode now matters only
through these two numbers. Tune only the table below.
Used by: core/route_penalty.py and the API.
"""

MODES = ("Standard Class", "Second Class", "First Class", "Same Day")
DEFAULT_MODE = "Standard Class"

# km_per_day: distance the mode can cover in one day of transit.
# handling_days: days added on top of the driving time for pickup cut-off, hub sorting and last-mile.
MODE_RULES = {
    "Standard Class": {"km_per_day": 450.0, "handling_days": 0.5},
    "Second Class": {"km_per_day": 550.0, "handling_days": 0.4},
    "First Class": {"km_per_day": 700.0, "handling_days": 0.3},
    "Same Day": {"km_per_day": 800.0, "handling_days": 0.1},
}


def mode_rule(mode):
    if mode not in MODE_RULES:
        raise ValueError(f"unknown shipping mode: {mode}")
    return MODE_RULES[mode]
