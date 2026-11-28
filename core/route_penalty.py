"""
CargoSense | route_penalty.py
Purpose: judge a promised window against the days the route really needs, as a rule-based window risk in
points. The model that used to do this was trained on non-Indian orders and never saw distance, state or
terrain, so this is the India-specific part of the risk.
Input: geodesic distance from the origin (km), promised transit days, destination state name, shipping mode,
and optionally the real road distance from OSRM (km).
Output: dict with days needed, the whole days that is, days short, coverage, feasibility, window risk points
(key "total"), the terrain speed factor and the road distance used.
Notes: days needed = handling days + road km / (mode km per day x terrain speed factor). Coverage is the promised
days divided by days needed. Coverage of COMFORT_COVERAGE or more scores 0, exactly enough days scores 25, and the
score climbs as coverage falls. Below INFEASIBLE_BELOW the route would need the mode to run far faster than it can,
so the window is flagged infeasible instead of given a number. Terrain slows hill and ghat corridors (the speed
factor is blended in for short hops, so a 250 km hop is barely affected). Road km comes from OSRM when it is known;
otherwise geodesic km x ROAD_FACTOR is used. All constants are team-chosen planning assumptions, not learned or
validated. Tune only the constants below.
recommended_days() gives the shortest whole window with COMFORT_COVERAGE to spare.
Used by: the API and the dashboard, added to the weather penalty.
"""
import math

from core.shipping_modes import DEFAULT_MODE, mode_rule

ROAD_FACTOR = 1.25  # fallback only: road km = geodesic km x this, used when OSRM gave no distance
COMFORT_COVERAGE = 1.25  # promised days / days needed at or above this: no window risk
INFEASIBLE_BELOW = 0.7  # coverage below this: the window cannot realistically be met
INFEASIBLE_POINTS = 95.0
MAX_RECOMMENDED_DAYS = 30
COVERAGE_POINTS = [(0.7, 70.0), (0.85, 45.0), (1.0, 25.0), (1.25, 0.0)]  # (coverage, window risk points)
TERRAIN_FULL_AT_KM = 800.0
TERRAIN_SPEED = {"himalayan": 0.70, "ghats": 0.85, "coastal": 0.95, "plains": 1.0}
MAX_ROUTE_PENALTY = INFEASIBLE_POINTS

HIMALAYAN = {
    "HIMACHAL PRADESH", "UTTARAKHAND", "JAMMU AND KASHMIR", "LADAKH", "SIKKIM",
    "ARUNACHAL PRADESH", "NAGALAND", "MANIPUR", "MIZORAM", "MEGHALAYA",
}
GHATS = {"KARNATAKA", "KERALA", "GOA", "MAHARASHTRA", "TELANGANA", "ANDHRA PRADESH"}
COASTAL = {"TAMIL NADU", "ODISHA", "WEST BENGAL", "GUJARAT"}

TERRAIN_LABELS = {
    "himalayan": "Hill / Himalayan",
    "ghats": "Ghats / Plateau",
    "coastal": "Coastal",
    "plains": "Plains",
}


def terrain_class(state):
    name = (state or "").strip().upper()
    if name in HIMALAYAN:
        return "himalayan"
    if name in GHATS:
        return "ghats"
    if name in COASTAL:
        return "coastal"
    return "plains"


def interpolate(value, points):
    if value <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if value <= x1:
            return y0 + (y1 - y0) * (value - x0) / (x1 - x0)
    return points[-1][1]


def road_distance_km(distance_km, road_km=None):
    """The OSRM road distance when known, otherwise the geodesic distance times ROAD_FACTOR."""
    if road_km is not None and road_km > 0:
        return float(road_km)
    return float(distance_km) * ROAD_FACTOR


def terrain_speed_factor(state, road_km):
    """1.0 on plains, lower on hill and ghat corridors; the effect builds up over TERRAIN_FULL_AT_KM."""
    base = TERRAIN_SPEED[terrain_class(state)]
    return 1.0 - (1.0 - base) * min(road_km / TERRAIN_FULL_AT_KM, 1.0)


def days_needed(distance_km, state=None, mode=DEFAULT_MODE, road_km=None):
    """Days the route needs, not rounded: handling days plus driving days at the mode's terrain-adjusted speed."""
    rule = mode_rule(mode)
    road = road_distance_km(distance_km, road_km)
    speed = rule["km_per_day"] * terrain_speed_factor(state, road)
    return rule["handling_days"] + road / speed


def recommended_days(distance_km, state=None, mode=DEFAULT_MODE, road_km=None):
    if distance_km is None or distance_km < 0:
        raise ValueError("distance_km must be zero or more")
    needed = days_needed(distance_km, state, mode, road_km)
    return min(max(math.ceil(needed * COMFORT_COVERAGE - 1e-9), 1), MAX_RECOMMENDED_DAYS)


def compute_route_penalty(distance_km, days, state=None, mode=DEFAULT_MODE, road_km=None):
    if distance_km is None or distance_km < 0:
        raise ValueError("distance_km must be zero or more")
    if not isinstance(days, int) or days < 1:
        raise ValueError("days must be an integer of 1 or more")
    road = road_distance_km(distance_km, road_km)
    needed = days_needed(distance_km, state, mode, road_km)
    coverage = days / needed
    feasible = coverage >= INFEASIBLE_BELOW
    points = interpolate(coverage, COVERAGE_POINTS) if feasible else INFEASIBLE_POINTS
    whole = max(math.ceil(needed - 1e-9), 1)
    return {
        "total": round(points, 1),
        "days_needed": round(needed, 1),
        "min_days": whole,
        "days_short": max(whole - days, 0),
        "coverage": round(coverage, 2),
        "feasible": feasible,
        "terrain_class": terrain_class(state),
        "terrain_speed_factor": round(terrain_speed_factor(state, road), 2),
        "road_km": round(road, 1),
    }
