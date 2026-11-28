"""
CargoSense | core/scoring.py
Purpose: the one place where the risk score and its status bands are defined.
Input: the weather penalty and the window risk, both in points, and whether the window is feasible.
Output: a risk score (0 to MAX_SCORE) and a status label.
Notes: the score is a planning estimate in rule-based points, not a measured probability of being late.
Window risk comes from how many days the promised window covers compared with the days the route needs
(core/route_penalty.py); weather adds up to 25 points. When the window is infeasible (the route needs far
more days than promised) the status is INFEASIBLE WINDOW and the score is pinned at MAX_SCORE, which the
dashboard does not show as a number. The scale stops at MAX_SCORE rather than 100 on purpose. The bands below
are team-chosen. The API and the dashboard both import them from here.
Used by: api/main.py, dashboard/theme.py, dashboard/corridor.py.
"""

MAX_SCORE = 95.0
MODERATE_THRESHOLD = 25.0
CRITICAL_THRESHOLD = 50.0

STATUS_STABLE = "STABLE OPTIMAL ROUTE"
STATUS_MODERATE = "MODERATE CAUTION ZONE"
STATUS_CRITICAL = "CRITICAL SLA RISK"
STATUS_INFEASIBLE = "INFEASIBLE WINDOW"


def status_from_risk(score, feasible=True):
    if not feasible:
        return STATUS_INFEASIBLE
    if score >= CRITICAL_THRESHOLD:
        return STATUS_CRITICAL
    if score >= MODERATE_THRESHOLD:
        return STATUS_MODERATE
    return STATUS_STABLE


def risk_score(weather_pct, route_pct, feasible=True):
    if weather_pct < 0 or route_pct < 0:
        raise ValueError("penalties cannot be negative")
    if not feasible:
        return MAX_SCORE
    return min(round(weather_pct + route_pct, 1), MAX_SCORE)
