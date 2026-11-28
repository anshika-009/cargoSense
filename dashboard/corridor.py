"""CargoSense | corridor.py
Purpose: the Network Corridor Intelligence page and the method sidebar.
Input: the scored /predict result for the active route, if there is one, plus the transit window.
Output: Streamlit cards and a corridor table covering every hub. The active route shows its live /predict score.
Before a network scan, every other hub shows the window risk alone (days needed versus the window
for the chosen shipping mode); weather is not included in that figure. "Run Network Scan" sends every hub to
POST /predict/batch with the console transit window, so each hub gets its own route weather and OSRM road
distance (the same pipeline as the live route). A scan is only used while the order inputs match the ones it
was run with. The table shows, per hub, the days the route needs, how many days short or spare the window is,
and a delay-risk estimate; a window far shorter than the days needed is labelled Infeasible instead of given
a percentage.
Notes: the score is rule-based points (route penalty + weather penalty), not a probability of being late. Distances
are OSRM road distances when a hub has been scored, and straight-line x 1.25 otherwise. The SLA penalty rate and
expedite cost are planning assumptions and are labelled as such.
Used by: app.py.
"""

from datetime import datetime
import pandas as pd
import html
import streamlit as st

from core import route_penalty, scoring, shipping_modes

from core.states_cities import ORIGIN_HUB, get_all_city_records
from dashboard.api_client import run_network_scan, scan_key
from dashboard.theme import (
    ACCENT,
    CRIT_TEXT,
    STATUS_COLORS,
    STATUS_FILL,
    STATUS_TAG_CLASS,
    TEXT_SUB,
    format_weather_condition,
    metric_tile,
    status_from_risk,
)
from core.weather_utils import condition_label

SLA_PENALTY_RATE = 0.20
EXPEDITE_COST_INR = 3500.0
SCORE_BAR_MAX = 100.0


def render_method_sidebar():
    with st.sidebar:
        st.markdown("### How the estimate is built")
        st.caption(
            "Delay risk = window risk + weather, as a planning estimate. It is not a measured probability of being "
            "late, and the numbers below are assumptions, not learned or validated."
        )
        st.markdown("**Days needed**")
        st.write("Handling days + road distance ÷ (mode speed × terrain factor).")
        for mode in shipping_modes.MODES:
            rule = shipping_modes.mode_rule(mode)
            st.write(f"{mode}: {rule['km_per_day']:,.0f} km/day, {rule['handling_days']:g} handling day(s)")
        speeds = route_penalty.TERRAIN_SPEED
        st.write(
            f"Terrain speed: Himalayan {speeds['himalayan']:.0%}, Ghats {speeds['ghats']:.0%}, "
            f"Coastal {speeds['coastal']:.0%}, Plains {speeds['plains']:.0%} "
            f"(eased in over {route_penalty.TERRAIN_FULL_AT_KM:g} km)"
        )
        st.markdown("**Window risk**")
        st.write(
            f"Promised days ÷ days needed. {route_penalty.COMFORT_COVERAGE:g}× or more: 0 pts. "
            f"Exactly enough: {route_penalty.interpolate(1.0, route_penalty.COVERAGE_POINTS):g} pts. "
            f"Below {route_penalty.INFEASIBLE_BELOW:g}×: shown as Infeasible."
        )
        st.markdown("**Weather**")
        st.write("Up to 25 pts, from the forecast along the route (needs a scan).")
        st.markdown("**Status bands**")
        st.write(f"Stable below {scoring.MODERATE_THRESHOLD:g}, Moderate {scoring.MODERATE_THRESHOLD:g} to "
                 f"{scoring.CRITICAL_THRESHOLD:g}, Critical {scoring.CRITICAL_THRESHOLD:g} and above, "
                 f"Infeasible when the window is far too short. Scores stop at {scoring.MAX_SCORE:g}.")


TERRAIN_LABELS = route_penalty.TERRAIN_LABELS


def render_scan_controls(committed_days, qty, sales, price, shipping_mode, dispatch_date):
    """Scan card: title, window choice and button. Returns the stored scan only if it matches the current inputs."""
    if shipping_mode is None or dispatch_date is None:
        return None
    st.markdown(
        '<div class="scan-head">'
        '<div class="card-title" style="margin-bottom:2px;">Network Scan</div>'
        '<div class="scan-sub">Until you run a scan the table shows days needed and window risk only (no weather, estimated road distance). A scan adds route weather for every hub and OSRM road distances.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    c_window, c_button = st.columns([3, 1.4], vertical_alignment="center")
    with c_window:
        st.caption(f"Every hub is scanned with your {int(committed_days)}-day transit window.")
    days = int(committed_days)
    with c_button:
        clicked = st.button("Run Network Scan", type="primary", use_container_width=True)
    if clicked:
        bar = st.progress(0.0, text="Scoring every hub with its own route weather")
        scan, error = run_network_scan(
            get_all_city_records(),
            qty,
            sales,
            price,
            shipping_mode,
            days,
            dispatch_date,
            progress=bar.progress,
        )
        bar.empty()
        if error:
            st.error(error)
        else:
            st.session_state["scan"] = scan
    scan = st.session_state.get("scan")
    if scan and scan["key"] == scan_key(qty, sales, price, shipping_mode, days, dispatch_date):
        return scan
    if scan:
        st.caption("Order inputs or the transit window changed since the last scan. Run the scan again to refresh.")
    return None


def render_corridor_intelligence(
    committed_days, hub_rec=None, scored_pred=None, qty=1, sales=5000.0,
    shipping_mode=None, price=1000.0, dispatch_date=None,
):
    mode_text = f"{shipping_mode}, " if shipping_mode else ""
    top_slot = st.container()
    with st.container(border=True, key="scan_card"):
        scan = render_scan_controls(committed_days, qty, sales, price, shipping_mode, dispatch_date)
    window_text = f"{committed_days}-day window"
    active_key = (hub_rec.get("state"), hub_rec.get("city")) if (hub_rec and scored_pred) else None
    live_weather = (scored_pred.get("weather") or {}) if scored_pred else {}
    weather_available = bool(scored_pred.get("weather_available", True)) if scored_pred else False
    mode = shipping_mode or shipping_modes.DEFAULT_MODE

    rows = []
    for rec in get_all_city_records():
        is_live = active_key == (rec["state"], rec["city"])
        geodesic_km = float(scored_pred.get("distance_km", rec["dist"])) if is_live else float(rec["dist"])
        road_km = float(scored_pred["road_km"]) if is_live and scored_pred.get("road_source") == "osrm" else None
        route = route_penalty.compute_route_penalty(geodesic_km, int(committed_days), rec["state"], mode, road_km)
        dist_km = route["road_km"]
        scanned = scan["items"].get((rec["state"], rec["city"])) if scan else None
        row = {
            "state": rec["state"],
            "city": rec["city"],
            "dist": dist_km,
            "is_live": is_live,
            "terrain": route["terrain_class"],
            "min_days": route["min_days"],
            "days_needed": route["days_needed"],
            "days_short": route["days_short"],
            "feasible": route["feasible"],
            "rec_days": route_penalty.recommended_days(geodesic_km, rec["state"], mode, road_km),
            "dist_src": "OSRM road" if road_km else "est. road",
            "route_pts": route["total"],
            "total_pct": None,
            "status": None,
            "precip": 0.0,
            "wind": 0.0,
            "days": int(committed_days),
            "weather_pts": None,
            "scan_error": None,
        }
        if is_live:
            row["live_pct"] = round(float(scored_pred["risk_score_pct"]), 1)
            row["precip"] = float(live_weather.get("worst_precip_mm") or 0.0)
            row["wind"] = float(live_weather.get("worst_wind_kmh") or 0.0)
        if scanned and scanned["ok"]:
            result = scanned["result"]
            row.update(
                dist=float(result["road_km"]),
                terrain=result["terrain_class"],
                min_days=result["min_days"],
                days_needed=result["days_needed"],
                days_short=result["days_short"],
                feasible=result["feasible"],
                rec_days=scanned["recommended_days"],
                dist_src="OSRM road" if result["road_source"] == "osrm" else "est. road",
                route_pts=result["route_penalty_pct"],
                days=scanned["scheduled_shipping_days"],
                weather_pts=result["weather_delay_penalty_pct"] if result["weather_available"] else "unavailable",
                total_pct=round(float(result["risk_score_pct"]), 1),
            )
        elif scanned:
            row["scan_error"] = scanned["error"]
        elif is_live:
            row["total_pct"] = row["live_pct"]
        else:
            row["total_pct"] = scoring.risk_score(0.0, route["total"], route["feasible"])
        if row["total_pct"] is not None:
            row["status"] = status_from_risk(row["total_pct"], row["feasible"])
        rows.append(row)

    longest = max(rows, key=lambda r: r["dist"])
    live_row = next((r for r in rows if r["is_live"]), None)
    n_states = len({r["state"] for r in rows})
    short_rows = [r for r in rows if r["days_short"] > 0]
    infeasible = sum(1 for r in rows if not r["feasible"])

    with top_slot:
        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown(
                metric_tile("Tracked Hubs", str(len(rows)), f"Destination cities across {n_states} states", ACCENT),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                metric_tile(
                    "Hubs Short of Days",
                    str(len(short_rows)),
                    f"{mode_text}{window_text} · {infeasible} infeasible · longest: {longest['city']} ({longest['dist']:,.0f} km)",
                    ACCENT,
                ),
                unsafe_allow_html=True,
            )
        with k3:
            if live_row:
                live_status = scored_pred["status"]
                st.markdown(
                    metric_tile(
                        "Live Delay Risk",
                        f'<span style="color: {STATUS_COLORS[live_status]};">{"Infeasible" if not scored_pred["feasible"] else format(live_row["live_pct"], ".0f") + "%"}</span>',
                        f'{live_row["city"]}: {live_status}',
                        STATUS_FILL[live_status],
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    metric_tile("Live Delay Risk", "Not scored", "Run an assessment on the Pre-Dispatch Risk Simulator", ACCENT),
                    unsafe_allow_html=True,
                )

        if live_row:
            total_order_value = float(sales) * int(qty)
            live_score = float(scored_pred["risk_score_pct"])
            sla_at_stake = total_order_value * SLA_PENALTY_RATE
            live_cond = (
                condition_label(live_row["precip"], live_row["wind"]) if weather_available else "Weather unavailable"
            )
            st.markdown(
                f'<div class="intel-card">'
                f'<div class="card-title">Live /predict Order Impact · {ORIGIN_HUB} → {hub_rec["city"]} ({hub_rec["state"]})</div>'
                f'<div style="display:flex; flex-wrap:wrap; gap:24px; font-size:13.5px;">'
                f'<div><strong>Live Delay Risk (estimate):</strong> <span style="color:{STATUS_COLORS[scored_pred["status"]]}; font-weight:700;">{"Infeasible" if not scored_pred["feasible"] else format(live_score, ".0f") + "%"}</span></div>'
                f'<div><strong>Road Distance:</strong> {float(scored_pred["road_km"]):,.0f} km ({"OSRM" if scored_pred["road_source"] == "osrm" else "estimated"})</div>'
                f'<div><strong>Window:</strong> {committed_days} days</div>'
                f'<div><strong>Live Weather:</strong> {live_cond}</div>'
                f'<div><strong>Order Value:</strong> ₹{total_order_value:,.0f}</div>'
                f'<div><strong>SLA Penalty If Late ({SLA_PENALTY_RATE:.0%}):</strong> <span style="color:{CRIT_TEXT}; font-weight:700;">₹{sla_at_stake:,.0f}</span></div>'
                f'<div><strong>Expedite Cost:</strong> ₹{EXPEDITE_COST_INR:,.0f}</div>'
                f'</div>'
                f'<div style="font-size:12px; margin-top:8px; color:{TEXT_SUB};">The {SLA_PENALTY_RATE:.0%} penalty rate and ₹{EXPEDITE_COST_INR:,.0f} expedite cost are planning assumptions. The risk is a planning estimate, not a probability, so no expected loss or ROI is calculated.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="intel-card">'
                f'<div class="card-title">Live /predict Order Impact</div>'
                f'<div style="font-size:13px; color:{TEXT_SUB};">'
                f"No active live /predict score for the current order/route. Run an assessment on <strong>Pre-Dispatch Risk Simulator</strong> to view live model risk and SLA exposure here."
                f"</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown('<div style="height: 6px;"></div>', unsafe_allow_html=True)
    f_col1, f_col2 = st.columns([3, 2])
    with f_col1:
        state_filter = st.selectbox(
            "State",
            ["All states"] + sorted({r["state"] for r in rows}),
            label_visibility="collapsed",
        )
    with f_col2:
        hub_sort = st.selectbox(
            "Sort Order",
            ["Highest Estimated Risk", "Most Days Short", "Furthest Distance", "State / City (A-Z)"],
            label_visibility="collapsed",
        )

    filtered = [r for r in rows if state_filter == "All states" or r["state"] == state_filter]
    if hub_sort == "Highest Estimated Risk":
        filtered = sorted(
            filtered,
            key=lambda r: (r["feasible"], -(r["total_pct"] if r["total_pct"] is not None else -1.0), -r["days_short"], -r["dist"]),
        )
    elif hub_sort == "Most Days Short":
        filtered = sorted(filtered, key=lambda r: (-r["days_short"], -r["dist"]))
    elif hub_sort == "Furthest Distance":
        filtered = sorted(filtered, key=lambda r: -r["dist"])
    else:
        filtered = sorted(filtered, key=lambda r: (r["state"], r["city"]))

    rows_html = ""
    for row in filtered:
        terrain_cell = TERRAIN_LABELS[row["terrain"]]
        if row["days_short"] > 0:
            short_text = f"{row['days_short']}d short"
        elif row["days"] > row["min_days"]:
            short_text = f"{row['days'] - row['min_days']}d to spare"
        else:
            short_text = "no spare"
        days_cell = f"<strong>{row['min_days']}d</strong><span class='sub'>{short_text} · comfortable {row['rec_days']}d</span>"
        if row["weather_pts"] == "unavailable":
            weather_cell = "<span class='sub' style='margin:0;'>unavailable</span>"
        elif row["weather_pts"] is None:
            weather_cell = "<span class='sub' style='margin:0;'>—</span>"
        else:
            weather_cell = f"<strong>+{row['weather_pts']:.1f} pts</strong>"
        if row["scan_error"]:
            risk_cell = "<span class='sub' style='margin:0;'>Not scored</span>"
            tag = f"<span style='color:{TEXT_SUB};' title='{html.escape(str(row['scan_error']), quote=True)}'>Scan failed</span>"
        elif row["total_pct"] is None:
            risk_cell = "<span class='sub' style='margin:0;'>Not scored yet</span>"
            tag = f"<span style='color:{TEXT_SUB};'>—</span>"
        else:
            provisional = "" if (row["is_live"] or scan) else "<span class='sub'>route only, no weather</span>"
            shown = "Infeasible" if not row["feasible"] else f'{row["total_pct"]:.0f}%'
            risk_cell = (
                f'<strong>{shown}</strong>'
                f'<span class="mini-bar"><div style="width: {min(row["total_pct"] / SCORE_BAR_MAX * 100.0, 100)}%; background: {STATUS_FILL[row["status"]]};"></div></span>{provisional}'
            )
            tag = f'<span class="{STATUS_TAG_CLASS[row["status"]]}">{row["status"]}</span>'
        src_badge = (
            f' <span style="font-size:11px; color:{ACCENT}; font-weight:600;">(Live /predict)</span>'
            if row["is_live"]
            else ""
        )
        rows_html += (
            f"<tr>"
            f"<td><strong>{row['city']}</strong>{src_badge}"
            f"<span class='sub'>{row['state']} · {terrain_cell}</span></td>"
            f"<td><strong>{row['dist']:,.0f} km</strong><span class='sub'>{row['dist_src']}</span></td>"
            f"<td><strong>{row['days']}d</strong></td>"
            f"<td>{days_cell}</td>"
            f"<td>{weather_cell}</td>"
            f"<td>{risk_cell}</td>"
            f"<td>{tag}</td>"
            f"</tr>"
        )

    if not rows_html:
        rows_html = f"<tr><td colspan='7' style='text-align:center; color:{TEXT_SUB}; padding:18px;'>No corridors match the selected filter.</td></tr>"

    if scan:
        scanned_ok = [i for i in scan["items"].values() if i["ok"]]
        no_weather = sum(1 for i in scanned_ok if not i["result"]["weather_available"])
        wet = [i for i in scanned_ok if i["result"]["weather_available"] and i["result"]["weather_delay_penalty_pct"] > 0]
        if wet:
            top = max(wet, key=lambda i: i["result"]["weather_delay_penalty_pct"])
            weather_summary = (
                f"Weather added points at {len(wet)} of {len(scanned_ok)} hubs "
                f"(largest +{top['result']['weather_delay_penalty_pct']:.1f} pts at {top['city']}). "
            )
        else:
            weather_summary = "Weather added no points at any hub: the forecast is clear along every route. "
        note = (
            f"Scanned at {scan['as_of']}. Each hub = window risk + weather along its own route, "
            f"with forecasts up to 1 hour old. {weather_summary}"
            + (f"Weather was unavailable for {no_weather} hubs (counted as 0 pts, not estimated). " if no_weather else "")
            + (f"{scan['failed']} hubs could not be scored. " if scan["failed"] else "")
        )
    else:
        note = "Estimate = days needed against your window, without weather, using straight-line distance x 1.25 as the road distance. Run a network scan to add route weather and OSRM road distances for every hub. "
    st.markdown(
        f'<div class="intel-card">'
        f'<div class="card-title">Corridor Overview — {mode_text}{window_text} ({len(filtered)} of {len(rows)} Hubs)</div>'
        f'<div class="table-wrap"><table class="intel-table">'
        f"<thead><tr><th>Delhi HQ to</th><th>Road distance</th><th>Your window</th>"
        f"<th>Days needed</th><th>Weather</th><th>Delay Risk (est.)</th><th>Status</th></tr></thead>"
        f"<tbody>{rows_html}</tbody>"
        f"</table></div>"
        f'<div class="table-note">{note}'
        f"Delay risk is a planning estimate from rules, not a measured probability. Days needed = handling + road distance ÷ the mode's speed "
        f"(slower on hill and ghat routes). Infeasible means the window is far shorter than the days needed. All values are assumptions, not learned.</div></div>",
        unsafe_allow_html=True,
    )

    export_rows = [
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "origin_hub": ORIGIN_HUB,
            "destination_state": r["state"],
            "destination_city": r["city"],
            "terrain": TERRAIN_LABELS[r["terrain"]],
            "distance_km": r["dist"],
            "required_km_per_day": r["speed"],
            "window_days": r["days"],
            "route_penalty_pts": r["route_pts"],
            "weather_penalty_pts": r["weather_pts"],
            "est_risk_pct": r["total_pct"],
            "status": r["status"] or ("Scan failed" if r["scan_error"] else "Not scored yet"),
            "is_live_predict": r["is_live"],
        }
        for r in filtered
    ]
    csv_bytes = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Corridors Dispatch CSV",
        data=csv_bytes,
        file_name=f"cargosense_corridors_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
        use_container_width=True,
    )