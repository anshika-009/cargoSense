"""CargoSense | corridor.py
Purpose: the Network Corridor Intelligence page and the method sidebar.
Input: the shipping mode, transit window and dispatch date from the console, and whether Run Network Scan was pressed.
Output: Streamlit cards and a corridor table covering every hub.
Before a network scan, every other hub shows the window risk alone (days needed versus the window
for the chosen shipping mode); weather is not included in that figure. "Run Network Scan" sends every hub to
POST /predict/batch with the console transit window, so each hub gets its own route weather and OSRM road
distance (the same pipeline as the live route). A scan is only used while the order inputs match the ones it
was run with. The table shows, per hub, the days the route needs, how many days short or spare the window is,
and a delay-risk estimate; a window far shorter than the days needed is labelled Infeasible instead of given
a percentage.
Notes: the score is rule-based points (route penalty + weather penalty), not a probability of being late. Distances
are OSRM road distances when a hub has been scored, and straight-line x 1.25 otherwise. Used by: app.py.
"""

from datetime import datetime
import html
import json
from pathlib import Path
import pandas as pd
import streamlit as st

from core import route_penalty, scoring, shipping_modes
from core.states_cities import ORIGIN_HUB, get_all_city_records
from dashboard.api_client import run_network_scan, scan_key
from dashboard.theme import (
    ACCENT,
    STATUS_FILL,
    STATUS_TAG_CLASS,
    TEXT_SUB,
    metric_tile,
    status_from_risk,
)

SCORE_BAR_MAX = 100.0
TERRAIN_LABELS = route_penalty.TERRAIN_LABELS
METRICS_FILE = Path(__file__).resolve().parent.parent / "models" / "metrics.json"


@st.cache_data(show_spinner=False)
def load_ml_metrics():
    try:
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def render_ml_reference():
    metrics = load_ml_metrics()
    if not metrics:
        return
    st.markdown("---")
    st.markdown("**ML study (offline reference)**")
    st.caption(
        "XGBoost trained on DataCo orders. It is not part of the score above: it could not see the destination "
        "and has not been validated on Indian routes."
    )
    st.write(f"ROC-AUC {metrics['roc_auc']:.3f} · accuracy {metrics['accuracy']:.1%} · F1 {metrics['f1']:.3f}")
    st.write(f"Precision {metrics['precision']:.1%} · recall {metrics['recall']:.1%}")
    cv = metrics.get("cross_validation") or {}
    if cv:
        st.write(f"5-fold grouped CV ROC-AUC {cv['roc_auc_mean']:.3f} (± {cv['roc_auc_std']:.3f})")
    st.caption("Legitimate dispatch-time features plateau near 0.77; see reports/leakage_demo.txt.")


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
        st.write(
            f"Stable below {scoring.MODERATE_THRESHOLD:g}, Moderate {scoring.MODERATE_THRESHOLD:g} to "
            f"{scoring.CRITICAL_THRESHOLD:g}, Critical {scoring.CRITICAL_THRESHOLD:g} and above, "
            f"Infeasible when the window is far too short. Scores stop at {scoring.MAX_SCORE:g}."
        )
        render_ml_reference()


def resolve_scan(scan_clicked, committed_days, qty, sales, price, shipping_mode, dispatch_date):
    """Run the scan if the console button was pressed. Returns (scan, stale): the stored scan only if it matches the current inputs."""
    days = int(committed_days)
    if scan_clicked:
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
        return scan, False
    return None, bool(scan)


def render_corridor_intelligence(
    committed_days,
    qty=1,
    sales=5000.0,
    shipping_mode=None,
    price=1000.0,
    dispatch_date=None,
    scan_clicked=False,
):
    mode_text = f"{shipping_mode}, " if shipping_mode else ""
    scan, stale = resolve_scan(scan_clicked, committed_days, qty, sales, price, shipping_mode, dispatch_date)
    window_text = f"{committed_days}-day window"
    mode = shipping_mode or shipping_modes.DEFAULT_MODE

    with st.spinner("Updating corridor overview..."):
        rows = []
        for rec in get_all_city_records():
            geodesic_km = float(rec["dist"])
            road_km = None
            route = route_penalty.compute_route_penalty(geodesic_km, int(committed_days), rec["state"], mode, road_km)
            dist_km = route["road_km"]
            scanned = scan["items"].get((rec["state"], rec["city"])) if scan else None
            row = {
                "state": rec["state"],
                "city": rec["city"],
                "dist": dist_km,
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
            else:
                row["total_pct"] = scoring.risk_score(0.0, route["total"], route["feasible"])
            if row["total_pct"] is not None:
                row["status"] = status_from_risk(row["total_pct"], row["feasible"])
            rows.append(row)

        longest = max(rows, key=lambda r: r["dist"])
        n_states = len({r["state"] for r in rows})
        short_rows = [r for r in rows if r["days_short"] > 0]
        infeasible = sum(1 for r in rows if not r["feasible"])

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
            if scan:
                critical = sum(1 for r in rows if r["status"] == scoring.STATUS_CRITICAL)
                st.markdown(
                    metric_tile(
                        "Network Scan",
                        f"{len(scan['items']) - scan['failed']} scored",
                        f"{critical} critical · {scan['failed']} failed · scanned {datetime.fromisoformat(scan['as_of']).strftime('%d %b, %H:%M')}",
                        STATUS_FILL[scoring.STATUS_STABLE],
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    metric_tile(
                        "Network Scan",
                        "Not run",
                        "Changed since the last scan: run it again" if stale else "Press Run Network Scan above",
                        ACCENT,
                    ),
                    unsafe_allow_html=True,
                )

        if stale:
            st.caption("The mode, transit window or dispatch date changed since the last scan. Run the scan again to refresh.")
        if not scan:
            st.markdown(
                '<div class="scan-sub" style="margin:2px 0 10px 2px;">Until you run a scan the table shows days needed and window '
                "risk only (no weather, estimated road distance). A scan adds route weather for every hub and OSRM road distances.</div>",
                unsafe_allow_html=True,
            )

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
                key=lambda r: (
                    r["feasible"],
                    -(r["total_pct"] if r["total_pct"] is not None else -1.0),
                    -r["days_short"],
                    -r["dist"],
                ),
            )
        elif hub_sort == "Most Days Short":
            filtered = sorted(filtered, key=lambda r: (-r["days_short"], -r["dist"]))
        elif hub_sort == "Furthest Distance":
            filtered = sorted(filtered, key=lambda r: -r["dist"])
        else:
            filtered = sorted(filtered, key=lambda r: (r["state"], r["city"]))

        rows_html_parts = []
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
                provisional = "" if scan else "<span class='sub'>route only, no weather</span>"
                shown = "Infeasible" if not row["feasible"] else f'{row["total_pct"]:.0f}%'
                risk_cell = (
                    f'<strong>{shown}</strong>'
                    f'<span class="mini-bar"><div style="width: {min(row["total_pct"] / SCORE_BAR_MAX * 100.0, 100)}%; background: {STATUS_FILL[row["status"]]};"></div></span>{provisional}'
                )
                tag = f'<span class="{STATUS_TAG_CLASS[row["status"]]}">{row["status"]}</span>'
            rows_html_parts.append(
                f"<tr>"
                f"<td><strong>{row['city']}</strong>"
                f"<span class='sub'>{row['state']} · {terrain_cell}</span></td>"
                f"<td><strong>{row['dist']:,.0f} km</strong><span class='sub'>{row['dist_src']}</span></td>"
                f"<td><strong>{row['days']}d</strong></td>"
                f"<td>{days_cell}</td>"
                f"<td>{weather_cell}</td>"
                f"<td>{risk_cell}</td>"
                f"<td>{tag}</td>"
                f"</tr>"
            )

        rows_html = "".join(rows_html_parts)
        if not rows_html:
            rows_html = (
                f"<tr><td colspan='7' style='text-align:center; color:{TEXT_SUB}; padding:18px;'>"
                "No corridors match the selected filter.</td></tr>"
            )

        if scan:
            scanned_ok = [i for i in scan["items"].values() if i["ok"]]
            no_weather = sum(1 for i in scanned_ok if not i["result"]["weather_available"])
            wet = [
                i
                for i in scanned_ok
                if i["result"]["weather_available"] and i["result"]["weather_delay_penalty_pct"] > 0
            ]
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
            note = (
                "Estimate = days needed against your window, without weather, using straight-line distance x 1.25 as "
                "the road distance. Run a network scan to add route weather and OSRM road distances for every hub. "
            )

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
                "window_days": r["days"],
                "min_days_needed": r["min_days"],
                "days_short": r["days_short"],
                "comfortable_days": r["rec_days"],
                "feasible": r["feasible"],
                "route_penalty_pts": r["route_pts"],
                "weather_penalty_pts": r["weather_pts"],
                "est_risk_pct": r["total_pct"],
                "status": r["status"] or ("Scan failed" if r["scan_error"] else "Not scored yet"),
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