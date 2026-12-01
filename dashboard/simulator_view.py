from datetime import date, timedelta
import streamlit as st

from dashboard.api_client import MAX_WINDOW_DAYS, run_and_store_assessment
from dashboard.map import get_map_deck
from core.states_cities import ORIGIN_HUB
from dashboard.theme import (
    ACCENT,
    ACCENT_SOFT,
    CRIT_TEXT,
    STATUS_COLORS,
    STATUS_MODERATE,
    STATUS_STABLE,
    STATUS_TAG_CLASS,
    TEXT_MAIN,
    TEXT_SUB,
    format_weather_condition,
    generate_mitigation_action,
    get_terrain_profile,
    show_val,
)
from core.weather_utils import condition_label


def gauge_html(value_text, sub_text, pct, color):
    sweep = max(0.0, min(float(pct), 100.0)) * 3.6
    value_size = 30 if len(value_text) <= 5 else 20
    return (
        '<div style="display:flex; justify-content:center; margin:6px 0 14px;">'
        '<div style="position:relative; width:150px; height:150px;">'
        f'<div style="width:150px; height:150px; border-radius:50%; '
        f'background:conic-gradient({color} {sweep:.1f}deg, rgba(128,128,128,0.25) 0); '
        '-webkit-mask:radial-gradient(farthest-side, transparent calc(100% - 16px), #000 calc(100% - 15px)); '
        'mask:radial-gradient(farthest-side, transparent calc(100% - 16px), #000 calc(100% - 15px));"></div>'
        '<div style="position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center;">'
        f'<div style="font-size:{value_size}px; font-weight:800; color:{color}; line-height:1.1;">{value_text}</div>'
        f'<div style="font-size:11.5px; opacity:0.75;">{sub_text}</div>'
        '</div></div></div>'
    )


def _estimate_map_height(
    active_hub_rec,
    current_days,
    current_pred,
    current_what_if,
    active_status,
    min_needed_days,
):
    if not active_hub_rec:
        return 500

    height = 480
    if current_pred:
        height += 48
        if current_what_if:
            height += 52
        height += 90

        if active_status != STATUS_STABLE:
            height += 52
            if current_days < MAX_WINDOW_DAYS and min_needed_days > current_days:
                height += 46

    return max(500, min(height, 860))


def _render_map_footer(active_hub_rec, current_days, current_pred, dispatch):
    if not active_hub_rec:
        strip_text = (
            f"Origin: {ORIGIN_HUB} · Select a destination and run an assessment to inspect corridor telemetry."
        )
    elif current_pred:
        route_src = (
            "OSRM road corridor" if current_pred.get("road_source") == "osrm" else "Estimated road path"
        )
        dist_km = float(current_pred.get("road_km", active_hub_rec["dist"]))
        disp_str = date.fromisoformat(str(current_pred["weather_dispatch_date"])).strftime("%d %b")
        arr_str = date.fromisoformat(str(current_pred["weather_arrival_date"])).strftime("%d %b %Y")
        strip_text = (
            f"{ORIGIN_HUB} → {active_hub_rec['city']} · {dist_km:,.0f} km ({route_src}) · "
            f"Window: {disp_str} to {arr_str} ({current_days}d)"
        )
    else:
        arr_str = (dispatch + timedelta(days=int(current_days))).strftime("%d %b %Y")
        strip_text = (
            f"{ORIGIN_HUB} → {active_hub_rec['city']} · {float(active_hub_rec['dist']):,.0f} km · "
            f"Window: {dispatch.strftime('%d %b')} to {arr_str} ({current_days}d)"
        )

    st.markdown(
        f'<div style="display:flex; justify-content:space-between; align-items:center; '
        f'padding:8px 12px; margin-top:8px; border-radius:8px; '
        f'background:rgba(128,128,128,0.08); font-size:12px; color:{TEXT_SUB};">'
        f'<span>{strip_text}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_shipment_summary_card(
    active_hub_rec,
    current_days,
    current_mode,
    current_pred,
    current_what_if,
    dispatch,
    order_quantity,
    sales_per_customer,
    product_price,
    expected_payload,
):
    if not active_hub_rec:
        st.markdown(
            f'<div class="left-summary-card">'
            f'<div class="left-summary-head">'
            f'<span class="left-summary-title">Shipment Risk Summary</span>'
            f'<span class="tag-mod">Awaiting Selection</span>'
            f'</div>'
            f'<div class="left-summary-route" style="color: {TEXT_SUB};">From {ORIGIN_HUB} → Select Destination</div>'
            f'{gauge_html("--", "no score yet", 0, TEXT_SUB)}'
            f'<div class="left-stat-row"><span class="left-stat-label">Weather Penalty (route avg)</span><span class="left-stat-val">--</span></div>'
            f'<div class="left-stat-row"><span class="left-stat-label">Route Distance</span><span class="left-stat-val">--</span></div>'
            f'<div class="left-stat-row"><span class="left-stat-label">Shipping Mode</span><span class="left-stat-val">--</span></div>'
            f'<div class="left-stat-row"><span class="left-stat-label">Worst Conditions</span><span class="left-stat-val">--</span></div>'
            f'<div class="left-stat-row"><span class="left-stat-label">Est. Arrival</span><span class="left-stat-val">--</span></div>'
            f'<div class="left-advisory">Choose a <strong>Destination State</strong> and <strong>Destination City</strong> above, then press <strong>Run Risk Assessment</strong>.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        return STATUS_MODERATE, 500

    weather_info = {"available": False, "precip": None, "wind": None, "temp_c": None, "condition": "UNAVAILABLE"}
    weather_pct = 0.0
    if current_pred:
        route_values = current_pred["weather"]
        weather_info["available"] = current_pred["weather_available"]
        if weather_info["available"]:
            weather_pct = current_pred["weather_delay_penalty_pct"]
            weather_info.update(
                precip=route_values["worst_precip_mm"],
                wind=route_values["worst_wind_kmh"],
                temp_c=route_values["temp_c_avg"],
                condition=condition_label(
                    route_values["worst_precip_mm"] or 0.0,
                    route_values["worst_wind_kmh"] or 0.0,
                    route_values.get("worst_temp_c"),
                ),
            )
        else:
            st.warning(
                "Route weather is unavailable. No weather penalty is applied, so the score shown is the route penalty only."
            )

    if current_pred:
        active_total_pct = round(current_pred["risk_score_pct"], 1)
        active_status = current_pred["status"]
        total_color = STATUS_COLORS[active_status]
        status_badge = f'<span class="{STATUS_TAG_CLASS[active_status]}">{active_status}</span>'
        gauge = gauge_html(
            "Infeasible" if not current_pred["feasible"] else f"{active_total_pct:.0f}",
            "window too short" if not current_pred["feasible"] else "risk points",
            active_total_pct,
            total_color,
        )
    else:
        active_total_pct = 0.0
        active_status = STATUS_MODERATE
        total_color = TEXT_SUB
        status_badge = '<span class="tag-mod">READY TO SCORE</span>'
        gauge = gauge_html("Ready", "press Run", 0, TEXT_SUB)

    if current_pred:
        arrival_text = date.fromisoformat(str(current_pred["weather_arrival_date"])).strftime("%d %b %Y")
        window_text = f'{date.fromisoformat(str(current_pred["weather_dispatch_date"])).strftime("%d %b")} to {arrival_text}'
        route_km = current_pred["road_km"]
        route_note = "road, OSRM" if current_pred["road_source"] == "osrm" else "road, estimated"
    else:
        arrival_text = (dispatch + timedelta(days=int(current_days))).strftime("%d %b %Y")
        window_text = f'{dispatch.strftime("%d %b")} to {arrival_text}'
        route_km = active_hub_rec["dist"]
        route_note = "straight line"

    weather_display = format_weather_condition(
        weather_info["condition"], weather_info["precip"], weather_info["wind"]
    )
    if current_pred and weather_info["available"]:
        worst_text = (
            f'{route_values["worst_date"]} near {route_values["worst_lat"]:.1f}, {route_values["worst_lon"]:.1f}'
            f' (+{current_pred["weather_worst_penalty_pct"]:.1f} pts)'
        )
        avg_text = f'{show_val(route_values["precip_mm_avg"], " mm")} · {show_val(route_values["wind_kmh_avg"], " km/h")}'
        temp_text = show_val(route_values["temp_c_avg"], " °C")
    else:
        worst_text = avg_text = temp_text = "n/a"

    if current_pred and current_pred.get("ml_available"):
        ml_text = f'{current_pred["ml_base_risk_pct"]:.0f}% late · not in score'
    elif current_pred:
        ml_text = "Unavailable"
    else:
        ml_text = "--"

    penalty_text = "Unavailable" if (current_pred and not weather_info["available"]) else f"+{weather_pct:.1f} pts"
    days_text = "--"
    min_needed_days = int(current_days)
    if current_pred:
        min_needed_days = int(current_pred.get("min_days", current_pred.get("days_needed", current_days)))
        if current_pred["days_short"] > 0:
            days_text = (
                f"{min_needed_days} d needed · {current_pred['days_short']} d short of your {current_days} d"
            )
        else:
            spare = current_days - min_needed_days
            days_text = f"{min_needed_days} d needed · {spare} d to spare" if spare else f"{min_needed_days} d needed · no spare"

    mode_text = current_mode

    terrain_info = get_terrain_profile(active_hub_rec["state"], active_hub_rec["dist"])

    terrain_html = ""
    if current_pred:
        speed_pct = current_pred["terrain_speed_factor"] * 100.0
        pct_width = int(min(speed_pct, 100.0))
        terrain_html = (
            '<div class="terrain-box">'
            '<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">'
            f'<strong>Region terrain:</strong> <span>{terrain_info["type"]}</span>'
            "</div>"
            f'<div style="font-size:11.5px; color:{TEXT_SUB}; margin-bottom:6px;">{terrain_info["gradient_desc"]}</div>'
            '<div style="display:flex; align-items:center; font-size:11.5px;">'
            f'<span style="font-weight:700;">Terrain speed on this route: {speed_pct:.0f}% of normal</span>'
            f'<span class="mini-bar" style="width:90px; margin-left:10px;"><div style="width:{pct_width}%; background:{terrain_info["color"]};"></div></span>'
            "</div></div>"
        )

    target_days = min(max(min_needed_days, int(current_days) + 1), MAX_WINDOW_DAYS)

    action_html = ""
    if current_pred:
        if not current_pred["feasible"]:
            action_text = f"Window too short. Use at least {min_needed_days} days."
        elif current_pred["days_short"] > 0:
            action_text = f"{current_pred['days_short']} day(s) short. Try {target_days} days or a faster mode."
        elif active_status == STATUS_STABLE:
            action_text = "Window covers the route. No action needed."
        else:
            action_text = "Window is tight. A longer window or a faster mode lowers the risk."
        action_html = (
            f'<div style="border-left:4px solid {total_color}; background:rgba(128,128,128,0.10); '
            f'padding:8px 12px; border-radius:6px; font-size:13px; font-weight:700; margin:0 0 10px;">{action_text}</div>'
        )

    what_if_html = ""
    if current_pred and current_what_if:
        before = "infeasible" if not current_pred["feasible"] else f"{active_total_pct:.0f}%"
        after = "still infeasible" if not current_what_if["next_feasible"] else f'{current_what_if["next_total_pct"]:.0f}%'
        what_if_html = (
            '<div class="whatif-box">'
            f'<strong>What-If (Set to {target_days}d):</strong> '
            f'Estimated delay risk moves from <strong>{before}</strong> to <strong>{after}</strong>.'
            "</div>"
        )

    mitigation_html = (
        generate_mitigation_action(active_status, expected_payload, weather_info, active_hub_rec)
        if current_pred
        else (
            f'<div class="mitigation-box" style="border-left: 4px solid {ACCENT}; background: {ACCENT_SOFT};">'
            f'<div style="font-size: 12px; color: {TEXT_MAIN};">'
            "<em>Click <strong>Run Risk Assessment</strong> to generate risk scoring, what-if comparison, and mitigation advice.</em>"
            "</div></div>"
        )
    )

    st.markdown(
        f'<div class="left-summary-card">'
        f'<div class="left-summary-head">'
        f'<span class="left-summary-title">Shipment Risk Summary</span>'
        f'{status_badge}'
        f'</div>'
        f'<div class="left-summary-route">'
        f'Delhi HQ → {active_hub_rec["city"]}, {active_hub_rec["state"]} · {current_days}d window'
        f'</div>'
        f'{gauge}'
        f'{action_html}'
        f'<div class="left-stat-row"><span class="left-stat-label">Weather Penalty (route avg)</span><span class="left-stat-val" style="color: {CRIT_TEXT if weather_pct > 0 else TEXT_MAIN};">{penalty_text}</span></div>'
        f'<div class="left-stat-row"><span class="left-stat-label">ML Base Risk (DataCo, non-Indian data)</span><span class="left-stat-val">{ml_text}</span></div>'
        f'<div class="left-stat-row"><span class="left-stat-label">Days Needed</span><span class="left-stat-val">{days_text}</span></div>'
        f'<div class="left-stat-row"><span class="left-stat-label">Route Distance</span><span class="left-stat-val">{route_km:,.0f} km ({route_note})</span></div>'
        f'<div class="left-stat-row"><span class="left-stat-label">Shipping Mode</span><span class="left-stat-val">{mode_text}</span></div>'
        f'<div class="left-stat-row"><span class="left-stat-label">Weather Window</span><span class="left-stat-val">{window_text}</span></div>'
        f'<div class="left-stat-row"><span class="left-stat-label">Worst Conditions</span><span class="left-stat-val">{weather_display}</span></div>'
        f'<div class="left-stat-row"><span class="left-stat-label">Est. Arrival</span><span class="left-stat-val">{arrival_text}</span></div>'
        f'{what_if_html}'
        f'{mitigation_html}'
        f'</div>',
        unsafe_allow_html=True,
    )

    if current_pred and active_status != STATUS_STABLE:
        st.write("")
        if active_status == STATUS_MODERATE and current_mode == "Standard Class":
            if st.button("Apply Second Class Upgrade & Re-Score", use_container_width=True):
                st.session_state["pending_mode_update"] = "Second Class"
                run_and_store_assessment(
                    active_hub_rec,
                    order_quantity,
                    sales_per_customer,
                    product_price,
                    "Second Class",
                    current_days,
                    dispatch,
                )
                st.rerun()
        elif current_mode != "First Class":
            if st.button("Apply First Class Upgrade & Re-Score", use_container_width=True):
                st.session_state["pending_mode_update"] = "First Class"
                run_and_store_assessment(
                    active_hub_rec,
                    order_quantity,
                    sales_per_customer,
                    product_price,
                    "First Class",
                    current_days,
                    dispatch,
                )
                st.rerun()

        if current_days < MAX_WINDOW_DAYS and min_needed_days > current_days:
            if st.button(f"Set Transit Window to {target_days}d & Re-Score", use_container_width=True):
                st.session_state["pending_days_update"] = target_days
                run_and_store_assessment(
                    active_hub_rec,
                    order_quantity,
                    sales_per_customer,
                    product_price,
                    current_mode,
                    target_days,
                    dispatch,
                )
                st.rerun()

    map_height = _estimate_map_height(
        active_hub_rec=active_hub_rec,
        current_days=current_days,
        current_pred=current_pred,
        current_what_if=current_what_if,
        active_status=active_status,
        min_needed_days=min_needed_days,
    )
    return active_status, map_height


def render_simulator_page(
    active_hub,
    committed_days,
    shipping_mode,
    prediction,
    what_if_data,
    dispatch_date,
    order_quantity,
    sales_per_customer,
    product_price,
    expected_payload,
):
    left_col, right_col = st.columns([1.15, 2.35], gap="medium")
    with left_col:
        current_status, map_height = render_shipment_summary_card(
            active_hub,
            committed_days,
            shipping_mode,
            prediction,
            what_if_data,
            dispatch_date,
            order_quantity,
            sales_per_customer,
            product_price,
            expected_payload,
        )
    with right_col:
        deck = get_map_deck(active_hub, current_status, prediction is not None)
        st.pydeck_chart(deck, width="stretch", height=map_height)
        _render_map_footer(active_hub, committed_days, prediction, dispatch_date)