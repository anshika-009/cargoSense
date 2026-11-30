"""CargoSense Streamlit entrypoint: route controls and workspace navigation."""

from datetime import date, timedelta
import streamlit as st

from dashboard.api_client import build_payload, run_and_store_assessment
from dashboard.corridor import render_corridor_intelligence, render_method_sidebar
from core.route_weather import FORECAST_HORIZON_DAYS
from dashboard.simulator_view import render_simulator_page
from core.states_cities import INDIA_STATES_CITIES, ORIGIN_HUB, get_hub_record
from dashboard.theme import apply_theme_and_header

ORDER_VALUE_HELP = "Used for order value and SLA exposure only. It does not change the delay-risk score."

st.set_page_config(
    page_title="CargoSense — 3D Telemetry & Route Analysis",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "pending_mode_update" in st.session_state:
    st.session_state["shipping_mode_input"] = st.session_state.pop("pending_mode_update")
if "pending_days_update" in st.session_state:
    st.session_state["committed_days_input"] = st.session_state.pop("pending_days_update")

# --- HEADER & BRANDING (TOP) ---
current_view = st.session_state.get("workspace_view", "Pre-Dispatch Risk Simulator")
is_corridor = current_view == "Network Corridor Intelligence"
apply_theme_and_header(current_view)

# The corridor page draws fewer widgets, and Streamlit forgets the value of a widget it does not draw.
# Re-store those values so the simulator page still has them when the user switches back.
for _key in ("dest_state", "dest_city", "qty_input", "sales_input", "price_input"):
    if _key in st.session_state:
        st.session_state[_key] = st.session_state[_key]
st.session_state.setdefault("qty_input", 1)
st.session_state.setdefault("sales_input", 5000.0)
st.session_state.setdefault("price_input", 1000.0)
if st.session_state.get("dispatch_date_input", date.today()) < date.today():
    st.session_state["dispatch_date_input"] = date.today()
st.session_state.setdefault("dispatch_date_input", date.today())

# --- HORIZONTAL CARGOSENSE CONSOLE ---
state_list = sorted(INDIA_STATES_CITIES.keys())


def forget_city():
    st.session_state.pop("dest_city", None)


def mode_input():
    return st.selectbox(
        "Shipping Mode",
        ["Standard Class", "First Class", "Second Class", "Same Day"],
        key="shipping_mode_input",
    )


def days_input():
    return st.slider("Transit Window (Days)", 1, 10, 3, key="committed_days_input")


def date_input():
    return st.date_input(
        "Dispatch Date",
        min_value=date.today(),
        max_value=date.today() + timedelta(days=FORECAST_HORIZON_DAYS - 1),
        key="dispatch_date_input",
    )


def view_input():
    # Same place on both pages, so switching pages does not move the control under the cursor.
    return st.radio(
        "Workspace View",
        ["Pre-Dispatch Risk Simulator", "Network Corridor Intelligence"],
        key="workspace_view",
        horizontal=True,
        label_visibility="collapsed",
    )


run_clicked = False
scan_clicked = False

nav_choice = view_input()
page = st.container(key="page_corridor" if is_corridor else "page_simulator")

with page, st.container(border=True, key="console"):
    if is_corridor:
        # The scan covers every hub, and the score does not use quantity, sales or price, so only these four matter.
        c_mode, c_days, c_date, c_scan = st.columns([1.4, 1.8, 1.4, 1.4], vertical_alignment="bottom")
        with c_mode:
            shipping_mode = mode_input()
        with c_days:
            committed_days = days_input()
        with c_date:
            dispatch_date = date_input()
        with c_scan:
            scan_clicked = st.button("Run Network Scan", type="primary", use_container_width=True, key="run_scan")
        selected_state = st.session_state.get("dest_state")
        selected_city = st.session_state.get("dest_city")
    else:
        st.markdown('<div class="console-title">CargoSense Console — Route &amp; Order Controls</div>', unsafe_allow_html=True)
        c_origin, c_state, c_city, c_mode, c_days = st.columns([1.3, 1.4, 1.4, 1.3, 1.3])
        with c_origin:
            st.text_input("Origin Hub (Default)", value=ORIGIN_HUB, disabled=True)
        with c_state:
            selected_state = st.selectbox(
                "Destination State",
                options=state_list,
                index=None,
                placeholder="Select destination state",
                key="dest_state",
                on_change=forget_city,
            )
        with c_city:
            if selected_state:
                selected_city = st.selectbox(
                    "Destination City",
                    options=[item["city"] for item in INDIA_STATES_CITIES[selected_state]],
                    index=None,
                    placeholder="Select destination city",
                    key="dest_city",
                )
            else:
                selected_city = st.selectbox(
                    "Destination City",
                    options=[],
                    index=None,
                    placeholder="Select state first",
                    disabled=True,
                )
        with c_mode:
            shipping_mode = mode_input()
        with c_days:
            committed_days = days_input()

        c_qty, c_sales, c_price, c_date, c_run = st.columns([1.0, 1.2, 1.2, 1.5, 1.6], vertical_alignment="bottom")
        with c_qty:
            st.number_input("Quantity", min_value=1, step=1, key="qty_input", help=ORDER_VALUE_HELP)
        with c_sales:
            st.number_input("Sales (₹)", min_value=0.0, step=100.0, key="sales_input", help=ORDER_VALUE_HELP)
        with c_price:
            st.number_input("Price (₹)", min_value=0.0, step=100.0, key="price_input", help=ORDER_VALUE_HELP)
        with c_date:
            dispatch_date = date_input()
        with c_run:
            run_clicked = st.button("Run Risk Assessment", type="primary", use_container_width=True, key="run_assessment")

order_quantity = st.session_state["qty_input"]
sales_per_customer = st.session_state["sales_input"]
product_price = st.session_state["price_input"]


active_hub = (
    get_hub_record(selected_state, selected_city)
    if (selected_state and selected_city)
    else None
)

if run_clicked:
    if not selected_state or not selected_city or not active_hub:
        st.warning("Please choose both a Destination State and Destination City first.")
    else:
        run_and_store_assessment(
            active_hub,
            order_quantity,
            sales_per_customer,
            product_price,
            shipping_mode,
            committed_days,
            dispatch_date,
        )

expected_payload = (
    build_payload(
        active_hub, order_quantity, sales_per_customer, product_price,
        shipping_mode, committed_days, dispatch_date,
    )
    if active_hub
    else None
)

stored_prediction = st.session_state.get("prediction")
prediction = (
    stored_prediction["result"]
    if (
        expected_payload
        and stored_prediction
        and stored_prediction.get("payload") == expected_payload
    )
    else None
)
what_if_data = (
    stored_prediction.get("what_if")
    if (
        expected_payload
        and stored_prediction
        and stored_prediction.get("payload") == expected_payload
    )
    else None
)

if nav_choice == "Network Corridor Intelligence":
    render_method_sidebar()

with page:
    if nav_choice == "Pre-Dispatch Risk Simulator":
        render_simulator_page(
            active_hub=active_hub,
            committed_days=committed_days,
            shipping_mode=shipping_mode,
            prediction=prediction,
            what_if_data=what_if_data,
            dispatch_date=dispatch_date,
            order_quantity=order_quantity,
            sales_per_customer=sales_per_customer,
            product_price=product_price,
            expected_payload=expected_payload,
        )
    else:
        render_corridor_intelligence(
            committed_days,
            qty=order_quantity,
            sales=sales_per_customer,
            shipping_mode=shipping_mode,
            price=product_price,
            dispatch_date=dispatch_date,
            scan_clicked=scan_clicked,
        )
