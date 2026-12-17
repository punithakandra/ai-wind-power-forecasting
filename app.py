"""Streamlit dashboard: wind forecast.  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from live_wind import curve_accuracy, fetch_wind, forecast, train_power_curve
from wind_forecast import RATED_KW

SITES = {
    "Anantapur, Andhra Pradesh": (14.68, 77.60),
    "Chitradurga, Karnataka": (14.23, 76.40),
    "Muppandal, Tamil Nadu": (8.25, 77.55),
    "Kutch, Gujarat": (23.73, 69.86),
    "Custom": None,
}

st.set_page_config(page_title="Wind Power Forecast", page_icon="💨", layout="wide")
st.title("💨 Wind Power Forecast")
st.caption("Short-term forecasts from a turbine's own history, plus a live 3-day outlook from forecast wind.")

tab_live, tab_short, tab_pen = st.tabs(["Live 3-day outlook", "1 to 6 hour forecasts", "Deviation penalty estimate"])


@st.cache_resource(show_spinner="Training the power-curve model...")
def get_model():
    return train_power_curve()


@st.cache_data(ttl=3600, show_spinner="Downloading live wind forecast...")
def get_live(lat, lon):
    return forecast(get_model(), fetch_wind(lat, lon))


@st.cache_data(show_spinner="Checking accuracy on unseen months...")
def get_curve_accuracy():
    return curve_accuracy()


with tab_live:
    site = st.selectbox("Site", list(SITES))
    if SITES[site]:
        lat, lon = SITES[site]
    else:
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude", -90.0, 90.0, 14.68, format="%.3f")
        lon = c2.number_input("Longitude", -180.0, 180.0, 77.60, format="%.3f")
    try:
        fc = get_live(lat, lon)
    except Exception as e:
        st.error(f"Could not get live weather: {e}")
        st.stop()

    daily = fc.groupby(fc["time"].dt.date)["predicted_power_kw"].agg(["sum", "mean"])
    cols = st.columns(len(daily))
    for col, (day, row) in zip(cols, daily.iterrows()):
        col.metric(f"{day:%a %d %b}", f"{row['sum']:,.0f} kWh", f"capacity factor {100 * row['mean'] / RATED_KW:.0f}%", delta_color="off")
    st.line_chart(fc.set_index("time")[["predicted_power_kw"]], y_label="Predicted power (kW)")
    acc = get_curve_accuracy()
    st.caption(
        f"Power-curve model, if wind speed were known exactly: average error {acc['MAE (% of rated)']}% of rated power, "
        f"R² {acc['R2']} on months it never saw. Real forecast error also includes the weather forecast's own error."
    )
    st.warning("Demo: a Turkish 3.6 MW turbine's learned power curve applied to forecast wind at this site (100 m height, no air-density correction).")

with tab_short:
    try:
        res = pd.read_csv("outputs/results.csv")
        st.dataframe(res, hide_index=True, width="stretch")
        st.caption("Error is a percentage of the 3,600 kW rated power. Tested on whole months held out from training.")
        st.image("outputs/1_error_by_horizon.png")
        st.image("outputs/2_week_3h_ahead.png")
    except FileNotFoundError:
        st.info("Run `python wind_forecast.py` to create these results.")

with tab_pen:
    try:
        st.dataframe(pd.read_csv("outputs/penalty.csv"), hide_index=True, width="stretch")
        st.caption("Illustrative: the tolerance band, slabs and tariff are placeholders. Compare rows with each other; don't quote the numbers.")
    except FileNotFoundError:
        st.info("Run `python dsm_wind.py` to create this table.")
