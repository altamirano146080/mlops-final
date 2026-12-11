"""Streamlit GUI with an interactive map to select latitude and longitude for earthquake prediction."""

import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen

import folium
import streamlit as st
from streamlit_folium import st_folium

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Earthquake Significance Classifier", page_icon="🌍")
st.title("Earthquake Significance Classification")
st.caption(
    "Click on the map to select latitude and longitude, then enter the seismic "
    "measurements to predict whether an earthquake is significant (magnitude >= 5.0)."
)

if "latitude" not in st.session_state:
    st.session_state.latitude = 35.6762
if "longitude" not in st.session_state:
    st.session_state.longitude = 139.6503

st.subheader("1. Select Location on Map")
m = folium.Map(
    location=[st.session_state.latitude, st.session_state.longitude],
    zoom_start=3,
)
folium.Marker(
    [st.session_state.latitude, st.session_state.longitude],
    tooltip=f"Selected: ({st.session_state.latitude:.4f}, {st.session_state.longitude:.4f})",
).add_to(m)

map_data = st_folium(m, height=350, width=700, key="earthquake_map")
if map_data and map_data.get("last_clicked"):
    clicked_lat = float(map_data["last_clicked"]["lat"])
    clicked_lon = float(map_data["last_clicked"]["lng"])
    if (
        abs(clicked_lat - st.session_state.latitude) > 1e-6
        or abs(clicked_lon - st.session_state.longitude) > 1e-6
    ):
        st.session_state.latitude = max(-90.0, min(90.0, clicked_lat))
        st.session_state.longitude = max(-180.0, min(180.0, clicked_lon))
        st.rerun()

st.subheader("2. Seismic Parameters")
with st.form("prediction"):
    col1, col2 = st.columns(2)
    with col1:
        latitude = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=float(st.session_state.latitude),
            format="%.4f",
        )
        depth = st.number_input("Depth (km)", min_value=0.0, value=35.0)
        gap = st.number_input("Azimuthal Gap (deg)", min_value=0.0, max_value=360.0, value=95.0)
        rms = st.number_input("RMS Travel Time Residual (s)", min_value=0.0, value=0.6)
    with col2:
        longitude = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=float(st.session_state.longitude),
            format="%.4f",
        )
        nst = st.number_input("Number of Stations (nst)", min_value=0.0, value=45.0)
        dmin = st.number_input("Min Station Distance (deg)", min_value=0.0, value=2.5)

    submitted = st.form_submit_button("Classify Earthquake")

if submitted:
    payload = {
        "latitude": latitude,
        "longitude": longitude,
        "depth": depth,
        "nst": nst,
        "gap": gap,
        "dmin": dmin,
        "rms": rms,
    }
    request = Request(
        f"{API_URL}/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=10) as response:
            result = json.loads(response.read())
        st.metric("Prediction", result["label"].title())
        st.write(
            f"Estimated probability of significant earthquake (mag >= 5.0): "
            f"{result['probability_significant']:.1%} "
            f"(decision threshold {result['threshold']:.1%})"
        )
    except (URLError, TimeoutError, ValueError) as error:
        st.error(f"Could not reach the prediction API: {error}")
