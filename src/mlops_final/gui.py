"""Small Streamlit form that sends feature values to the inference API."""

import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen

import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Breast Cancer Classifier", page_icon="🩺")
st.title("Breast Cancer Classification")
st.caption(
    "Enter the eight measurements used by the Wisconsin diagnostic model. "
    "This demo is not medical advice."
)

defaults = {
    "mean_radius": 14.0,
    "mean_texture": 19.0,
    "mean_perimeter": 90.0,
    "mean_area": 600.0,
    "mean_smoothness": 0.1,
    "mean_concavity": 0.1,
    "mean_concave_points": 0.05,
    "worst_radius": 16.0,
}

with st.form("prediction"):
    values = {
        name: st.number_input(name.replace("_", " ").title(), min_value=0.0, value=value)
        for name, value in defaults.items()
    }
    submitted = st.form_submit_button("Classify")

if submitted:
    request = Request(
        f"{API_URL}/predict",
        data=json.dumps(values).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=10) as response:
            result = json.loads(response.read())
        st.metric("Prediction", result["label"].title())
        st.write(
            f"Estimated probability of malignancy: "
            f"{result['probability_malignant']:.1%} "
            f"(decision threshold {result['threshold']:.1%})"
        )
    except (URLError, TimeoutError, ValueError) as error:
        st.error(f"Could not reach the prediction API: {error}")
