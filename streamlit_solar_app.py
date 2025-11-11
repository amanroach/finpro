import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

st.set_page_config(page_title="Solar Predictor", layout="wide")

# ---------- Helper functions ----------
@st.cache_resource
def load_model(bundle_path="solar_model_top5.joblib"):
    if not os.path.exists(bundle_path):
        return None
    return joblib.load(bundle_path)


def predict_from_bundle(bundle, input_dict):
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]
    df = pd.DataFrame([input_dict])[features]
    X_scaled = scaler.transform(df)
    pred = model.predict(X_scaled)[0]
    return float(pred)


# Simple appliance power (kW) reference - approximate average values
APPLIANCE_POWERS_KW = {
    "LED Bulb (5W)": 0.005,
    "Ceiling Fan": 0.075,
    "TV": 0.10,
    "Laptop": 0.065,
    "Refrigerator (avg)": 0.15,
    "Washing Machine (running)": 0.5,
    "Water Pump (small)": 0.75,
    "Window AC (small)": 1.0,
    "Split AC (small-medium)": 1.5,
}


def suggest_appliances(available_kw):
    possible = [name for name, kw in APPLIANCE_POWERS_KW.items() if kw <= available_kw]
    # Greedy combination: pick largest appliances first while capacity remains
    combos = []
    remaining = available_kw
    for name, kw in sorted(APPLIANCE_POWERS_KW.items(), key=lambda x: -x[1]):
        if kw <= remaining:
            combos.append(name)
            remaining -= kw
    return possible, combos


# ---------- Load model bundle ----------
bundle = load_model("solar_model_top5.joblib")

# ---------- Sidebar navigation ----------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Predict", "Dashboard", "About Us"])

# ---------- Home Page ----------
if page == "Home":
    st.title("🌞 Solar Power Predictor")
    st.markdown(
        "This small Streamlit app loads a simplified machine learning model (top-5 features) and predicts solar generated power (kW) from 5 inputs.\n\n"
        "Use the **Predict** page to enter values. The **Dashboard** shows recent predictions recorded in your session."
    )
    st.info("Make sure `solar_model_top5.joblib` is in the same folder as this app or edit the path in the source.")

    st.header("Quick start")
    st.write("1. Place `solar_model_top5.joblib` into the app folder.\n2. Run `streamlit run streamlit_solar_app.py`.\n3. Open the Predict tab and enter the 5 values.")

# ---------- Predict Page ----------
elif page == "Predict":
    st.title("Predict — Enter 5 Values")

    if bundle is None:
        st.error("Model bundle `solar_model_top5.joblib` not found.\nPlease place it in the app directory.\nYou can export your simplified model bundle from Colab as described in the notebook.")
        st.stop()

    features = bundle["features"]
    st.write("Model expects these features (top 5):", features)

    # Build a form for the 5 inputs
    with st.form(key="predict_form"):
        inputs = {}
        cols = st.columns(5)
        for i, feat in enumerate(features):
            with cols[i % 5]:
                # Heuristics for widget type
                if "humidity" in feat.lower() or "cover" in feat.lower():
                    val = st.number_input(feat, min_value=0.0, max_value=100.0, value=30.0, format="%.2f")
                elif "angle" in feat.lower() or "azimuth" in feat.lower() or "zenith" in feat.lower():
                    val = st.number_input(feat, min_value=0.0, max_value=360.0, value=30.0, format="%.3f")
                else:
                    val = st.number_input(feat, value=0.0, format="%.3f")
                inputs[feat] = val

        submitted = st.form_submit_button("Predict")

    if submitted:
        try:
            pred_kw = predict_from_bundle(bundle, inputs)
            st.success(f"Predicted Generated Power: {pred_kw:.2f} kW")

            # Suggest appliances
            possible, combo = suggest_appliances(pred_kw)
            st.subheader("Which appliances can run (individually):")
            if possible:
                for ap in possible:
                    st.write(f"- {ap} ({APPLIANCE_POWERS_KW[ap]:.3f} kW)")
            else:
                st.write("None of the listed appliances can be powered continuously by this predicted output.")

            st.subheader("Greedy combination (sample simultaneous set):")
            if combo:
                st.write(", ".join(combo))
            else:
                st.write("No common appliance combinations fit under this power.")

            # Save prediction to session state for dashboard
            if "history" not in st.session_state:
                st.session_state.history = []
            st.session_state.history.append({
                "timestamp": datetime.now(),
                **inputs,
                "pred_kw": pred_kw,
            })

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ---------- Dashboard Page ----------
elif page == "Dashboard":
    st.title("Dashboard — Recent Predictions")
    if "history" not in st.session_state or len(st.session_state.history) == 0:
        st.info("No predictions in this session yet. Make a prediction first on the Predict page.")
    else:
        df_hist = pd.DataFrame(st.session_state.history)
        df_hist = df_hist.sort_values("timestamp")
        st.subheader("Recent predictions")
        st.dataframe(df_hist.style.format({"pred_kw": "{:.3f}"}))

        st.subheader("Predicted power over time")
        st.line_chart(df_hist.set_index("timestamp")["pred_kw"])

        st.subheader("Input distributions (histograms)")
        for feat in bundle["features"]:
            st.write(f"### {feat}")
            st.bar_chart(df_hist.set_index("timestamp")[feat])

# ---------- About Us Page ----------
elif page == "About Us":
    st.title("About Us")
    st.markdown(
        "**Solar Predictor App** — lightweight Streamlit demo to predict solar generated power from a simplified ML model.\n\n"
        "This app was created to demonstrate: data-driven prediction, a compact input surface (top-5 features), and a simple appliance-suggestion helper."
    )
    st.markdown("---")
    st.markdown("**How it works**: The app loads a joblib bundle containing `model`, `scaler`, and `features`. The `Predict` page dynamically builds inputs for those `features`, scales them with the stored scaler, and uses the model to predict kW.\n\n")
    st.markdown("If you want a deployed version (Heroku, Railway, Streamlit Cloud), or a prettier frontend, I can prepare deployment instructions.")

# ---------- Footer ----------
st.markdown("---")
st.caption("Built with ❤️ — change the model path if your bundle is located elsewhere.")
