import streamlit as st
import pandas as pd
import numpy as np
import os
from pathlib import Path
import joblib
import sys

# app/templates/disease_prediction_enhanced.py -> project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.recommendations import get_recommendations, bundle_to_html

# Set page config
st.set_page_config(
    page_title="Disease Risk Prediction and Recommendation System",
    page_icon="🏥",
    layout="wide",
)
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_resource
def load_artifacts():
    """Load preprocessor + model artifacts for each disease.

    Returns a dict keyed by prefix ("heart", "lung", "kidney"). If a model or
    preprocessor is missing, that entry is simply omitted.
    """

    artifacts: dict[str, dict[str, object]] = {}

    for prefix in ("heart", "lung", "kidney"):
        pre_path = PROCESSED_DATA_DIR / f"{prefix}_preprocessor.pkl"
        model_path = MODELS_DIR / f"{prefix}_model.pkl"
        if pre_path.exists() and model_path.exists():
            try:
                preprocessor = joblib.load(pre_path)
                model = joblib.load(model_path)
            except Exception as e:  # pragma: no cover - defensive
                st.warning(f"Could not load artifacts for {prefix}: {e}")
                continue

            artifacts[prefix] = {
                "preprocessor": preprocessor,
                "model": model,
            }

    return artifacts


ARTIFACTS = load_artifacts()


# ---------------------------------------------------------------------------
# Helpers for risk interpretation
# ---------------------------------------------------------------------------


def render_risk_interpretation(disease_label: str, probability: int, risk_label: str) -> None:
    """Render a short textual interpretation of the risk band."""

    if probability >= 70:
        msg = (
            f"The model output suggests a **high** predicted risk of {disease_label.lower()} "
            f"(approx. {probability}%). This pattern typically warrants timely clinical review."
        )
    elif probability >= 40:
        msg = (
            f"The model output suggests a **moderate** predicted risk of {disease_label.lower()} "
            f"(approx. {probability}%). A structured discussion with a clinician is advisable."
        )
    else:
        msg = (
            f"The model output suggests a **low** predicted risk of {disease_label.lower()} in this pattern "
            f"(approx. {probability}%). Routine prevention and monitoring remain important."
        )

    st.info(msg)


# ---------------------------------------------------------------------------
# CSS / layout
# ---------------------------------------------------------------------------

st.markdown(
    """
<style>
/* Medical Background Theme */
body {
    background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 50%, #e8f5e8 100%);
    background-attachment: fixed;
}

.stApp {
    background: transparent;
}

/* Header Styles */
.main-header {
    background: linear-gradient(135deg, #00acc1 0%, #7e57c2 50%, #43a047 100%);
    padding: 2rem;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.15);
    position: relative;
    overflow: hidden;
}

.main-title {
    font-size: 2.5rem;
    font-weight: bold;
    margin-bottom: 1rem;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    position: relative;
    z-index: 1;
}

/* Disease Cards */
.disease-card {
    background: white;
    padding: 2rem;
    border-radius: 20px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    margin-bottom: 1.5rem;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}

.disease-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 5px;
    background: linear-gradient(90deg, var(--card-color) 0%, var(--card-color-light) 100%);
}

.disease-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 15px 40px rgba(0, 0, 0, 0.15);
}

/* Disease-specific colors */
.disease-card.heart { --card-color: #e53935; --card-color-light: #ff6b6b; }
.disease-card.lung { --card-color: #1e88e5; --card-color-light: #64b5f6; }
.disease-card.kidney { --card-color: #43a047; --card-color-light: #66bb6a; }

.medical-icon {
    width: 200px;
    height: 200px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 20px;
    background: linear-gradient(135deg, #f5f5f5 0%, #e0e0e0 100%);
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    transition: all 0.3s ease;
    margin: 0 auto 1rem auto;
}

.medical-icon:hover {
    transform: scale(1.05);
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.2);
}

/* Form Styles */
.form-container {
    background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
    padding: 2rem;
    border-radius: 20px;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
    border: 2px solid #ffb74d;
}

.recommendation-card {
    background: linear-gradient(135deg, #e8f5e8 0%, #c8e6c9 100%);
    padding: 2rem;
    border-radius: 20px;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
    border-left: 5px solid #4caf50;
}

.result-card {
    background: white;
    padding: 2rem;
    border-radius: 20px;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
    margin-bottom: 1.5rem;
    border-left: 5px solid var(--result-color);
}

.result-card.high-risk { --result-color: #f44336; }
.result-card.moderate-risk { --result-color: #ff9800; }
.result-card.low-risk { --result-color: #4caf50; }

/* Enhanced Buttons */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.8rem 2rem;
    font-weight: bold;
    font-size: 1.1rem;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
}

.stButton > button:hover {
    background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
}

/* Sidebar styling */
.sidebar .sidebar-content {
    background: linear-gradient(135deg, #f3e5f5 0%, #e1bee7 100%);
}

/* Risk indicators */
.risk-high {
    background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
    border: 2px solid #f44336;
    color: #c62828;
}

.risk-moderate {
    background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
    border: 2px solid #ff9800;
    color: #ef6c00;
}

.risk-low {
    background: linear-gradient(135deg, #e8f5e8 0%, #c8e6c9 100%);
    border: 2px solid #4caf50;
    color: #2e7d32;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# SVG loading helpers
# ---------------------------------------------------------------------------


def load_svg_image(svg_path: str, fallback_icon: str = "🏥"):
    """Load and return SVG content with advanced error handling."""

    try:
        if os.path.exists(svg_path):
            with open(svg_path, "r", encoding="utf-8") as f:
                svg_content = f.read()
            # Validate SVG content
            if svg_content.strip().startswith("<svg") or svg_content.strip().startswith("<?xml"):
                return svg_content
            st.warning(f"Invalid SVG format in {svg_path}")
            return None
        st.warning(f"SVG file not found: {svg_path}")
        return None
    except Exception as e:  # pragma: no cover - defensive
        st.error(f"Error loading SVG {svg_path}: {e}")
        return None


# Advanced SVG loading with correct filenames (from app/static)
heart_svg = load_svg_image("app/static/heart_hero.svg", "❤️")
lung_svg = load_svg_image("app/static/lung_hero.svg", "🫁")
kidney_svg = load_svg_image("app/static/kidney_hero.svg", "🫘")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

# Main title
st.title("🏥 Disease Risk Prediction and Recommendation System")
st.markdown("**AI-Powered Medical Risk Assessment**")


# ---------------------------------------------------------------------------
# Sidebar – disease selection
# ---------------------------------------------------------------------------

st.sidebar.markdown("## 🎯 Select Disease Type")
st.sidebar.markdown("---")

# Disease selection with visual indicators
disease_options = [
    {"name": "Heart Disease", "icon": "❤️", "color": "#e53935"},
    {"name": "Lung Cancer", "icon": "🫁", "color": "#1e88e5"},
    {"name": "Kidney Disease", "icon": "🫘", "color": "#43a047"},
]

selected_disease = st.sidebar.selectbox(
    "Choose Disease to Predict:",
    [d["name"] for d in disease_options],
    format_func=lambda x: next(d["icon"] + " " + d["name"] for d in disease_options if d["name"] == x),
)

selected_info = next(d for d in disease_options if d["name"] == selected_disease)

st.sidebar.markdown(
    f"""
<div style='text-align: center; padding: 1rem; background: {selected_info["color"]}20; border-radius: 10px; border: 2px solid {selected_info["color"]};'>
    <h3 style='color: {selected_info["color"]}; margin: 0;'>{selected_info["icon"]} {selected_disease}</h3>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Main layout: left = input + results, right = about panel
# ---------------------------------------------------------------------------

col1, col2 = st.columns([2, 1])

with col1:
    # Disease card with SVG icon
    card_class = selected_disease.lower().replace(" ", "_").replace("cancer", "")

    # Get the appropriate SVG for the selected disease
    if selected_disease == "Heart Disease":
        central_svg = heart_svg
    elif selected_disease == "Lung Cancer":
        central_svg = lung_svg
    else:  # Kidney Disease
        central_svg = kidney_svg

    # Dynamic CSS for disease-specific icon sizes
    if selected_disease == "Heart Disease":
        icon_size = "250px"
    elif selected_disease == "Lung Cancer":
        icon_size = "300px"  # Biggest as requested
    else:  # Kidney Disease
        icon_size = "250px"

    st.markdown(
        f"""
    <style>
    .disease-card.{card_class} .medical-icon {{
        width: {icon_size} !important;
        height: {icon_size} !important;
    }}
    </style>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
    <div class="disease-card {card_class}">
        <div class="medical-icon">{central_svg}</div>
        <h2 style='text-align: center; color: {selected_info["color"]}; margin-bottom: 1rem;'>{selected_disease} Prediction</h2>
        <p style='text-align: center; color: #666; margin-bottom: 0;'>Advanced AI-powered risk assessment</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # HEART DISEASE FORM (uses heart.csv feature schema)
    # ------------------------------------------------------------------
    if selected_disease == "Heart Disease":
        with st.form("heart_form"):
            st.write("### ❤️ Patient Information")

            col_a, col_b = st.columns(2)
            with col_a:
                age = st.slider("📅 Age", 1, 100, 50)
                sex = st.selectbox("👤 Sex", ["Male", "Female"])
                cp = st.selectbox("💔 Chest Pain Type", [0, 1, 2, 3])
                trestbps = st.slider("💉 Resting BP (mmHg)", 80, 200, 120)

            with col_b:
                chol = st.slider("🧪 Cholesterol (mg/dl)", 100, 400, 200)
                fbs = st.selectbox("🩸 Fasting Blood Sugar > 120", [0, 1])
                restecg = st.selectbox("📈 Resting ECG", [0, 1, 2])
                thalach = st.slider("❤️ Max Heart Rate", 60, 220, 150)

            col_c, col_d = st.columns(2)
            with col_c:
                exang = st.selectbox("🏃 Exercise Angina", [0, 1])
                oldpeak = st.slider("📉 ST Depression", 0.0, 6.0, 1.0)

            with col_d:
                slope = st.selectbox("📊 ST Slope", [0, 1, 2])
                ca = st.selectbox("🩺 Major Vessels", [0, 1, 2, 3, 4])
                thal = st.selectbox("🧬 Thalassemia", [0, 1, 2, 3])

            submitted = st.form_submit_button("🔍 Predict Heart Disease")

            if submitted:
                sex_val = 1 if sex == "Male" else 0

                heart_row = {
                    "age": age,
                    "sex": sex_val,
                    "cp": cp,
                    "trestbps": trestbps,
                    "chol": chol,
                    "fbs": fbs,
                    "restecg": restecg,
                    "thalach": thalach,
                    "exang": exang,
                    "oldpeak": float(oldpeak),
                    "slope": slope,
                    "ca": ca,
                    "thal": thal,
                }

                df_input = pd.DataFrame([heart_row])

                art = ARTIFACTS.get("heart")
                if not art:
                    st.error(
                        "Heart disease model artifacts not found. "
                        "Please run `python -m src.data.build_processed` and "
                        "`python -m src.models.build_models` first."
                    )
                else:
                    preprocessor = art["preprocessor"]
                    model = art["model"]

                    try:
                        X_input = preprocessor.transform(df_input)
                        proba = model.predict_proba(X_input)[0, 1]
                        y_pred = int(model.predict(X_input)[0])
                    except Exception as e:  # pragma: no cover - defensive
                        st.error(f"Error during model prediction: {e}")
                    else:
                        probability = int(round(proba * 100))

                        if proba >= 0.7:
                            prediction = "High Risk" if y_pred == 1 else "High Probability (model output 0)"
                            color = "🔴"
                            risk_class = "high-risk"
                        elif proba >= 0.4:
                            prediction = "Moderate Risk"
                            color = "🟡"
                            risk_class = "moderate-risk"
                        else:
                            prediction = "Low Risk"
                            color = "🟢"
                            risk_class = "low-risk"

                        st.markdown(
                            f"""
                        <div class="result-card {risk_class}">
                            <h3>{color} Heart Disease – Model Risk Classification: {prediction}</h3>
                            <p><strong>Estimated probability of heart disease (model positive class):</strong> {probability}%</p>
                            <p><strong>Model:</strong> RandomForestClassifier trained on processed heart disease data.</p>
                        </div>
                        """,
                            unsafe_allow_html=True,
                        )

                        st.metric("Estimated probability of heart disease", f"{probability}%")

                        render_risk_interpretation("Heart disease", probability, prediction)

                        st.subheader("📋 Summary of inputs used for this prediction")
                        st.write(df_input.T.rename(columns={0: "Value"}))

                        bundle = get_recommendations(
                            "heart",
                            probability,
                            prediction,
                            df_input.iloc[0].to_dict(),
                        )
                        st.markdown(bundle_to_html(bundle), unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # LUNG CANCER FORM
    # ------------------------------------------------------------------
    elif selected_disease == "Lung Cancer":
        with st.form("lung_form"):
            st.write("### 🫁 Patient Information")

            col_a, col_b = st.columns(2)
            with col_a:
                age = st.slider("📅 Age (years)", 18, 100, 60)
                gender = st.selectbox("👤 Gender", ["Male", "Female"])
                smoking = st.selectbox("🚬 Smoking Status", ["Never", "Former", "Current"])
                finger_discoloration = st.selectbox("🟡 Finger Discoloration", ["No", "Yes"])
                mental_stress = st.selectbox("😰 Mental Stress", ["No", "Yes"])
                exposure_to_pollution = st.selectbox("🏭 Exposure to Pollution", ["No", "Yes"])
                long_term_illness = st.selectbox("🏥 Long-term Illness", ["No", "Yes"])

            with col_b:
                energy_level = st.slider("⚡ Energy Level", 0.0, 100.0, 60.0)
                immune_weakness = st.selectbox("🛡️ Immune Weakness", ["No", "Yes"])
                breathing_issue = st.selectbox("🌬️ Breathing Issue", ["No", "Yes"])
                alcohol_consumption = st.selectbox("🍺 Alcohol Consumption", ["No", "Yes"])
                throat_discomfort = st.selectbox("😷 Throat Discomfort", ["No", "Yes"])
                oxygen_saturation = st.slider("🩸 Oxygen Saturation (%)", 80.0, 100.0, 96.0)
                chest_tightness = st.selectbox("💔 Chest Tightness", ["No", "Yes"])

            col_c, col_d = st.columns(2)
            with col_c:
                family_history = st.selectbox("👨‍👩‍👧 Family History", ["No", "Yes"])
                smoking_family_history = st.selectbox("🚬 Smoking Family History", ["No", "Yes"])

            with col_d:
                stress_immune = st.selectbox("🧠 Stress-Immune Interaction", ["No", "Yes"])

            submitted = st.form_submit_button("🔍 Predict Lung Cancer")

            if submitted:
                gender_val = 1 if gender == "Male" else 0
                smoking_val = 0 if smoking == "Never" else 1

                lung_row = {
                    "AGE": age,
                    "GENDER": gender_val,
                    "SMOKING": smoking_val,
                    "FINGER_DISCOLORATION": 1 if finger_discoloration == "Yes" else 0,
                    "MENTAL_STRESS": 1 if mental_stress == "Yes" else 0,
                    "EXPOSURE_TO_POLLUTION": 1 if exposure_to_pollution == "Yes" else 0,
                    "LONG_TERM_ILLNESS": 1 if long_term_illness == "Yes" else 0,
                    "ENERGY_LEVEL": float(energy_level),
                    "IMMUNE_WEAKNESS": 1 if immune_weakness == "Yes" else 0,
                    "BREATHING_ISSUE": 1 if breathing_issue == "Yes" else 0,
                    "ALCOHOL_CONSUMPTION": 1 if alcohol_consumption == "Yes" else 0,
                    "THROAT_DISCOMFORT": 1 if throat_discomfort == "Yes" else 0,
                    "OXYGEN_SATURATION": float(oxygen_saturation),
                    "CHEST_TIGHTNESS": 1 if chest_tightness == "Yes" else 0,
                    "FAMILY_HISTORY": 1 if family_history == "Yes" else 0,
                    "SMOKING_FAMILY_HISTORY": 1 if smoking_family_history == "Yes" else 0,
                    "STRESS_IMMUNE": 1 if stress_immune == "Yes" else 0,
                }

                df_input = pd.DataFrame([lung_row])

                art = ARTIFACTS.get("lung")
                if not art:
                    st.error(
                        "Lung cancer model artifacts not found. "
                        "Please run `python -m src.data.build_processed` and "
                        "`python -m src.models.build_models` first."
                    )
                else:
                    preprocessor = art["preprocessor"]
                    model = art["model"]

                    try:
                        X_input = preprocessor.transform(df_input)
                        proba = model.predict_proba(X_input)[0, 1]
                        y_pred = int(model.predict(X_input)[0])
                    except Exception as e:  # pragma: no cover - defensive
                        st.error(f"Error during model prediction: {e}")
                    else:
                        probability = int(round(proba * 100))

                        if proba >= 0.7:
                            prediction = "High Risk" if y_pred == 1 else "High Probability (model output 0)"
                            color = "🔴"
                            risk_class = "high-risk"
                        elif proba >= 0.4:
                            prediction = "Moderate Risk"
                            color = "🟡"
                            risk_class = "moderate-risk"
                        else:
                            prediction = "Low Risk"
                            color = "🟢"
                            risk_class = "low-risk"

                        st.markdown(
                            f"""
                        <div class="result-card {risk_class}">
                            <h3>{color} Lung Cancer – Model Risk Classification: {prediction}</h3>
                            <p><strong>Estimated probability of lung cancer (model positive class):</strong> {probability}%</p>
                            <p><strong>Model:</strong> RandomForestClassifier trained on processed lung cancer data.</p>
                        </div>
                        """,
                            unsafe_allow_html=True,
                        )

                        st.metric("Estimated probability of lung cancer", f"{probability}%")

                        render_risk_interpretation("Lung cancer", probability, prediction)

                        st.subheader("📋 Summary of inputs used for this prediction")
                        st.write(df_input.T.rename(columns={0: "Value"}))

                        bundle = get_recommendations(
                            "lung",
                            probability,
                            prediction,
                            df_input.iloc[0].to_dict(),
                        )
                        st.markdown(bundle_to_html(bundle), unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # KIDNEY DISEASE FORM
    # ------------------------------------------------------------------
    else:  # Kidney Disease
        with st.form("kidney_form"):
            st.write("### 🫘 Patient Information")

            col_a, col_b = st.columns(2)
            with col_a:
                age = st.slider("📅 Age", 1, 100, 55)
                bp = st.slider("💉 Blood Pressure", 60, 180, 120)
                sg = st.selectbox("🧪 Specific Gravity", [1.005, 1.010, 1.015, 1.020, 1.025])
                al = st.selectbox("🧫 Albumin", [0, 1, 2, 3, 4, 5])
                su = st.selectbox("🍬 Sugar", [0, 1, 2, 3, 4, 5])

            with col_b:
                rbc = st.selectbox("🔴 Red Blood Cells", ["Normal", "Abnormal"])
                pc = st.selectbox("🧫 Pus Cell", ["Normal", "Abnormal"])
                pcc = st.selectbox("🦠 Pus Cell Clumps", ["Not Present", "Present"])
                ba = st.selectbox("🍺 Bacteria", ["Not Present", "Present"])
                bgr = st.slider("🩸 Blood Glucose Random", 50, 200, 120)

            col_c, col_d = st.columns(2)
            with col_c:
                bu = st.slider("💊 Blood Urea", 10, 100, 40)
                sc = st.slider("🧪 Serum Creatinine", 0.5, 10.0, 1.5)

            with col_d:
                sod = st.slider("🧂 Sodium", 100, 150, 135)
                pot = st.slider("🥔 Potassium", 2.5, 8.0, 4.5)
                hemo = st.slider("🩸 Hemoglobin", 3.0, 17.0, 12.0)

            submitted = st.form_submit_button("🔍 Predict Kidney Disease")

            if submitted:
                rbc_val = "abnormal" if rbc == "Abnormal" else "normal"
                pc_val = "abnormal" if pc == "Abnormal" else "normal"
                pcc_val = "present" if pcc == "Present" else "not present"
                ba_val = "present" if ba == "Present" else "not present"

                htn_val = "yes" if bp > 140 else "no"
                dm_val = "yes" if bgr > 126 else "no"
                anemia_val = "yes" if hemo < 10 else "no"

                kidney_row = {
                    "Age of the patient": age,
                    "Blood pressure (mm/Hg)": bp,
                    "Specific gravity of urine": float(sg),
                    "Albumin in urine": int(al),
                    "Sugar in urine": int(su),
                    "Red blood cells in urine": rbc_val,
                    "Pus cells in urine": pc_val,
                    "Pus cell clumps in urine": pcc_val,
                    "Bacteria in urine": ba_val,
                    "Random blood glucose level (mg/dl)": bgr,
                    "Blood urea (mg/dl)": bu,
                    "Serum creatinine (mg/dl)": float(sc),
                    "Sodium level (mEq/L)": sod,
                    "Potassium level (mEq/L)": float(pot),
                    "Hemoglobin level (gms)": float(hemo),
                    "Packed cell volume (%)": 40,
                    "White blood cell count (cells/cumm)": 8000,
                    "Red blood cell count (millions/cumm)": 4.5,
                    "Hypertension (yes/no)": htn_val,
                    "Diabetes mellitus (yes/no)": dm_val,
                    "Coronary artery disease (yes/no)": "no",
                    "Appetite (good/poor)": "good",
                    "Pedal edema (yes/no)": "no",
                    "Anemia (yes/no)": anemia_val,
                    "Estimated Glomerular Filtration Rate (eGFR)": 90.0,
                    "Urine protein-to-creatinine ratio": 0.2,
                    "Urine output (ml/day)": 1500,
                    "Serum albumin level": 4.0,
                    "Cholesterol level": 180,
                    "Parathyroid hormone (PTH) level": 40.0,
                    "Serum calcium level": 9.5,
                    "Serum phosphate level": 4.0,
                    "Family history of chronic kidney disease": "no",
                    "Smoking status": "no",
                    "Body Mass Index (BMI)": 25.0,
                    "Physical activity level": "moderate",
                    "Duration of diabetes mellitus (years)": 0,
                    "Duration of hypertension (years)": 0,
                    "Cystatin C level": 1.0,
                    "Urinary sediment microscopy results": "normal",
                    "C-reactive protein (CRP) level": 1.0,
                    "Interleukin-6 (IL-6) level": 1.0,
                }

                df_input = pd.DataFrame([kidney_row])

                art = ARTIFACTS.get("kidney")
                if not art:
                    st.error(
                        "Kidney disease model artifacts not found. "
                        "Please run `python -m src.data.build_processed` and "
                        "`python -m src.models.build_models` first."
                    )
                else:
                    preprocessor = art["preprocessor"]
                    model = art["model"]

                    try:
                        X_input = preprocessor.transform(df_input)
                        proba = model.predict_proba(X_input)[0, 1]
                        y_pred = int(model.predict(X_input)[0])
                    except Exception as e:  # pragma: no cover - defensive
                        st.error(f"Error during model prediction: {e}")
                    else:
                        probability = int(round(proba * 100))

                        if proba >= 0.7:
                            prediction = "High Risk" if y_pred == 1 else "High Probability (model output 0)"
                            color = "🔴"
                            risk_class = "high-risk"
                        elif proba >= 0.4:
                            prediction = "Moderate Risk"
                            color = "🟡"
                            risk_class = "moderate-risk"
                        else:
                            prediction = "Low Risk"
                            color = "🟢"
                            risk_class = "low-risk"

                        st.markdown(
                            f"""
                        <div class="result-card {risk_class}">
                            <h3>{color} Kidney Disease – Model Risk Classification: {prediction}</h3>
                            <p><strong>Estimated probability of kidney disease (model positive class):</strong> {probability}%</p>
                            <p><strong>Model:</strong> RandomForestClassifier trained on processed kidney disease data.</p>
                        </div>
                        """,
                            unsafe_allow_html=True,
                        )

                        st.metric("Estimated probability of kidney disease", f"{probability}%")

                        render_risk_interpretation("Kidney disease", probability, prediction)

                        st.subheader("📋 Summary of inputs used for this prediction")
                        st.write(df_input.T.rename(columns={0: "Value"}))

                        bundle = get_recommendations(
                            "kidney",
                            probability,
                            prediction,
                            df_input.iloc[0].to_dict(),
                        )
                        st.markdown(bundle_to_html(bundle), unsafe_allow_html=True)


with col2:
    st.markdown('<div class="result-card low-risk">', unsafe_allow_html=True)
    st.write("### ℹ️ About this tool")
    st.markdown(
        """
        - This dashboard provides **educational, model-based risk estimates** for three diseases.
        - Inputs correspond to typical clinical features used in machine learning models.
        - The values shown on the left (probability and risk label) are **not** a disease risk prediction.
        - Use them as a starting point for informed discussions with licensed healthcare professionals.
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown(
    """
<div style='text-align: center; color: #666; padding: 2rem; background: linear-gradient(135deg, #f3e5f5 0%, #e1bee7 100%); border-radius: 20px; margin-top: 2rem;'>
    <h3>🏥 Disease Risk Prediction and Recommendation System</h3>
    <p><strong>Medical SVG Icons • Professional UI • Multi-disease Risk Stratification</strong></p>
    <p>✨ Features: Visual Disease Icons • Structured Clinical Input • Interactive Risk Assessment</p>
    <p><em>This system is for educational purposes only. Always consult healthcare professionals for medical advice.</em></p>
</div>
""",
    unsafe_allow_html=True,
)
