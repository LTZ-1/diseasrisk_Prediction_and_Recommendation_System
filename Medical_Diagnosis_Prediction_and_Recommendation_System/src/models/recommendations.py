"""Educational recommendation engine for disease risk predictions.

This module provides **non-clinical**, educational-style recommendations
based on:
- disease type (heart, lung, kidney)
- model-estimated probability (0–100)
- textual risk label ("Low Risk", "Moderate Risk", "High Risk")

The intent is to suggest **questions and next steps to discuss with a
qualified healthcare professional**, *not* to provide disease risk prediction or
medical treatment advice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class RecommendationBundle:
    """Container for textual recommendations for a single prediction."""

    disease: str
    risk_label: str
    probability: int
    summary: str
    next_steps: List[str]
    monitoring: List[str]
    lifestyle: List[str]
    disclaimer: str


def _base_disclaimer() -> str:
    return (
        "These points are for **educational purposes only** and do not "
        "constitute medical advice or a disease risk prediction. Always discuss results "
        "and concerns with a licensed healthcare professional."
    )


def get_recommendations(
    disease: str,
    probability: int,
    risk_label: str,
    features: Dict[str, object] | None = None,
) -> RecommendationBundle:
    """Return an educational recommendation bundle.

    Parameters
    ----------
    disease : {"heart", "lung", "kidney"}
    probability : int
        Model-estimated probability (0–100) for the positive class.
    risk_label : str
        One of e.g. "Low Risk", "Moderate Risk", "High Risk" (UI label).
    features : dict, optional
        Optional mapping of feature name -> value for this prediction. Used
        to tailor some recommendations to the specific input pattern.
    """

    d = disease.lower()
    p = probability
    rl = risk_label
    feats = features or {}

    # Default, overridden per disease
    summary = f"Model indicates {rl.lower()} based on an estimated probability of {p}%."
    next_steps: List[str] = []
    monitoring: List[str] = []
    lifestyle: List[str] = []

    if d == "heart":
        if "High" in rl:
            summary = (
                f"The model suggests a **high likelihood of heart disease** "
                f"(approx. {p}% probability for the positive class)."
            )
            next_steps = [
                "Arrange a prompt consultation with a cardiologist or your primary care physician.",
                "Bring recent blood pressure, cholesterol, and blood sugar results to the appointment.",
                "Discuss whether additional cardiac testing (e.g., ECG, stress testing, imaging) is appropriate.",
            ]
            monitoring = [
                "Record episodes of chest discomfort, shortness of breath, or palpitations (time and triggers).",
                "Track resting blood pressure and heart rate if you have access to a home monitor.",
            ]
        elif "Moderate" in rl:
            summary = (
                f"The model suggests a **moderate level of heart disease risk** "
                f"(approx. {p}% probability)."
            )
            next_steps = [
                "Schedule a routine visit with a healthcare professional to review cardiovascular risk factors.",
                "Prepare a list of any symptoms, medications, and family history of heart disease.",
            ]
            monitoring = [
                "Keep an eye on exertional symptoms such as unusual fatigue or chest pressure.",
                "Periodically monitor blood pressure and discuss results with your clinician.",
            ]
        else:  # Low
            summary = (
                f"The model suggests a **low likelihood of heart disease** in this pattern (approx. {p}% probability)."
            )
            next_steps = [
                "Maintain regular preventive check-ups as recommended by your clinician.",
                "Ask whether your current cardiovascular risk profile is in a healthy range for your age.",
            ]
            monitoring = [
                "Note any new or changing cardiac-type symptoms and seek evaluation if they arise.",
            ]

        # Feature-aware hints
        trestbps = float(feats.get("trestbps", 0))
        chol = float(feats.get("chol", 0))
        oldpeak = float(feats.get("oldpeak", 0))
        thalach = float(feats.get("thalach", 0))

        if trestbps >= 140:
            next_steps.append(
                "Specifically review long-term blood pressure control and any current antihypertensive plan."
            )
        if chol >= 240:
            next_steps.append(
                "Ask whether your current lipid profile suggests a need for more intensive risk factor management."
            )
        if oldpeak > 2.0 or thalach < 120:
            monitoring.append(
                "Pay attention to exertional chest discomfort or reduced exercise tolerance and document when it occurs."
            )

        lifestyle = [
            "Discuss with your clinician what a heart-healthy diet and activity plan would look like for you.",
            "Avoid tobacco exposure and limit highly processed, high-sodium foods.",
        ]

    elif d == "lung":
        if "High" in rl:
            summary = (
                f"The model suggests a **high likelihood of lung cancer risk features** "
                f"(approx. {p}% probability)."
            )
            next_steps = [
                "Seek timely evaluation from a clinician experienced in respiratory or oncology care.",
                "Bring a concise history of smoking exposure, environmental exposures, and respiratory symptoms.",
                "Ask whether imaging or further diagnostic work-up is appropriate in your situation.",
            ]
            monitoring = [
                "Pay attention to persistent cough, unexplained weight loss, or changes in breathing.",
                "Document how long symptoms have been present and what makes them better or worse.",
            ]
        elif "Moderate" in rl:
            summary = (
                f"The model suggests a **moderate level of risk related to lung cancer features** "
                f"(approx. {p}% probability)."
            )
            next_steps = [
                "Book a non-urgent appointment to review respiratory symptoms and risk factors.",
                "Discuss with your clinician whether any screening tests are indicated for you.",
            ]
            monitoring = [
                "Track frequency and severity of cough, shortness of breath, or chest discomfort.",
            ]
        else:
            summary = (
                f"The model suggests a **low likelihood of lung cancer risk features** in this pattern "
                f"(approx. {p}% probability)."
            )
            next_steps = [
                "Continue routine health visits and follow general respiratory health guidance.",
            ]
            monitoring = [
                "Seek medical attention if new or persistent respiratory symptoms develop.",
            ]

        # Feature-aware hints
        smoking = int(feats.get("SMOKING", 0))
        finger_disc = int(feats.get("FINGER_DISCOLORATION", 0))
        breathing_issue = int(feats.get("BREATHING_ISSUE", 0))
        chest_tightness = int(feats.get("CHEST_TIGHTNESS", 0))
        oxygen_sat = float(feats.get("OXYGEN_SATURATION", 96.0))

        if smoking == 1 or finger_disc == 1:
            lifestyle.append(
                "Discuss evidence-based smoking cessation and relapse-prevention options if applicable."
            )
        if breathing_issue == 1 or chest_tightness == 1 or oxygen_sat < 94.0:
            next_steps.append(
                "Emphasize any breathing difficulties or chest sensations when speaking with your clinician."
            )

        lifestyle.append(
            "Minimize exposure to indoor and outdoor air pollutants where feasible."
        )

    elif d == "kidney":
        if "High" in rl:
            summary = (
                f"The model suggests a **high likelihood of kidney-related risk** "
                f"(approx. {p}% probability for the positive class)."
            )
            next_steps = [
                "Arrange evaluation with a clinician who can review kidney function tests in detail.",
                "Bring recent laboratory reports (creatinine, eGFR, urine tests) if available.",
                "Ask whether additional kidney-focused testing or monitoring is appropriate.",
            ]
            monitoring = [
                "Keep track of swelling, changes in urination, or changes in blood pressure.",
            ]
        elif "Moderate" in rl:
            summary = (
                f"The model suggests a **moderate level of kidney disease risk features** "
                f"(approx. {p}% probability)."
            )
            next_steps = [
                "Schedule a visit to review kidney function, blood pressure, and metabolic labs.",
                "Discuss any history of diabetes, hypertension, or family kidney disease.",
            ]
            monitoring = [
                "Monitor blood pressure at home if advised, and keep a log to show your clinician.",
            ]
        else:
            summary = (
                f"The model suggests a **low likelihood of kidney disease features** in this pattern "
                f"(approx. {p}% probability)."
            )
            next_steps = [
                "Maintain routine preventive visits that include kidney function when appropriate.",
            ]
            monitoring = [
                "Report any new urinary, swelling, or blood-pressure changes promptly.",
            ]

        # Feature-aware hints
        sc = float(feats.get("Serum creatinine (mg/dl)", 0.0))
        bu = float(feats.get("Blood urea (mg/dl)", 0.0))
        hemo = float(feats.get("Hemoglobin level (gms)", 0.0))

        if sc > 2.0 or bu > 60:
            next_steps.append(
                "Highlight any documented elevations in creatinine or urea when you meet your clinician."
            )
        if hemo < 10:
            next_steps.append(
                "Ask whether anemia evaluation or management is relevant given your hemoglobin level."
            )

        lifestyle = [
            "Discuss with your clinician what a kidney-supportive eating pattern would look like for you.",
            "Aim for adequate hydration unless your clinician has given different instructions.",
        ]

    else:
        # Fallback for unknown disease types
        next_steps = [
            "Discuss the model result with a clinician and verify that this tool is appropriate for your case.",
        ]
        monitoring = []
        lifestyle = []

    return RecommendationBundle(
        disease=d,
        risk_label=rl,
        probability=p,
        summary=summary,
        next_steps=next_steps,
        monitoring=monitoring,
        lifestyle=lifestyle,
        disclaimer=_base_disclaimer(),
    )


def bundle_to_html(bundle: RecommendationBundle) -> str:
    """Render a RecommendationBundle as an HTML card for Streamlit."""

    def _list_to_ul(items: List[str]) -> str:
        if not items:
            return "<ul><li>No specific items for this category.</li></ul>"
        lis = "".join(f"<li>{line}</li>" for line in items)
        return f"<ul>{lis}</ul>"

    return f"""
    <div class="recommendation-card" style="margin-top: 1rem;">
        <h4>🧭 Educational Recommendations (based on model risk)</h4>
        <p><strong>Summary:</strong> {bundle.summary}</p>
        <p><strong>Suggested topics to discuss with a clinician:</strong></p>
        {_list_to_ul(bundle.next_steps)}
        <p><strong>What to monitor:</strong></p>
        {_list_to_ul(bundle.monitoring)}
        <p><strong>General lifestyle considerations:</strong></p>
        {_list_to_ul(bundle.lifestyle)}
        <p style="font-size: 0.85rem; color: #555;"><em>{bundle.disclaimer}</em></p>
    </div>
    """
