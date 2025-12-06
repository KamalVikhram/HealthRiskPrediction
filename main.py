from flask import Flask, render_template, request, jsonify
import os
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

MODEL_PATH = "models/health_risk_model.pkl"

model_bundle = None  # {"pipeline": ..., "features": [...]}


def load_model():
    global model_bundle
    if os.path.exists(MODEL_PATH):
        model_bundle = joblib.load(MODEL_PATH)
        print("[INFO] Loaded health risk model from:", MODEL_PATH)
    else:
        model_bundle = None
        print("[WARN] No ML model found. Rule-based fallback will be used.")


def build_feature_row(payload: dict) -> pd.DataFrame:
    """
    Build a single-row DataFrame with the numeric features used in training.
    """
    gender = payload.get("gender", "Male")
    male = 1 if gender == "Male" else 0

    age = float(payload.get("age", 45))

    # education code 1..4, default 2 if not provided
    education = float(payload.get("education", 2))

    smoker = payload.get("smoker", "No")
    currentSmokerFlag = 1 if smoker == "Yes" else 0

    cigs_per_day = float(payload.get("cigs_per_day", 0) or 0)

    bpm_meds = payload.get("bp_meds", "No")
    BPMedsFlag = 1 if bpm_meds == "Yes" else 0

    prev_stroke = payload.get("prev_stroke", "No")
    prevalentStrokeFlag = 1 if prev_stroke == "Yes" else 0

    prev_hyp = payload.get("prev_hyp", None)
    sysBP = float(payload.get("sys_bp", 130))
    diaBP = float(payload.get("dia_bp", 80))

    if prev_hyp is not None:
        prevalentHypFlag = 1 if prev_hyp == "Yes" else 0
    else:
        prevalentHypFlag = 1 if (sysBP >= 140 or diaBP >= 90) else 0

    diabetes = payload.get("diabetes", "No")
    diabetesFlag = 1 if diabetes == "Yes" else 0

    totChol = float(payload.get("chol", 200))
    BMI = float(payload.get("bmi", 25.0))
    heartRate = float(payload.get("heart_rate", 72))
    glucose = float(payload.get("glucose", 95))

    row = pd.DataFrame(
        [
            {
                "male": male,
                "age": age,
                "education": education,
                "currentSmokerFlag": currentSmokerFlag,
                "cigsPerDay": cigs_per_day,
                "BPMedsFlag": BPMedsFlag,
                "prevalentStrokeFlag": prevalentStrokeFlag,
                "prevalentHypFlag": prevalentHypFlag,
                "diabetesFlag": diabetesFlag,
                "totChol": totChol,
                "sysBP": sysBP,
                "diaBP": diaBP,
                "BMI": BMI,
                "heartRate": heartRate,
                "glucose": glucose,
            }
        ]
    )
    return row


def rule_based_fallback(payload: dict):
    """
    Simple fallback if ML model is missing.
    Returns (prob, category).
    """
    age = float(payload.get("age", 45))
    bmi = float(payload.get("bmi", 25))
    sys_bp = float(payload.get("sys_bp", 130))
    chol = float(payload.get("chol", 200))
    smoker = payload.get("smoker", "No")
    diabetes = payload.get("diabetes", "No")

    score = 0

    if age >= 60:
        score += 3
    elif age >= 50:
        score += 2
    elif age >= 40:
        score += 1

    if bmi >= 30:
        score += 2
    elif bmi >= 25:
        score += 1

    if sys_bp >= 160:
        score += 3
    elif sys_bp >= 140:
        score += 2
    elif sys_bp >= 130:
        score += 1

    if chol >= 260:
        score += 3
    elif chol >= 240:
        score += 2
    elif chol >= 200:
        score += 1

    if smoker == "Yes":
        score += 3

    if diabetes == "Yes":
        score += 3

    if score <= 3:
        prob = 0.05
    elif score <= 7:
        prob = 0.15
    elif score <= 10:
        prob = 0.30
    else:
        prob = 0.45

    if prob < 0.15:
        category = "Low"
    elif prob < 0.30:
        category = "Moderate"
    else:
        category = "High"

    return prob, category


def build_lifestyle_insights(payload: dict, risk_prob: float, risk_category: str):
    """
    Personalized lifestyle & profession-based feedback.
    """
    age = float(payload.get("age", 45))
    bmi = float(payload.get("bmi", 25))
    height_cm = float(payload.get("height_cm", 170) or 170)
    weight_kg = float(payload.get("weight_kg", 70) or 70)
    sys_bp = float(payload.get("sys_bp", 130))
    dia_bp = float(payload.get("dia_bp", 80))
    chol = float(payload.get("chol", 200))
    glucose = float(payload.get("glucose", 95))
    smoker = payload.get("smoker", "No")
    cigs_per_day = float(payload.get("cigs_per_day", 0) or 0)
    diabetes = payload.get("diabetes", "No")
    activity = payload.get("activity", "Moderate")
    steps = float(payload.get("steps_per_day", 6000) or 6000)
    profession = payload.get("profession", "Software Engineer")
    work_hours = float(payload.get("work_hours", 8) or 8)
    family_history = payload.get("family_history", "No")

    factors_up = []
    factors_down = []
    suggestions = []

    # BMI
    if bmi >= 30:
        factors_up.append(f"Obesity-range BMI ({bmi:.1f}).")
        suggestions.append("Work towards gradual, sustainable weight loss (5–10% of body weight over 6–12 months).")
    elif bmi >= 25:
        factors_up.append(f"Overweight BMI ({bmi:.1f}).")
        suggestions.append("Increasing daily movement and moderating calorie intake can help bring BMI below 25.")
    elif 18.5 <= bmi < 25:
        factors_down.append(f"Healthy BMI ({bmi:.1f}).")
    else:
        factors_down.append(f"Underweight BMI ({bmi:.1f}); cardio-metabolic load is low, but discuss weight if unintentional.")

    # Blood pressure
    if sys_bp >= 160 or dia_bp >= 100:
        factors_up.append(f"Severely elevated blood pressure ({sys_bp:.0f}/{dia_bp:.0f} mmHg).")
        suggestions.append("Blood pressure is a major driver of risk. Seek medical follow-up for optimisation and monitoring.")
    elif sys_bp >= 140 or dia_bp >= 90:
        factors_up.append(f"Hypertension-range blood pressure ({sys_bp:.0f}/{dia_bp:.0f} mmHg).")
        suggestions.append("Reduce salt intake, manage stress, and monitor blood pressure regularly.")
    elif sys_bp < 130 and dia_bp < 85:
        factors_down.append(f"Blood pressure is in the normal range ({sys_bp:.0f}/{dia_bp:.0f} mmHg).")

    # Cholesterol
    if chol >= 260:
        factors_up.append(f"Very high total cholesterol ({chol:.0f} mg/dL).")
        suggestions.append("Improve lipid profile via diet (less fried/processed food, more fibre) and discuss treatment if needed.")
    elif chol >= 200:
        factors_up.append(f"Borderline/high cholesterol ({chol:.0f} mg/dL).")
        suggestions.append("Focus on fat quality (more unsaturated fats) and fibre; recheck lipids periodically.")
    else:
        factors_down.append(f"Desirable cholesterol range ({chol:.0f} mg/dL).")

    # Glucose / diabetes
    if glucose >= 126 or diabetes == "Yes":
        factors_up.append("Diabetes or high fasting glucose.")
        suggestions.append("Tight glucose control (diet, activity, and medication if prescribed) reduces vascular risk.")
    elif glucose < 100:
        factors_down.append(f"Fasting glucose in normal range ({glucose:.0f} mg/dL).")

    # Smoking
    if smoker == "Yes":
        factors_up.append(f"Current smoker (~{cigs_per_day:.0f} cigarettes/day).")
        suggestions.append("Complete tobacco cessation has a large impact on reducing risk within a few years.")
    else:
        factors_down.append("Non-smoker, which significantly lowers heart disease risk.")

    # Family history
    if family_history == "Yes":
        factors_up.append("Family history of heart disease.")
        suggestions.append("Family history can't be changed; it increases the importance of optimising modifiable factors.")

    # Steps/activity
    if steps < 3000:
        factors_up.append(f"Very low step count (~{steps:.0f} steps/day).")
        suggestions.append("Push towards at least 5–6k steps/day initially, then 7–8k as a steady baseline.")
    elif steps < 6000:
        suggestions.append(f"Step count (~{steps:.0f}/day) is modest; nudging this toward 7–8k daily will help.")
    elif steps >= 8000:
        factors_down.append(f"Good daily movement (~{steps:.0f} steps/day).")

    if activity == "Active":
        factors_down.append("Active lifestyle – strong protective factor.")
    elif activity == "Sedentary":
        factors_up.append("Sedentary self-reported activity level.")
        suggestions.append("Introduce short walking or stretching breaks every 45–60 minutes of sitting.")

    # Profession + work hours
    profession_suggestions = []

    if profession in ["Software Engineer", "Data Analyst", "Student", "Freelancer"]:
        if work_hours >= 8:
            profession_suggestions.append(
                "Long seated hours – schedule short walking breaks between tasks and consider a sit-stand setup."
            )
        profession_suggestions.append(
            "Use focus blocks (Pomodoro-style) with 3–5 minutes of movement between sessions."
        )
    elif profession == "Driver":
        profession_suggestions.append(
            "Prolonged sitting and irregular meals – plan simple healthy snacks and short walk/stretch breaks at stops."
        )
    elif profession in ["Medical Worker", "Nurse"]:
        profession_suggestions.append(
            "Demanding shifts – prioritise sleep, hydration, and regular blood pressure checks."
        )
    elif profession == "Fitness Coach":
        factors_down.append("Physically active profession – generally supportive of lower risk.")
        profession_suggestions.append(
            "Maintain balanced training with recovery and periodic screening for blood pressure and lipids."
        )
    elif profession == "Homemaker":
        profession_suggestions.append(
            "Household work can be active; complement it with intentional brisk walks on most days."
        )
    elif profession == "Construction Worker":
        profession_suggestions.append(
            "Physically demanding work – ensure adequate hydration, nutrition, and joint-friendly exercise routines."
        )

    if not factors_down:
        factors_down.append("Some protective factors may not be captured here (e.g., diet quality, sleep, stress).")

    if not suggestions:
        suggestions.append("Maintain regular checkups, balanced diet, consistent movement, and good sleep hygiene.")

    return factors_up, factors_down, suggestions, profession_suggestions


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.json or {}

    # ML prediction
    if model_bundle is not None:
        df_row = build_feature_row(payload)
        pipeline = model_bundle["pipeline"]
        proba = float(pipeline.predict_proba(df_row)[0, 1])  # probability of event
    else:
        proba, _ = rule_based_fallback(payload)

    # Map probability -> category
    if proba < 0.15:
        category = "Low"
    elif proba < 0.30:
        category = "Moderate"
    else:
        category = "High"

    factors_up, factors_down, suggestions, profession_suggestions = build_lifestyle_insights(
        payload, proba, category
    )

    return jsonify(
        {
            "risk_category": category,
            "risk_probability": round(proba, 3),  # 0–1
            "factors_up": factors_up,
            "factors_down": factors_down,
            "suggestions": suggestions,
            "profession_suggestions": profession_suggestions,
        }
    )


if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=8000, debug=True)