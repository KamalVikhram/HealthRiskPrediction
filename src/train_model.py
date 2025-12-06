import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, accuracy_score

DATA_PATH = "data/heart.csv"          # adjust if you move the file
MODEL_PATH = "models/health_risk_model.pkl"


def load_heart_data():
    df = pd.read_csv(DATA_PATH)

    # Drop rows with missing data in any relevant column
    df = df.dropna()

    # Binary encode categoricals
    df["male"] = (df["gender"] == "Male").astype(int)
    df["currentSmokerFlag"] = (df["currentSmoker"] == "Yes").astype(int)
    df["BPMedsFlag"] = (df["BPMeds"] == "Yes").astype(int)
    df["prevalentStrokeFlag"] = (df["prevalentStroke"] == "Yes").astype(int)
    df["prevalentHypFlag"] = (df["prevalentHyp"] == "Yes").astype(int)
    df["diabetesFlag"] = (df["diabetes"] == "Yes").astype(int)

    target_col = "TenYearCHD"

    feature_cols = [
        "male",
        "age",
        "education",
        "currentSmokerFlag",
        "cigsPerDay",
        "BPMedsFlag",
        "prevalentStrokeFlag",
        "prevalentHypFlag",
        "diabetesFlag",
        "totChol",
        "sysBP",
        "diaBP",
        "BMI",
        "heartRate",
        "glucose",
    ]

    df = df[feature_cols + [target_col]].dropna()

    X = df[feature_cols]
    y = df[target_col].astype(int)

    return X, y, feature_cols


def train_model():
    if not os.path.exists("models"):
        os.makedirs("models", exist_ok=True)

    X, y, feature_names = load_heart_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    acc = accuracy_score(y_test, y_pred)

    print("=======================================")
    print("  Heart Risk Model Trained (heart.csv) ")
    print("=======================================")
    print(f"ROC-AUC:  {auc:.3f}")
    print(f"Accuracy: {acc:.3f}")
    print("Saving model to:", MODEL_PATH)

    joblib.dump({"pipeline": pipeline, "features": feature_names}, MODEL_PATH)
    print("Done.")


if __name__ == "__main__":
    train_model()