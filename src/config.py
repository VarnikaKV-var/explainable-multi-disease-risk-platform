"""Disease definitions: dataset files, targets, and the input spec for every clinical feature."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

LOW_THRESHOLD = 0.35
HIGH_THRESHOLD = 0.65
MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost"]
MODEL_LABELS = {"logistic_regression": "Logistic Regression",
                "random_forest": "Random Forest", "xgboost": "XGBoost"}


def F(name, label, lo, hi, default, step=1, unit="", options=None):
    return {"name": name, "label": label, "min": lo, "max": hi, "default": default,
            "step": step, "unit": unit, "options": options}


DISEASES = {
    "diabetes": {
        "label": "Diabetes", "file": "diabetes.csv", "target": "Outcome",
        "zero_missing": ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"],
        "features": [
            F("Pregnancies", "Pregnancies", 0, 17, 3),
            F("Glucose", "Glucose", 40, 250, 120, 1, "mg/dL"),
            F("BloodPressure", "Diastolic blood pressure", 30, 130, 70, 1, "mmHg"),
            F("SkinThickness", "Skin fold thickness", 5, 100, 20, 1, "mm"),
            F("Insulin", "2-hr serum insulin", 10, 900, 80, 1, "uU/mL"),
            F("BMI", "BMI", 12.0, 70.0, 28.0, 0.1, "kg/m2"),
            F("DiabetesPedigreeFunction", "Diabetes pedigree function", 0.05, 2.5, 0.5, 0.01),
            F("Age", "Age", 18, 90, 35, 1, "years"),
        ],
    },
    "heart": {
        "label": "Heart Disease", "file": "heart.csv", "target": "target", "zero_missing": [],
        "features": [
            F("age", "Age", 20, 90, 54, 1, "years"),
            F("sex", "Sex", 0, 1, 1, options={0: "Female", 1: "Male"}),
            F("cp", "Chest pain type", 0, 3, 0,
              options={0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"}),
            F("trestbps", "Resting blood pressure", 80, 220, 130, 1, "mmHg"),
            F("chol", "Serum cholesterol", 100, 600, 240, 1, "mg/dL"),
            F("fbs", "Fasting blood sugar > 120 mg/dL", 0, 1, 0, options={0: "No", 1: "Yes"}),
            F("restecg", "Resting ECG", 0, 2, 1,
              options={0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"}),
            F("thalach", "Max heart rate achieved", 60, 220, 150, 1, "bpm"),
            F("exang", "Exercise-induced angina", 0, 1, 0, options={0: "No", 1: "Yes"}),
            F("oldpeak", "ST depression (oldpeak)", 0.0, 7.0, 1.0, 0.1),
            F("slope", "Slope of peak exercise ST", 0, 2, 1,
              options={0: "Upsloping", 1: "Flat", 2: "Downsloping"}),
            F("ca", "Major vessels coloured (0-4)", 0, 4, 0),
            F("thal", "Thalassemia", 0, 3, 2,
              options={0: "Unknown", 1: "Fixed defect", 2: "Normal", 3: "Reversible defect"}),
        ],
    },
    "liver": {
        "label": "Liver Disease", "file": "liver.csv", "target": "Dataset", "zero_missing": [],
        "features": [
            F("Age", "Age", 4, 90, 45, 1, "years"),
            F("Gender", "Gender", 0, 1, 1, options={0: "Female", 1: "Male"}),
            F("Total_Bilirubin", "Total bilirubin", 0.1, 80.0, 1.0, 0.1, "mg/dL"),
            F("Direct_Bilirubin", "Direct bilirubin", 0.1, 20.0, 0.3, 0.1, "mg/dL"),
            F("Alkaline_Phosphotase", "Alkaline phosphatase", 60, 2200, 200, 1, "IU/L"),
            F("Alamine_Aminotransferase", "ALT (SGPT)", 10, 2000, 35, 1, "IU/L"),
            F("Aspartate_Aminotransferase", "AST (SGOT)", 10, 4930, 40, 1, "IU/L"),
            F("Total_Protiens", "Total proteins", 2.0, 10.0, 6.5, 0.1, "g/dL"),
            F("Albumin", "Albumin", 0.9, 5.5, 3.2, 0.1, "g/dL"),
            F("Albumin_and_Globulin_Ratio", "Albumin/Globulin ratio", 0.2, 3.0, 1.0, 0.01),
        ],
    },
}


def feature_names(disease):
    return [f["name"] for f in DISEASES[disease]["features"]]
