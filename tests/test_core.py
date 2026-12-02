import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.config import DISEASES, MODEL_NAMES
from src.data import clean_input, load_dataset
from src.predict import predict, risk_level, to_frame

client = TestClient(app)


def defaults(disease):
    return {f["name"]: f["default"] for f in DISEASES[disease]["features"]}


def test_risk_level_bands():
    assert risk_level(0.1) == "Low" and risk_level(0.5) == "Medium" and risk_level(0.9) == "High"


@pytest.mark.parametrize("disease", list(DISEASES))
def test_dataset_loads(disease):
    X, y = load_dataset(disease)
    assert len(X) == len(y) > 250 and set(y.unique()) == {0, 1}


def test_zero_is_treated_as_missing():
    f = defaults("diabetes"); f["Glucose"] = 0
    assert to_frame("diabetes", f)["Glucose"].isna().all()


def test_missing_feature_raises():
    with pytest.raises(ValueError):
        to_frame("heart", {"age": 50})


@pytest.mark.parametrize("disease", list(DISEASES))
@pytest.mark.parametrize("model", MODEL_NAMES)
def test_predict_all_models(disease, model):
    r = predict(disease, defaults(disease), model)
    assert 0 <= r["probability"] <= 1 and r["risk"] in {"Low", "Medium", "High"}


def test_shap_factors_returned_for_xgboost():
    r = predict("heart", defaults("heart"))
    assert len(r["top_factors"]) == 5 and "shap" in r["top_factors"][0]


def test_high_risk_patient_scores_higher_than_healthy():
    sick = dict(Pregnancies=8, Glucose=190, BloodPressure=85, SkinThickness=35, Insulin=250,
                BMI=38, DiabetesPedigreeFunction=1.2, Age=55)
    healthy = dict(Pregnancies=1, Glucose=90, BloodPressure=70, SkinThickness=20, Insulin=80,
                   BMI=22, DiabetesPedigreeFunction=0.2, Age=25)
    assert predict("diabetes", sick)["probability"] > predict("diabetes", healthy)["probability"]


def test_api_health_and_diseases():
    assert client.get("/health").json() == {"status": "ok"}
    assert set(client.get("/diseases").json()) == set(DISEASES)


@pytest.mark.parametrize("disease", list(DISEASES))
def test_api_predict(disease):
    r = client.post(f"/predict/{disease}", json={"features": defaults(disease)})
    assert r.status_code == 200 and r.json()["risk"] in {"Low", "Medium", "High"}


def test_api_validation_errors():
    assert client.post("/predict/cancer", json={"features": {}}).status_code == 404
    bad = defaults("diabetes"); bad["Age"] = 500
    assert client.post("/predict/diabetes", json={"features": bad}).status_code == 422
    assert client.post("/predict/diabetes", json={"features": {"Age": 40}}).status_code == 422
    assert client.post("/predict/diabetes", json={"features": defaults("diabetes"),
                                                   "model": "svm"}).status_code == 422
