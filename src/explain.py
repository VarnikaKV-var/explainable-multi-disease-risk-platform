"""SHAP explainability on the deployed XGBoost model."""
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from .predict import load_model


def preprocess(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """Apply the fitted imputer + scaler of the pipeline (not SMOTE/classifier)."""
    arr = pipe.named_steps["scaler"].transform(pipe.named_steps["imputer"].transform(X))
    return pd.DataFrame(arr, columns=X.columns, index=X.index)


@lru_cache(maxsize=None)
def get_explainer(disease: str):
    return shap.TreeExplainer(load_model(disease, "xgboost").named_steps["clf"])


def explanation(disease: str, X: pd.DataFrame) -> shap.Explanation:
    """SHAP values (log-odds) with *raw* clinical values attached for readable plots."""
    pipe = load_model(disease, "xgboost")
    exp = get_explainer(disease)(preprocess(pipe, X))
    imputed = pipe.named_steps["imputer"].transform(X)
    exp.data = imputed
    return exp


def top_factors(disease: str, X: pd.DataFrame, k: int = 5) -> list:
    exp = explanation(disease, X)[0]
    rows = [{"feature": n, "value": round(float(v), 3), "shap": round(float(s), 4),
             "effect": "increases risk" if s > 0 else "decreases risk"}
            for n, v, s in zip(exp.feature_names, exp.data, exp.values)]
    return sorted(rows, key=lambda r: abs(r["shap"]), reverse=True)[:k]


def waterfall_figure(disease: str, X: pd.DataFrame):
    plt.close("all")
    shap.plots.waterfall(explanation(disease, X)[0], show=False, max_display=10)
    fig = plt.gcf()
    fig.set_size_inches(8, 5)
    plt.tight_layout()
    return fig


def force_figure(disease: str, X: pd.DataFrame):
    plt.close("all")
    exp = explanation(disease, X)[0]
    shap.plots.force(exp.base_values, exp.values, features=exp.data,
                     feature_names=exp.feature_names, matplotlib=True, show=False)
    fig = plt.gcf()
    fig.set_size_inches(12, 3)
    return fig
