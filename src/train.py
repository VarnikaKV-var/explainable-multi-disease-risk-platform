"""Train, tune, evaluate and save Logistic Regression / Random Forest / XGBoost for every disease.

Pipeline per model: median imputer -> StandardScaler -> SMOTE -> classifier.
SMOTE lives inside the imblearn Pipeline, so it only ever touches training folds
(never validation folds or the held-out test set).
Run:  python -m src.train
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import DISEASES, MODEL_DIR, MODEL_LABELS, RESULTS_DIR
from .data import load_dataset
from .explain import preprocess

SEED = 42


def model_zoo():
    return {
        "logistic_regression": (LogisticRegression(max_iter=2000, random_state=SEED),
                                {"clf__C": [0.1, 1, 10]}),
        "random_forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1),
                          {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 8],
                           "clf__min_samples_leaf": [1, 3]}),
        "xgboost": (XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1),
                    {"clf__n_estimators": [100, 200], "clf__max_depth": [3, 5],
                     "clf__learning_rate": [0.05, 0.1]}),
    }


def build_pipeline(clf):
    return ImbPipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("smote", SMOTE(random_state=SEED)),
                        ("clf", clf)])


def plot_class_balance(disease, y_train, y_res):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    before, after = y_train.value_counts().sort_index(), pd.Series(y_res).value_counts().sort_index()
    x = range(2)
    ax.bar([i - 0.2 for i in x], before.values, 0.4, label="Before SMOTE", color="#6b7fd7")
    ax.bar([i + 0.2 for i in x], after.values, 0.4, label="After SMOTE", color="#2e9e6b")
    ax.set_xticks(list(x)); ax.set_xticklabels(["No disease", "Disease"])
    ax.set_ylabel("Training samples"); ax.set_title(f"{DISEASES[disease]['label']}: class balance")
    ax.legend(); fig.tight_layout(); fig.savefig(RESULTS_DIR / f"{disease}_class_balance.png", dpi=130)
    plt.close(fig)


def train_disease(disease):
    X, y = load_dataset(disease)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    imp_sc = ImbPipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    _, y_res = SMOTE(random_state=SEED).fit_resample(imp_sc.fit_transform(X_tr), y_tr)
    plot_class_balance(disease, y_tr, y_res)

    rows, roc_data, info = [], {}, {"train_counts": y_tr.value_counts().to_dict(),
                                    "after_smote": pd.Series(y_res).value_counts().to_dict(),
                                    "n_samples": len(X), "n_features": X.shape[1]}
    for name, (clf, grid) in model_zoo().items():
        search = GridSearchCV(build_pipeline(clf), grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X_tr, y_tr)
        best = search.best_estimator_
        prob = best.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append({"Disease": DISEASES[disease]["label"], "Model": MODEL_LABELS[name],
                     "Accuracy": accuracy_score(y_te, pred), "Precision": precision_score(y_te, pred),
                     "Recall": recall_score(y_te, pred), "F1-Score": f1_score(y_te, pred),
                     "AUC-ROC": roc_auc_score(y_te, prob), "CV AUC (5-fold)": search.best_score_})
        info[name] = {"best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()}}
        roc_data[name] = roc_curve(y_te, prob)[:2]
        joblib.dump(best, MODEL_DIR / f"{disease}_{name}.pkl", compress=3)
        print(f"  {MODEL_LABELS[name]:<20} AUC={rows[-1]['AUC-ROC']:.3f}  F1={rows[-1]['F1-Score']:.3f}")

    # ROC curves
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, (fpr, tpr) in roc_data.items():
        ax.plot(fpr, tpr, label=MODEL_LABELS[name])
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"{DISEASES[disease]['label']}: ROC curves")
    ax.legend(); fig.tight_layout(); fig.savefig(RESULTS_DIR / f"{disease}_roc.png", dpi=130); plt.close(fig)

    # Global SHAP summary (beeswarm) on the held-out test set
    xgb_pipe = joblib.load(MODEL_DIR / f"{disease}_xgboost.pkl")
    exp = shap.TreeExplainer(xgb_pipe.named_steps["clf"])(preprocess(xgb_pipe, X_te))
    exp.data = xgb_pipe.named_steps["imputer"].transform(X_te)
    plt.figure(); shap.plots.beeswarm(exp, show=False, max_display=12)
    plt.title(f"{DISEASES[disease]['label']}: SHAP feature impact")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / f"{disease}_shap_summary.png", dpi=130); plt.close("all")
    return rows, info


def main():
    MODEL_DIR.mkdir(exist_ok=True); RESULTS_DIR.mkdir(exist_ok=True)
    all_rows, all_info = [], {}
    for disease in DISEASES:
        print(f"[{disease}]")
        rows, info = train_disease(disease)
        all_rows += rows; all_info[disease] = info
    table = pd.DataFrame(all_rows).round(4)
    table.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    (RESULTS_DIR / "training_info.json").write_text(json.dumps(all_info, indent=2, default=int))
    print("\n", table.to_string(index=False))


if __name__ == "__main__":
    main()
