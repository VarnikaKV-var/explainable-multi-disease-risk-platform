"""Dataset loading and clinical cleaning."""
import numpy as np
import pandas as pd

from .config import DATA_DIR, DISEASES, feature_names


def clean_input(df: pd.DataFrame, disease: str) -> pd.DataFrame:
    """Zeros that are clinically impossible (PIMA) mean 'not recorded' -> NaN (imputed in the pipeline)."""
    df = df.copy()
    for col in DISEASES[disease]["zero_missing"]:
        df[col] = df[col].replace(0, np.nan)
    return df


def load_dataset(disease: str):
    cfg = DISEASES[disease]
    df = pd.read_csv(DATA_DIR / cfg["file"], encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    if disease == "liver":
        df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
        df["Dataset"] = (df["Dataset"] == 1).astype(int)  # 1 = liver patient, 2 = healthy -> 0
    X = clean_input(df[feature_names(disease)].astype(float), disease)
    y = df[cfg["target"]].astype(int)
    return X, y
