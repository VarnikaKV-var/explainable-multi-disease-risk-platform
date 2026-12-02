# 🫀 Explainable Multi-Disease Risk Platform

An AI-powered early-screening web app that estimates **diabetes, heart disease and liver disease** risk from clinical inputs and explains every prediction with **SHAP**, plus an optional **Claude-powered assistant** that turns the result into plain language.

> ⚕️ Educational screening-support tool. Not a medical device and not a diagnosis.

---

## Problem Statement

Early signs of chronic disease are often missed in primary care, and black-box risk scores are hard for clinicians and patients to trust.
Most tools give a number with no reason behind it. This project gives a risk estimate **and** the reasons for it, in a form non-experts can read.

## Solution Summary

Users sign up and log in, pick a condition, enter patient vitals, and get a Low / Medium / High risk band with an animated gauge. Patient-level SHAP waterfall and force plots show which inputs raised or lowered the risk. An AI assistant (Claude) can then explain the result in plain language and answer follow-up questions. A PDF report can be downloaded. Without an API key, the assistant falls back to an offline summary built from the SHAP factors.

---

## Tech Stack

- **Backend / ML:** Python, scikit-learn, XGBoost, imbalanced-learn (SMOTE), SHAP, FastAPI
- **Frontend:** Streamlit with custom CSS, Plotly
- **LLM / AI:** Anthropic Claude API (optional, for plain-language explanations and chat)
- **Database / Auth:** SQLite (standard library) with salted PBKDF2-HMAC-SHA256 password hashing
- **Reports:** fpdf2 (PDF)
- **DevOps:** Docker, pytest, GitHub Actions
- **Hosting:** Streamlit Community Cloud (optional)
- **Version control:** Git + GitHub

---

## Project Structure

```
root/
├── app/app.py            # Streamlit UI (landing, prediction, model insights, about)
├── api/main.py           # FastAPI backend (/predict/{disease}, /docs)
├── src/
│   ├── config.py         # disease definitions, feature ranges, risk thresholds
│   ├── data.py           # loading and cleaning
│   ├── train.py          # SMOTE + tuning + evaluation + plots
│   ├── predict.py        # inference and risk bands
│   ├── explain.py        # SHAP waterfall / force / top factors
│   ├── report.py         # PDF report
│   ├── agent.py          # offline plain-English patient parser (no API key)
│   ├── ai_assistant.py   # Claude explanations + offline fallback
│   ├── auth.py           # sign up / log in (SQLite, hashed passwords)
│   └── history_db.py     # per-user prediction history (SQLite)
├── .streamlit/config.toml  # theme
├── models/               # trained pipelines (9 .pkl files)
├── results/              # model comparison, ROC, SMOTE and SHAP plots
├── data/                 # datasets + sources (app.db is created here at first run, git-ignored)
├── tests/                # pytest suite (35 tests)
├── requirements.txt
├── Dockerfile / docker-compose.yml
└── README.md
```

---

## Setup Instructions (with Conda)

```bash
# 1. Clone the repository
git clone https://github.com/VarnikaKV-var/explainable-multi-disease-risk-platform.git
cd explainable-multi-disease-risk-platform

# 2. Create and activate a conda environment
conda create -n cloudcosmos python=3.11 -y
conda activate cloudcosmos

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app  ->  http://localhost:8501
streamlit run app/app.py
```

Optional:

```bash
python -m src.train              # retrain all 9 models (trained models are already included)
uvicorn api.main:app --reload    # API -> http://localhost:8000/docs
docker compose up --build        # UI on :8501, API on :8000
```

Without conda, use `python -m venv venv` and activate it instead.

### Enable the AI assistant (optional)

The app works fully without a key (offline summary). For Claude-powered answers, either paste a key in the sidebar under **AI settings**, or set it before running:

```bash
# Windows PowerShell
$env:ANTHROPIC_API_KEY="your-key"
# macOS / Linux
export ANTHROPIC_API_KEY="your-key"
```

---

## Deployment

**Live Demo URL:** (https://explainable-multi-disease-risk-platform-neendylrn2rbv9azokwxbe.streamlit.app/)

If not deployed, run locally with the steps above. To deploy free: push to GitHub, open share.streamlit.io, choose this repo with main file `app/app.py`, and add `ANTHROPIC_API_KEY` under app secrets if you want the AI assistant.

---

## Demo Video (Mandatory)

**YouTube Link:** `ADD-YOUR-YOUTUBE-LINK-HERE`

The video shows: choosing a condition, entering vitals, the risk gauge and SHAP explanation, the AI assistant, the model comparison page and the PDF download.

---

## Features

- **Three diseases, one app:** diabetes, heart and liver risk with Low / Medium / High bands (35% and 65% thresholds)
- **Explainability:** per-patient SHAP waterfall and force plots, top-factor chart, global SHAP importance
- **AI health assistant:** plain-language explanation and follow-up chat powered by Claude, with an offline fallback and safety rules (no diagnosis, no medication advice)
- **Model comparison:** Logistic Regression vs Random Forest vs XGBoost with 5-fold CV and SMOTE inside training folds only (no leakage)
- **Offline 'describe the patient' agent:** type a sentence such as "45 year old woman, glucose 150, BMI 31" and the app detects the condition, fills the form and can run the real model. Rule-based, free, no internet or API key needed
- **User accounts:** sign up, then log in before using the app; each user has a private **History** page (trend chart, record details, CSV export, delete)
- **Premium dashboard UI:** responsive layout, animated gauge, interactive Plotly charts, input tooltips
- **Downloadable PDF report** and a **FastAPI** endpoint for programmatic use

---

## 🧩 Technical Architecture

```
Login gate (src/auth.py) -> Streamlit UI  ->  src/predict.py  ->  XGBoost pipeline (impute -> scale -> model)  ->  probability + risk band
                       |
                       +->  src/explain.py  ->  SHAP TreeExplainer  ->  top factors, waterfall, force plot
                       |
                       +->  src/ai_assistant.py  ->  Claude API (context = inputs + probability + SHAP factors)
                                                    or offline summary when no key / on error
Streamlit UI  ->  src/history_db.py  ->  SQLite (users, predictions)
Streamlit UI  ->  src/report.py  ->  PDF report
FastAPI       ->  src/predict.py  ->  JSON risk + factors
```

The language model only **explains** the model's output. It never changes the prediction.

---

## 🧪 Testing

```bash
pytest -q        # 35 tests
```

### Results (held-out 20% stratified test set, seed 42)

| Disease | Model | Accuracy | AUC-ROC | CV AUC (5-fold) |
|:--|:--|--:|--:|--:|
| Diabetes | XGBoost | 0.727 | 0.815 | 0.829 |
| Heart Disease | Random Forest | 0.836 | 0.916 | 0.896 |
| Heart Disease | XGBoost | 0.787 | 0.858 | 0.878 |
| Liver Disease | Logistic Regression | 0.701 | 0.831 | 0.717 |
| Liver Disease | XGBoost | 0.709 | 0.748 | 0.722 |

Full table for all 9 models: `results/model_comparison.csv`.

---

## Known Limitations

- Trained on small public datasets (test sets of 61 to 154 patients), so small metric differences are within noise.
- Not clinically validated; not for diagnosis or treatment decisions.
- XGBoost is the explained model but is not the top AUC for every disease (Random Forest leads on heart, Logistic Regression on liver).
- The offline agent understands common phrasing only; unusual wording may be missed, and users can always adjust the sliders.
- The optional AI assistant needs an API key and internet access; answers can be imperfect and are limited to general guidance.
- When AI is connected, inputs and questions are sent to the Anthropic API. Do not enter real patient identities.
- Accounts and history are stored in a local SQLite file; on free hosts with temporary storage (e.g. Streamlit Community Cloud) this data can reset when the app restarts. There is no password reset or email verification (MVP).
- Datasets reflect specific populations (PIMA, Cleveland, Indian liver cohort) and may not generalise.

---

## 🧾 References

**Datasets**
- [PIMA Indians Diabetes (UCI ML / Kaggle)](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- [UCI Heart Disease, Cleveland](https://archive.ics.uci.edu/dataset/45/heart+disease)
- [Indian Liver Patient Dataset (ILPD)](https://www.kaggle.com/datasets/uciml/indian-liver-patient-records)

**Libraries and models**
- [scikit-learn](https://scikit-learn.org), [XGBoost](https://xgboost.readthedocs.io), [imbalanced-learn](https://imbalanced-learn.org), [SHAP](https://github.com/shap/shap)
- [Streamlit](https://streamlit.io), [Plotly](https://plotly.com/python/), [FastAPI](https://fastapi.tiangolo.com), [fpdf2](https://github.com/py-pdf/fpdf2)

**AI tools used**
- **Anthropic Claude API:** runtime feature (optional) that explains results in plain language.
- **Offline agent (`src/agent.py`):** rule-based text parser (regular expressions), no AI model or external service.
- **Claude (Anthropic chat assistant):** used as a coding assistant during the hackathon for the UI redesign (`app/app.py`, theme) and the `src/ai_assistant.py` module. All ML models, training, SHAP logic and data processing are my own work from the original project.

---

## ⚖️ License

MIT License *(change or delete if you prefer)*

## 🙌 Acknowledgements

Thanks to the open-source maintainers of the libraries above, and to CloudCosmos for the hackathon.
