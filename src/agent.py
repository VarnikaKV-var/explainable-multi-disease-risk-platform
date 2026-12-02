"""Offline 'describe the patient' agent. No internet, no API key, no cost.

Reads a plain-English sentence, works out which condition it is about, extracts the clinical
values it can find, validates them against the allowed ranges, and returns them so the app can
fill the form. It never predicts anything itself: your trained models still do that.
"""
import re
from dataclasses import dataclass, field

from .config import DISEASES

WORDS = {"zero": 0, "no": 0, "none": 0, "never": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}

EXAMPLES = {
    "diabetes": "45 year old woman, glucose 150, BMI 31, blood pressure 82/80, insulin 120, two pregnancies",
    "heart": "58 year old man with atypical angina, BP 150/90, cholesterol 260, max heart rate 140, exercise induced angina",
    "liver": "52 year old male, total bilirubin 2.4, direct bilirubin 1.1, ALT 90, AST 110, albumin 2.9",
}

KEYWORDS = {
    "diabetes": ["diabet", "glucose", "insulin", "bmi", "pregnan", "pedigree", "skin fold", "blood sugar", "triceps"],
    "heart": ["heart", "cardiac", "cholesterol", "chest pain", "angina", "ecg", "oldpeak", "st depression",
              "vessel", "thalass", "max heart rate", "pulse"],
    "liver": ["liver", "hepat", "bilirubin", "albumin", "sgpt", "sgot", "alkaline", "globulin", "alt ", "ast "],
}

# synonyms (regex fragments), checked in this order so longer phrases win over shorter ones
SYNONYMS = {
    "diabetes": [("Glucose", r"glucose|blood sugar|sugar level|sugar"),
                 ("SkinThickness", r"skin\s*fold(?:\s*thickness)?|skin thickness|triceps"),
                 ("Insulin", r"insulin"),
                 ("BMI", r"bmi|body mass index"),
                 ("DiabetesPedigreeFunction", r"pedigree(?:\s*function)?|dpf")],
    "heart": [("chol", r"cholesterol|chol"),
              ("thalach", r"max(?:imum)?\s*heart\s*rate|heart\s*rate|pulse|thalach"),
              ("oldpeak", r"oldpeak|st\s*depression"),
              ("ca", r"(?:major\s*)?vessels?(?:\s*coloured|\s*colored)?")],
    "liver": [("Albumin_and_Globulin_Ratio", r"a\s*/\s*g\s*ratio|albumin\s*(?:and|/|to)?\s*globulin(?:\s*ratio)?"),
              ("Direct_Bilirubin", r"direct\s*bilirubin|conjugated\s*bilirubin|d\.?\s*bil"),
              ("Total_Bilirubin", r"total\s*bilirubin|bilirubin|t\.?\s*bil"),
              ("Alkaline_Phosphotase", r"alkaline\s*phosphatase|alkaline\s*phosphotase|alk\s*phos|alp"),
              ("Alamine_Aminotransferase", r"alt|sgpt|al[ae]nine\s*(?:amino)?transferase|alanine\s*transaminase"),
              ("Aspartate_Aminotransferase", r"ast|sgot|aspartate\s*(?:amino)?transferase|aspartate\s*transaminase"),
              ("Total_Protiens", r"total\s*proteins?|total\s*protiens|proteins?"),
              ("Albumin", r"albumin")],
}
LEAD = r"\s*(?:levels?|values?|readings?|scores?|ratio|count)?\s*(?:is|was|of|at|=|:|around|about|approximately|~)?\s*[:=]?\s*"
NUM = r"(\d+(?:\.\d+)?)"


@dataclass
class Parsed:
    disease: str
    values: dict = field(default_factory=dict)      # extracted + validated, keyed by feature name
    assumed: list = field(default_factory=list)     # feature labels left at default
    warnings: list = field(default_factory=list)
    guessed: bool = False                           # True if the condition was inferred from the text


def _spec(disease):
    return {f["name"]: f for f in DISEASES[disease]["features"]}


def _cast(f, v):
    if f["options"]:
        return int(v)
    if isinstance(f["step"], float):
        return round(float(v), 2 if f["step"] < 0.1 else 1)
    return int(round(float(v)))


def detect_disease(text, current="diabetes"):
    t = text.lower() + " "
    scores = {d: sum(3 if k in ("diabet", "heart", "liver") else 1 for k in kws if k in t) for d, kws in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return (best, True) if scores[best] > 0 else (current, False)


def _first(pattern, text, flags=re.I):
    m = re.search(pattern, text, flags)
    return m


def _negated(text, start):
    return bool(re.search(r"\b(?:no|not|without|denies|negative for|absence of)\W*(?:\w+\W+){0,2}$", text[:start].lower()))


def _extract_common(disease, text, found):
    """Age, sex, blood pressure and other patterns that need special handling."""
    low = text.lower()
    age_name = "age" if disease == "heart" else "Age"
    m = _first(r"(\d{1,3})\s*[- ]?\s*(?:years?|yrs?|y/o|yo)\b", low) or _first(r"\bage[d]?\s*(?:is|of|:|=)?\s*(\d{1,3})\b", low)
    m = m or _first(r"\b(?:is|aged)\s+(\d{2})\b(?!\s*(?:mg|kg|cm|bpm|%|/))", low) \
        or _first(r"\b(?:male|female|man|woman)\s*,?\s*(\d{2})\b(?!\s*(?:mg|kg|cm|bpm|%|/))", low)
    if m:
        found[age_name] = float(m.group(1))
    sex_name = {"heart": "sex", "liver": "Gender"}.get(disease)
    if sex_name:
        if re.search(r"\b(woman|women|female|girl|lady|she|her)\b", low):
            found[sex_name] = 0
        elif re.search(r"\b(man|male|boy|gentleman|he|his)\b", low):
            found[sex_name] = 1
    bp = _first(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b", low)
    sys_v = dia_v = None
    if bp and not re.search(r"a\s*/\s*g", low[max(0, bp.start() - 4):bp.start() + 1]):
        sys_v, dia_v = float(bp.group(1)), float(bp.group(2))
    m = _first(r"\bsystolic" + LEAD + NUM, low)
    sys_v = float(m.group(1)) if m else sys_v
    m = _first(r"\bdiastolic" + LEAD + NUM, low)
    dia_v = float(m.group(1)) if m else dia_v
    m = _first(r"\b(?:resting\s*)?(?:bp|blood\s*pressure)" + LEAD + NUM + r"(?!\s*/)", low)
    single = float(m.group(1)) if m else None
    if disease == "diabetes":
        v = dia_v if dia_v is not None else single
        if v is not None:
            found["BloodPressure"] = v
    elif disease == "heart":
        v = sys_v if sys_v is not None else single
        if v is not None:
            found["trestbps"] = v


def _extract_diabetes_extras(text, found):
    low = text.lower()
    m = (_first(r"(\d+|zero|no|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:pregnanc(?:y|ies)|children|kids|births|times\s+pregnant)", low)
         or _first(r"pregnanc(?:y|ies)" + LEAD + r"(\d+)", low) or _first(r"gravida\s*(\d+)", low))
    if m:
        g = m.group(1)
        found["Pregnancies"] = float(g) if g.isdigit() else WORDS.get(g, 0)
    elif re.search(r"never\s+(?:been\s+)?pregnant", low):
        found["Pregnancies"] = 0
    if "BMI" not in found:
        kg = _first(r"(\d+(?:\.\d+)?)\s*kg", low)
        cm = _first(r"(\d{2,3}(?:\.\d+)?)\s*cm", low)
        mt = _first(r"\b(\d(?:\.\d{1,2})?)\s*m\b", low)
        h = float(cm.group(1)) / 100 if cm else (float(mt.group(1)) if mt else None)
        if kg and h and 0.5 < h < 2.5:
            found["BMI"] = round(float(kg.group(1)) / (h * h), 1)


def _extract_heart_extras(text, found):
    low = text.lower()
    t = low
    if re.search(r"non[- ]?anginal", t):
        found["cp"] = 2
    elif re.search(r"atypical\s+angina", t):
        found["cp"] = 1
    elif re.search(r"(?:typical|classic)\s+angina", t):
        found["cp"] = 0
    elif re.search(r"asymptomatic|no\s+chest\s+pain", t):
        found["cp"] = 3
    m = _first(r"exercise[- ]induced\s+angina|angina\s+(?:on|during|with)\s+exercise|exertional\s+angina", t)
    if m:
        found["exang"] = 0 if _negated(t, m.start()) else 1
    if re.search(r"(?:high|elevated|raised)\s+(?:fasting\s+)?(?:blood\s+)?sugar|fasting\s+(?:blood\s+)?sugar\s*(?:>|above|over|greater than)\s*120|fasting\s+(?:blood\s+)?sugar\s+(?:is\s+)?(?:high|elevated|raised)|fbs\s*(?:yes|true|high)", t):
        found["fbs"] = 1
    elif re.search(r"normal\s+fasting\s+(?:blood\s+)?sugar|fbs\s*(?:no|false|normal)", t):
        found["fbs"] = 0
    if re.search(r"lv\s+hypertrophy|left\s+ventricular\s+hypertrophy", t):
        found["restecg"] = 2
    elif re.search(r"st[- ]?t\b|st\s+abnormality", t):
        found["restecg"] = 1
    elif re.search(r"normal\s+ecg|ecg\s+(?:is\s+)?normal", t):
        found["restecg"] = 0
    if re.search(r"downsloping", t):
        found["slope"] = 2
    elif re.search(r"upsloping", t):
        found["slope"] = 0
    elif re.search(r"flat", t) and re.search(r"slope|st\b", t):
        found["slope"] = 1
    m = _first(r"\b(\d)\s+(?:major\s+)?vessels?", t)
    if m:
        found["ca"] = float(m.group(1))
    if re.search(r"reversible\s+defect", t):
        found["thal"] = 3
    elif re.search(r"fixed\s+defect", t):
        found["thal"] = 1
    elif re.search(r"normal\s+thal", t):
        found["thal"] = 2


def parse(text: str, current: str = "diabetes") -> Parsed:
    text = (text or "").strip()
    disease, guessed = detect_disease(text, current)
    spec = _spec(disease)
    found, work = {}, " " + text.lower() + " "
    _extract_common(disease, text, found)
    if disease == "diabetes":
        _extract_diabetes_extras(text, found)
    if disease == "heart":
        _extract_heart_extras(text, found)
    for name, syns in SYNONYMS.get(disease, []):
        if name in found:
            continue
        m = re.search(rf"\b(?:{syns})\b" + LEAD + NUM, work)
        if m:
            found[name] = float(m.group(1))
            work = work[:m.start()] + " " * (m.end() - m.start()) + work[m.end():]
    out = Parsed(disease=disease, guessed=guessed)
    for name, v in found.items():
        f = spec[name]
        if v < f["min"] or v > f["max"]:
            out.warnings.append(f"{f['label']} {v:g} is outside the supported range "
                                f"({f['min']:g} to {f['max']:g}), so I ignored it.")
            continue
        out.values[name] = _cast(f, v)
    out.assumed = [f["label"] for f in DISEASES[disease]["features"] if f["name"] not in out.values]
    return out


def _show(f, v):
    if f["options"]:
        return f["options"][v]
    return f"{v:g}{(' ' + f['unit']) if f['unit'] else ''}"


def describe(p: Parsed) -> str:
    """Friendly summary of what the agent understood."""
    cfg = DISEASES[p.disease]
    if not p.values:
        return ("I couldn't find any clinical values in that. Try something like:\n\n> " + EXAMPLES[p.disease]
                + "\n\nOr set the sliders yourself below.")
    spec = _spec(p.disease)
    lines = [f"I understood this as **{cfg['label']}** and filled in {len(p.values)} of "
             f"{len(cfg['features'])} values:"]
    lines += [f"- {spec[n]['label']}: **{_show(spec[n], v)}**" for n, v in p.values.items()]
    if p.assumed:
        lines.append(f"\nI left typical defaults for: {', '.join(p.assumed)}. "
                     "Adjust the sliders below if you know them, then press **Predict Risk**.")
    for w in p.warnings:
        lines.append(f"\n⚠️ {w}")
    return "\n".join(lines)
