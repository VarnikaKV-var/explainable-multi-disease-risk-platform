"""AI explanation layer. Presentation only: it never changes a prediction.

Uses the Anthropic API when a key is available; otherwise falls back to an
offline, rule-based summary built from the same SHAP factors.
"""
import os

from .config import DISEASES, HIGH_THRESHOLD, LOW_THRESHOLD

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
MAX_TOKENS = 700

SYSTEM_PROMPT = """You are a careful health-education assistant inside a disease-risk screening app.
A machine-learning model (XGBoost) has already produced the risk estimate and SHAP factors shown below.
Your job is to EXPLAIN them in warm, plain language (about an 8th-grade reading level) and answer follow-up questions.

Rules:
- Use only the numbers in the context. Never change, recompute or contradict the model's result.
- This is a screening aid, NOT a diagnosis. Say so briefly when relevant.
- Give general lifestyle and follow-up guidance only. No medication names or doses, no treatment plans.
- If risk is Medium or High, encourage a check with a doctor and suitable lab tests. If the user mentions severe or
  sudden symptoms (chest pain, trouble breathing, fainting, confusion), tell them to seek urgent medical care now.
- Be concise: short paragraphs or a few bullets. Do not be alarming. If a question is unrelated to health or this
  result, politely steer back.

CONTEXT
{context}"""

EXPLAIN_PROMPT = ("Explain this result in plain language: what the risk level means, which factors matter most, "
                  "and sensible next steps.")

TIPS = {
    "diabetes": ["Balanced meals with fewer sugary drinks and refined carbs", "About 150 minutes of activity a week",
                 "Gradual weight management if BMI is high", "Regular fasting glucose / HbA1c checks"],
    "heart": ["Blood pressure and cholesterol checks", "Regular aerobic exercise as advised by a doctor",
              "No smoking and limited salt and alcohol", "Discuss ECG or stress-test findings with a cardiologist"],
    "liver": ["Limit alcohol and avoid unnecessary supplements", "Healthy weight and balanced diet",
              "Repeat liver function tests as advised", "Ask about hepatitis screening and vaccination"],
}


def resolve_key(user_key=None):
    """API key from the sidebar box, the environment, or Streamlit secrets."""
    if user_key and user_key.strip():
        return user_key.strip()
    if os.getenv("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    try:
        import streamlit as st
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return None


def build_context(disease, features, result):
    cfg = DISEASES[disease]
    lines = [f"Condition: {cfg['label']}",
             f"Model: {result.get('model', 'xgboost')}",
             f"Estimated probability: {result['probability']:.1%} -> {result['risk']} risk "
             f"(Low < {LOW_THRESHOLD:.0%}, High > {HIGH_THRESHOLD:.0%})", "Patient inputs:"]
    for f in cfg["features"]:
        v = features.get(f["name"])
        shown = f["options"].get(v, v) if f["options"] else v
        unit = f" {f['unit']}" if f["unit"] else ""
        lines.append(f"- {f['label']}: {shown}{unit}")
    lines.append("Top SHAP factors (positive raises risk, negative lowers it):")
    for t in result.get("top_factors", []):
        lines.append(f"- {t['feature']} = {t['value']}: SHAP {t['shap']:+.3f} ({t['effect']})")
    return "\n".join(lines)


def offline_summary(disease, result):
    cfg = DISEASES[disease]
    top = result.get("top_factors", [])
    up = [t["feature"] for t in top if t["shap"] > 0][:3]
    down = [t["feature"] for t in top if t["shap"] < 0][:3]
    msg = {"Low": "This is a low estimate, which is reassuring.",
           "Medium": "This is a moderate estimate, so a check-up is a sensible next step.",
           "High": "This is a high estimate, so prompt clinical evaluation is recommended."}[result["risk"]]
    out = [f"**Your estimated {cfg['label'].lower()} risk is {result['probability']:.0%} ({result['risk']}).** {msg}"]
    if up:
        out.append("**Factors raising the estimate:** " + ", ".join(up) + ".")
    if down:
        out.append("**Factors lowering it:** " + ", ".join(down) + ".")
    out.append("**General tips:**\n" + "\n".join(f"- {t}" for t in TIPS[disease]))
    out.append("*This is a screening aid, not a diagnosis. Please confirm with a doctor.*")
    return "\n\n".join(out)


def stream_reply(api_key, messages, context):
    """Yield text chunks from Claude. Raises on any API/problem."""
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    with client.messages.stream(model=MODEL, max_tokens=MAX_TOKENS,
                                system=SYSTEM_PROMPT.format(context=context), messages=messages) as s:
        for text in s.text_stream:
            yield text


def reply_stream(api_key, messages, disease, features, result):
    """Never raises: uses Claude when possible, otherwise the offline summary."""
    if not api_key:
        yield offline_summary(disease, result) + (
            "\n\n> 🔌 *Offline mode. Add an Anthropic API key in the sidebar (AI settings) for full AI answers "
            "and chat.*")
        return
    try:
        yield from stream_reply(api_key, messages, build_context(disease, features, result))
    except Exception as e:  # network, auth, rate limit, package missing...
        yield (f"> ⚠️ AI service unavailable ({type(e).__name__}). Showing the offline summary instead.\n\n"
               + offline_summary(disease, result))
