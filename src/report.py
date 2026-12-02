"""Downloadable PDF patient risk report."""
import io
from datetime import datetime

from fpdf import FPDF

from .config import DISEASES

COLORS = {"Low": (46, 125, 50), "Medium": (237, 137, 0), "High": (198, 40, 40)}


def build_pdf(disease: str, features: dict, result: dict, shap_png: bytes) -> bytes:
    cfg = DISEASES[disease]
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, f"{cfg['label']} Risk Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(100)
    pdf.cell(0, 6, datetime.now().strftime("Generated %d %b %Y, %H:%M"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    r, g, b = COLORS[result["risk"]]
    pdf.set_text_color(r, g, b)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, f"Risk: {result['risk'].upper()}  ({result['probability']:.1%} probability)",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Patient inputs", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for f in cfg["features"]:
        v = features[f["name"]]
        shown = f["options"][int(v)] if f["options"] else f"{v} {f['unit']}".strip()
        pdf.cell(80, 6, f["label"], border="B")
        pdf.cell(0, 6, str(shown), border="B", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Key factors driving this prediction (SHAP)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for t in result.get("top_factors", []):
        pdf.cell(0, 6, f"- {t['feature']} = {t['value']}: {t['effect']} (SHAP {t['shap']:+.3f})",
                 new_x="LMARGIN", new_y="NEXT")
    pdf.image(io.BytesIO(shap_png), w=180)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(120)
    pdf.multi_cell(0, 4, "Decision-support screening tool only. It is not a diagnosis; "
                         "clinical judgement and confirmatory tests are required.")
    return bytes(pdf.output())
