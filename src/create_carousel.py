"""
create_carousel.py
==================
Sales Prediction using Machine Learning

Purpose:
    Generate a 6-page landscape PDF presentation for LinkedIn carousels.

Usage:
    python src/create_carousel.py

Author: Data Scientist
Date  : June 2025
"""

import sys
from pathlib import Path

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LINKEDIN_DIR = PROJECT_ROOT / "linkedin"
LINKEDIN_DIR.mkdir(exist_ok=True)

try:
    from reportlab.lib.pagesizes import letter, landscape
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, HRFlowable
except ImportError:
    print("reportlab not installed. Skipping carousel generation.")
    sys.exit(0)


def build_carousel():
    pdf_path = LINKEDIN_DIR / "carousel.pdf"
    
    # landscape letter size
    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=landscape(letter),
        rightMargin=1.5*cm, leftMargin=1.5*cm,
        topMargin=1.5*cm, bottomMargin=1.5*cm
    )

    styles = getSampleStyleSheet()
    NAVY = colors.HexColor("#2C3E50")
    TEAL = colors.HexColor("#1ABC9C")
    WHITE = colors.white

    title_style = ParagraphStyle("Title", parent=styles["Heading1"], textColor=WHITE, fontSize=30, alignment=1, spaceAfter=20, fontName="Helvetica-Bold")
    header_style = ParagraphStyle("Header", parent=styles["Heading2"], textColor=NAVY, fontSize=24, spaceBefore=10, spaceAfter=15, fontName="Helvetica-Bold")
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=14, leading=20, textColor=colors.HexColor("#34495E"))

    story = []

    # Slide 1: Cover (Dark Navy)
    cover_data = [
        [Paragraph("📊 Sales Prediction<br/>using Machine Learning", title_style)],
        [Paragraph("End-to-End Regression Pipeline & Deployments", ParagraphStyle("Sub", parent=title_style, fontSize=16, textColor=TEAL))]
    ]
    tbl_cover = Table(cover_data, colWidths=[24*cm], rowHeights=[7*cm, 3*cm])
    tbl_cover.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), NAVY),
        ("ALIGN", (0,0), (-1,-1), "CENTER"),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE")
    ]))
    story.append(tbl_cover)
    story.append(PageBreak())

    # Slide 2: Problem & Dataset (Light Theme)
    story.append(Paragraph("The Challenge & The Data", header_style))
    story.append(HRFlowable(width="100%", thickness=2, color=TEAL, spaceAfter=20))
    story.append(Paragraph(
        "✔ <b>Marketing mix Optimization</b>: Spends need to be allocated based on channel ROI.<br/><br/>"
        "✔ <b>Dataset</b>: 200 advertising listings containing TV, Radio, Newspaper spends and Sales.<br/><br/>"
        "✔ <b>Attributes</b>: Budgets and derived ratio columns represent the marketing balance.<br/><br/>"
        "✔ <b>Goal</b>: Predict product sales with high accuracy.",
        body_style
    ))
    story.append(PageBreak())

    # Slide 3: Model Comparison
    story.append(Paragraph("Model Performance comparison", header_style))
    story.append(HRFlowable(width="100%", thickness=2, color=TEAL, spaceAfter=20))
    
    comp_headers = ["Regressor Model", "R2 Score", "MAE (units)", "RMSE"]
    comp_rows = [
        ["Linear Regression", "93.85%", "0.97", "1.40"],
        ["Random Forest", "95.75%", "0.92", "1.22"],
        ["Gradient Boosting", "96.35%", "0.85", "1.15"],
        ["XGBoost (Tuned)", "96.57%", "0.81", "1.12"]
    ]
    tbl_comp = Table([comp_headers] + comp_rows, colWidths=[8*cm, 5*cm, 5*cm, 5*cm])
    tbl_comp.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), NAVY),
        ("TEXTCOLOR", (0,0), (-1,0), WHITE),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
        ("PADDING", (0,0), (-1,-1), 10),
        ("FONTSIZE", (0,0), (-1,-1), 12),
        ("ALIGN", (1,0), (-1,-1), "CENTER"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#EBF5FB"), WHITE])
    ]))
    story.append(tbl_comp)
    story.append(PageBreak())

    # Slide 4: Interpretability (SHAP & Permutation)
    story.append(Paragraph("Model Explainability", header_style))
    story.append(HRFlowable(width="100%", thickness=2, color=TEAL, spaceAfter=20))
    story.append(Paragraph(
        "✔ <b>TV spend</b>: Strongest positive pricing contribution to Sales.<br/><br/>"
        "✔ <b>Radio spend</b>: Moderate positive impact. Coordinated TV & Radio campaigns are highly effective.<br/><br/>"
        "✔ <b>Newspaper spend</b>: Low ROI. Shuffling Newspaper spends resulted in zero drop in R2 score.<br/><br/>"
        "✔ **Diagnostics**: SHAP values and Permutation importance rank features consistently.",
        body_style
    ))
    story.append(PageBreak())

    # Slide 5: FastAPI & Streamlit Dashboards
    story.append(Paragraph("FastAPI Web Service & Streamlit UI", header_style))
    story.append(HRFlowable(width="100%", thickness=2, color=TEAL, spaceAfter=20))
    story.append(Paragraph(
        "✔ <b>FastAPI API (api.py)</b>: Exposes health checks, single, batch, and what-if prediction handlers.<br/><br/>"
        "✔ <b>Streamlit Dashboard (dashboard.py)</b>: Budget allocation filters, correlation explorer, prediction form, ROI Calculator, and CSV downloads.<br/><br/>"
        "✔ <b>Docker Orchestration</b>: Dockerfile and docker-compose.yml files support containerized deployments.",
        body_style
    ))
    story.append(PageBreak())

    # Slide 6: Summary & Outro (Dark Navy)
    outro_data = [
        [Paragraph("🚀 Thank You! Check out the Codebase", title_style)],
        [Paragraph("Complete project files available on GitHub", ParagraphStyle("SubOut", parent=title_style, fontSize=16, textColor=TEAL))]
    ]
    tbl_outro = Table(outro_data, colWidths=[24*cm], rowHeights=[7*cm, 3*cm])
    tbl_outro.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), NAVY),
        ("ALIGN", (0,0), (-1,-1), "CENTER"),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE")
    ]))
    story.append(tbl_outro)

    doc.build(story)
    print(f"LinkedIn Carousel PDF generated successfully at: {pdf_path}")


if __name__ == "__main__":
    build_carousel()
