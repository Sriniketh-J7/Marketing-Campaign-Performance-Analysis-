"""
report_generator.py
Generates a professional PDF report using ReportLab.
Includes: summary, data cleaning report, model comparison table,
feature importance, business insights, and prediction segment breakdown.
"""

import io
import pandas as pd
import numpy as np
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, KeepTogether
)
from reportlab.platypus import Image as RLImage


# ─────────────────────────────────────────────────────────────────
# COLORS
# ─────────────────────────────────────────────────────────────────
DARK_BLUE = colors.HexColor("#1E3A5F")
MID_BLUE = colors.HexColor("#2E75B6")
LIGHT_BLUE = colors.HexColor("#D6E4F0")
ACCENT = colors.HexColor("#E74C3C")
GREEN = colors.HexColor("#27AE60")
LIGHT_GRAY = colors.HexColor("#F5F6FA")
DARK_GRAY = colors.HexColor("#2C3E50")
MED_GRAY = colors.HexColor("#7F8C8D")
WHITE = colors.white


# ─────────────────────────────────────────────────────────────────
# STYLES
# ─────────────────────────────────────────────────────────────────
def get_styles():
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "ReportTitle", fontSize=24, textColor=WHITE,
            fontName="Helvetica-Bold", alignment=TA_CENTER, spaceAfter=6
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle", fontSize=12, textColor=LIGHT_BLUE,
            fontName="Helvetica", alignment=TA_CENTER, spaceAfter=4
        ),
        "section_header": ParagraphStyle(
            "SectionHeader", fontSize=14, textColor=DARK_BLUE,
            fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=6,
            borderPad=4
        ),
        "body": ParagraphStyle(
            "Body", fontSize=10, textColor=DARK_GRAY,
            fontName="Helvetica", spaceAfter=4, leading=14
        ),
        "small": ParagraphStyle(
            "Small", fontSize=8, textColor=MED_GRAY,
            fontName="Helvetica", spaceAfter=2
        ),
        "insight_title": ParagraphStyle(
            "InsightTitle", fontSize=11, textColor=DARK_BLUE,
            fontName="Helvetica-Bold", spaceAfter=2
        ),
        "insight_value": ParagraphStyle(
            "InsightValue", fontSize=20, textColor=MID_BLUE,
            fontName="Helvetica-Bold", spaceAfter=2, alignment=TA_CENTER
        ),
        "table_header": ParagraphStyle(
            "TableHeader", fontSize=9, textColor=WHITE,
            fontName="Helvetica-Bold", alignment=TA_CENTER
        ),
        "table_cell": ParagraphStyle(
            "TableCell", fontSize=9, textColor=DARK_GRAY,
            fontName="Helvetica", alignment=TA_CENTER
        ),
    }
    return styles


# ─────────────────────────────────────────────────────────────────
# HELPER: SECTION DIVIDER
# ─────────────────────────────────────────────────────────────────
def section_divider(styles):
    return [
        HRFlowable(width="100%", thickness=1.5, color=MID_BLUE, spaceAfter=6),
    ]


def section_title(text, styles):
    return [
        Paragraph(text, styles["section_header"]),
        HRFlowable(width="100%", thickness=0.5, color=LIGHT_BLUE, spaceAfter=8),
    ]


# ─────────────────────────────────────────────────────────────────
# COVER PAGE
# ─────────────────────────────────────────────────────────────────
def build_cover(styles, meta: dict) -> list:
    elements = []

    # Blue header block using a table for background
    cover_data = [[Paragraph("Marketing Campaign Intelligence Platform", styles["title"])]]
    cover_table = Table(cover_data, colWidths=[6.5 * inch])
    cover_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), DARK_BLUE),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [DARK_BLUE]),
        ("TOPPADDING", (0, 0), (-1, -1), 24),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 24),
        ("LEFTPADDING", (0, 0), (-1, -1), 16),
        ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ("BOX", (0, 0), (-1, -1), 0, DARK_BLUE),
    ]))
    elements.append(cover_table)
    elements.append(Spacer(1, 0.1 * inch))

    sub_data = [[Paragraph("Powered by Machine Learning | Customer Personality Analysis", styles["subtitle"])]]
    sub_table = Table(sub_data, colWidths=[6.5 * inch])
    sub_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), MID_BLUE),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 16),
        ("RIGHTPADDING", (0, 0), (-1, -1), 16),
    ]))
    elements.append(sub_table)
    elements.append(Spacer(1, 0.4 * inch))

    # Meta info card
    meta_rows = [
        ["Report Generated", meta.get("date", datetime.now().strftime("%B %d, %Y"))],
        ["Dataset Records", str(meta.get("total_records", "N/A"))],
        ["Features Used", str(meta.get("feature_count", "N/A"))],
        ["Best Model", meta.get("best_model", "N/A")],
        ["Best ROC-AUC", str(meta.get("best_auc", "N/A"))],
    ]
    meta_table = Table(meta_rows, colWidths=[2.5 * inch, 4 * inch])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),
        ("BACKGROUND", (1, 0), (1, -1), WHITE),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (0, -1), DARK_BLUE),
        ("TEXTCOLOR", (1, 0), (1, -1), DARK_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("GRID", (0, 0), (-1, -1), 0.5, LIGHT_BLUE),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [LIGHT_GRAY, WHITE]),
    ]))
    elements.append(meta_table)
    elements.append(Spacer(1, 0.3 * inch))

    # Disclaimer
    elements.append(Paragraph(
        "This report was automatically generated by the Marketing Campaign Intelligence Platform. "
        "All predictions are probabilistic estimates. Business decisions should combine these insights "
        "with domain expertise and additional context.",
        styles["small"]
    ))
    elements.append(PageBreak())
    return elements


# ─────────────────────────────────────────────────────────────────
# DATA CLEANING SECTION
# ─────────────────────────────────────────────────────────────────
def build_cleaning_section(styles, cleaning_report: dict) -> list:
    elements = []
    elements += section_title("1. Data Cleaning Summary", styles)

    rows = [
        ["Metric", "Value"],
        ["Original Shape (rows × cols)", f"{cleaning_report.get('original_shape', 'N/A')}"],
        ["Cleaned Shape (rows × cols)", f"{cleaning_report.get('cleaned_shape', 'N/A')}"],
        ["Duplicate Rows Removed", str(cleaning_report.get("duplicates_removed", 0))],
        ["Missing Values Imputed", str(cleaning_report.get("missing_values_imputed", 0))],
        ["Income Outliers Removed", str(cleaning_report.get("income_outliers_removed", 0))],
        ["Columns Dropped", ", ".join(cleaning_report.get("columns_dropped", [])) or "None"],
    ]

    t = Table(rows, colWidths=[3 * inch, 3.5 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
        ("GRID", (0, 0), (-1, -1), 0.5, LIGHT_BLUE),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 1), (-1, -1), DARK_GRAY),
        ("TEXTCOLOR", (0, 1), (0, -1), DARK_BLUE),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph(
        "Engineered features include: Age (from Year_Birth), Total_Spending, Total_Purchases, "
        "Total_Campaigns_Accepted, Children, Family_Size, and Customer_Tenure_Days. "
        "Marital Status and Education were simplified into binary/ordinal categories.",
        styles["body"]
    ))
    elements.append(Spacer(1, 0.3 * inch))
    return elements


# ─────────────────────────────────────────────────────────────────
# MODEL COMPARISON SECTION
# ─────────────────────────────────────────────────────────────────
def build_model_section(styles, metrics_df: pd.DataFrame) -> list:
    elements = []
    elements += section_title("2. Model Performance Comparison", styles)

    headers = list(metrics_df.columns)
    data_rows = [headers] + metrics_df.values.tolist()
    data_rows = [[str(v) for v in row] for row in data_rows]

    col_count = len(headers)
    col_w = 6.5 * inch / col_count
    col_widths = [col_w] * col_count

    t = Table(data_rows, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
        ("GRID", (0, 0), (-1, -1), 0.5, LIGHT_BLUE),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TEXTCOLOR", (0, 1), (-1, -1), DARK_GRAY),
        # Highlight best row (row 1 = top after sort)
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#D5F5E3")),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.15 * inch))
    elements.append(Paragraph(
        "★ Top row = best performing model (sorted by ROC-AUC). "
        "CV F1 Mean/Std = 5-fold cross-validated F1 score — a more reliable estimate than test-set alone.",
        styles["small"]
    ))
    elements.append(Spacer(1, 0.3 * inch))
    return elements


# ─────────────────────────────────────────────────────────────────
# FEATURE IMPORTANCE SECTION
# ─────────────────────────────────────────────────────────────────
def build_feature_importance_section(styles, importance_data: dict) -> list:
    elements = []
    elements += section_title("3. Feature Importance", styles)

    for model_name, imp_df in importance_data.items():
        elements.append(Paragraph(f"Model: {model_name}", styles["insight_title"]))
        top10 = imp_df.head(10)
        rows = [["Feature", "Importance Score"]]
        for _, row in top10.iterrows():
            rows.append([row["Feature"], f"{row['Importance']:.4f}"])

        t = Table(rows, colWidths=[4 * inch, 2.5 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), MID_BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
            ("GRID", (0, 0), (-1, -1), 0.5, LIGHT_BLUE),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TEXTCOLOR", (0, 1), (-1, -1), DARK_GRAY),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 0.2 * inch))

    return elements


# ─────────────────────────────────────────────────────────────────
# BUSINESS INSIGHTS SECTION
# ─────────────────────────────────────────────────────────────────
def build_insights_section(styles, insights: list) -> list:
    elements = []
    elements += section_title("4. Business Insights", styles)

    for insight in insights:
        card_data = [
            [Paragraph(insight["title"], styles["insight_title"])],
            [Paragraph(insight["value"], styles["insight_value"])],
            [Paragraph(insight["detail"], styles["body"])],
        ]
        card = Table(card_data, colWidths=[6.5 * inch])
        card.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BLUE),
            ("BACKGROUND", (0, 1), (-1, 1), WHITE),
            ("BACKGROUND", (0, 2), (-1, 2), LIGHT_GRAY),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("BOX", (0, 0), (-1, -1), 1, LIGHT_BLUE),
        ]))
        elements.append(KeepTogether([card, Spacer(1, 0.15 * inch)]))

    return elements


# ─────────────────────────────────────────────────────────────────
# PREDICTION SUMMARY SECTION
# ─────────────────────────────────────────────────────────────────
def build_prediction_section(styles, predictions_df: pd.DataFrame) -> list:
    elements = []
    elements += section_title("5. Prediction Segment Summary", styles)

    if "Segment" in predictions_df.columns:
        seg_counts = predictions_df["Segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]
        seg_counts["Percentage"] = (seg_counts["Count"] / len(predictions_df) * 100).round(2)

        rows = [["Segment", "Customer Count", "Percentage"]]
        for _, row in seg_counts.iterrows():
            rows.append([row["Segment"], str(row["Count"]), f"{row['Percentage']}%"])

        t = Table(rows, colWidths=[3 * inch, 2 * inch, 1.5 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), DARK_BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
            ("GRID", (0, 0), (-1, -1), 0.5, LIGHT_BLUE),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("TEXTCOLOR", (0, 1), (-1, -1), DARK_GRAY),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 0.15 * inch))
        elements.append(Paragraph(
            "Segments are based on predicted response probability: "
            "High Priority ≥ 70% | Medium Priority 40-70% | Low Priority < 40%.",
            styles["small"]
        ))

    elements.append(Spacer(1, 0.3 * inch))
    return elements


# ─────────────────────────────────────────────────────────────────
# POWER BI SECTION
# ─────────────────────────────────────────────────────────────────
def build_powerbi_section(styles) -> list:
    elements = []
    elements += section_title("6. Power BI Integration Guide", styles)

    steps = [
        ("Step 1: Export Predictions", "Download the predictions CSV from the platform. It contains all original features plus Predicted_Response, Response_Probability, and Segment columns."),
        ("Step 2: Load into Power BI", "Open Power BI Desktop → Get Data → Text/CSV → Select the predictions CSV file. Ensure data types are correctly inferred."),
        ("Step 3: Key Visuals to Build", "Segment distribution (Donut Chart) | Response Probability by Age Group (Bar Chart) | Income vs Spending scatter | Campaign Acceptance funnel | Segment-wise Spending Heatmap"),
        ("Step 4: Recommended DAX Measures", "Response Rate = DIVIDE(COUNTROWS(FILTER(Table, Table[Predicted_Response]=1)), COUNTROWS(Table))\nHigh Priority % = DIVIDE(COUNTROWS(FILTER(Table, Table[Segment]=\"High Priority\")), COUNTROWS(Table))"),
        ("Step 5: Refresh Strategy", "For live dashboards, schedule refreshes through Power BI Service after publishing. Connect the CSV output via OneDrive or SharePoint for auto-refresh."),
    ]

    for title, detail in steps:
        elements.append(Paragraph(title, styles["insight_title"]))
        elements.append(Paragraph(detail, styles["body"]))
        elements.append(Spacer(1, 0.1 * inch))

    return elements


# ─────────────────────────────────────────────────────────────────
# MAIN GENERATOR
# ─────────────────────────────────────────────────────────────────
def generate_pdf_report(
    cleaning_report: dict,
    metrics_df: pd.DataFrame,
    importance_data: dict,
    insights: list,
    predictions_df: pd.DataFrame,
    meta: dict,
) -> bytes:
    """
    Generate a complete PDF report and return as bytes.
    """
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="Marketing Campaign Intelligence Report",
        author="Marketing Campaign Intelligence Platform",
    )

    styles = get_styles()
    elements = []

    # Cover
    elements += build_cover(styles, meta)

    # Sections
    elements += build_cleaning_section(styles, cleaning_report)
    elements += build_model_section(styles, metrics_df)
    elements += build_feature_importance_section(styles, importance_data)
    elements += build_insights_section(styles, insights)
    elements += build_prediction_section(styles, predictions_df)
    elements += build_powerbi_section(styles)

    # Footer note
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(HRFlowable(width="100%", thickness=1, color=MID_BLUE))
    elements.append(Paragraph(
        f"Generated on {datetime.now().strftime('%B %d, %Y at %H:%M')} | "
        "Marketing Campaign Intelligence Platform | Confidential",
        ParagraphStyle("Footer", fontSize=8, textColor=MED_GRAY,
                       fontName="Helvetica", alignment=TA_CENTER, spaceBefore=4)
    ))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()
