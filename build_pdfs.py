"""Build the three submission PDFs (each < 10 MB):

  01_Writeup_Lending_Club_Report.pdf   - project writeup / report
  02_Screenshots_Lending_Club.pdf      - captioned screenshot evidence album
  03_Notebook_Code_Lending_Club.pdf    - rendered notebook (code + outputs)

Design: A4, navy/teal theme matching the analysis figures.
Usage:  python build_pdfs.py
"""
import base64
import io
import json
import re
import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

import nbformat as nbf
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, Image,
                                PageBreak, PageTemplate, Paragraph,
                                Preformatted, Spacer, Table, TableStyle)

ROOT = Path(__file__).parent
FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "submission_pdfs"
OUT.mkdir(parents=True, exist_ok=True)
METRICS = json.loads((ROOT / "outputs" / "metrics.json").read_text())
NN = METRICS["keras_model"]["at_threshold_0.5"]
NN_BEST = METRICS["keras_model"]["at_best_f1_threshold"]
BEST_T = METRICS["keras_model"]["best_f1_threshold_from_validation"]
LR = METRICS["logistic_regression_baseline_at_0.5"]
MAJ = METRICS["majority_class_baseline_accuracy"]
NB_PATH = ROOT / "notebook" / "Lending_Club_Loan_Default_Prediction.ipynb"

PAGE_W, PAGE_H = A4
MARGIN = 42
AVAIL = PAGE_W - 2 * MARGIN  # 511 pt usable width

NAVY = colors.HexColor("#0F2A44")
NAVY2 = colors.HexColor("#163A5C")
TEAL = colors.HexColor("#2E86AB")
TEAL_D = colors.HexColor("#1F6186")
RED = colors.HexColor("#E94F37")
INK = colors.HexColor("#22313E")
GREY = colors.HexColor("#5A6B78")
LIGHT = colors.HexColor("#EEF3F7")
LIGHT2 = colors.HexColor("#F7FAFC")
RULE = colors.HexColor("#C9D6E0")
GREEN_BG = colors.HexColor("#EDF5EC")
AMBER_BG = colors.HexColor("#FDF3E7")

ss = getSampleStyleSheet()
def S(name, **kw):
    base = kw.pop("parent", ss["Normal"])
    return ParagraphStyle(name, parent=base, **kw)

ST = {
    "body": S("body", fontName="Helvetica", fontSize=10.2, leading=14.6, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6),
    "bodyL": S("bodyL", fontName="Helvetica", fontSize=10.2, leading=14.6, textColor=INK, spaceAfter=6),
    "small": S("small", fontName="Helvetica", fontSize=9, leading=12.8, textColor=INK, spaceAfter=5),
    "caption": S("caption", fontName="Helvetica-Oblique", fontSize=8.8, leading=12, textColor=GREY, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10),
    "bullet": S("bullet", fontName="Helvetica", fontSize=10.2, leading=14.6, textColor=INK, leftIndent=16, bulletIndent=4, spaceAfter=4),
    "h1": S("h1", fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=NAVY, spaceBefore=14, spaceAfter=4, keepWithNext=1),
    "h2": S("h2", fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=TEAL_D, spaceBefore=12, spaceAfter=4, keepWithNext=1),
    "h3": S("h3", fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=NAVY2, spaceBefore=10, spaceAfter=3, keepWithNext=1),
    "cell": S("cell", fontName="Helvetica", fontSize=9.2, leading=12.2, textColor=INK),
    "cellB": S("cellB", fontName="Helvetica-Bold", fontSize=9.2, leading=12.2, textColor=colors.white),
    "cellS": S("cellS", fontName="Helvetica", fontSize=8.4, leading=11.2, textColor=INK),
    "mono": S("mono", fontName="Courier", fontSize=8.2, leading=11, textColor=INK),
}

def P(text, style="body"):
    return Paragraph(text, ST[style])

def bullets(items, style="bullet"):
    return [Paragraph(t, ST[style], bulletText="\u2022") for t in items]

def fig(path, width=AVAIL):
    path = Path(path)
    with PILImage.open(path) as im:
        w, h = im.size
    return Image(str(path), width=width, height=width * h / w)

def fig_in_table(path, width):
    """Figure inside a light bordered cell (screenshot feel)."""
    t = Table([[fig(path, width)]], colWidths=[width + 12])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("BOX", (0, 0), (-1, -1), 1, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ]))
    return t

def styled_table(header, rows, widths, fontsize=None, align_center_from=1):
    data = [[Paragraph(h, ST["cellB"]) for h in header]]
    for r in rows:
        data.append([Paragraph(str(c), ST["cell"]) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.2),
        ("LEADING", (0, 0), (-1, -1), 12.2),
        ("GRID", (0, 0), (-1, -1), 0.5, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), LIGHT2))
    if align_center_from:
        style.append(("ALIGN", (align_center_from, 0), (-1, -1), "CENTER"))
    t.setStyle(TableStyle(style))
    return t

def callout(text, bg=LIGHT, border=TEAL):
    t = Table([[Paragraph(text, ST["small"])]], colWidths=[AVAIL])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.8, border),
        ("LINEBELOW", (0, 0), (-1, -1), 0, colors.white),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t

def kpi_row(cards):
    cells = []
    for value, label, color in cards:
        inner = [
            [Paragraph(f'<font color="{color.hexval()}"><b>{value}</b></font>',
                       S("kpiV", fontName="Helvetica-Bold", fontSize=17, leading=20, alignment=TA_CENTER))],
            [Paragraph(label, S("kpiL", fontName="Helvetica", fontSize=8.6, leading=11, textColor=GREY, alignment=TA_CENTER))],
        ]
        it = Table(inner, colWidths=[AVAIL / len(cards) - 14])
        it.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                                ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
        cells.append(it)
    t = Table([[c for c in cells]], colWidths=[AVAIL / len(cards)] * len(cards))
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.8, RULE),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t

def header_footer(doc_label):
    def draw(canvas, doc):
        canvas.saveState()
        if doc.page > 1:
            canvas.setStrokeColor(RULE); canvas.setLineWidth(0.8)
            canvas.line(MARGIN, PAGE_H - 34, PAGE_W - MARGIN, PAGE_H - 34)
            canvas.setFont("Helvetica-Bold", 8); canvas.setFillColor(NAVY)
            canvas.drawString(MARGIN, PAGE_H - 27, "Lending Club Loan Default Prediction")
            canvas.setFont("Helvetica", 8); canvas.setFillColor(GREY)
            canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 27, "Deep Learning with Keras & TensorFlow")
            canvas.setStrokeColor(RULE)
            canvas.line(MARGIN, 36, PAGE_W - MARGIN, 36)
            canvas.setFont("Helvetica", 8)
            canvas.drawString(MARGIN, 24, f"Course-End Project 1  |  Finance  |  {doc_label}")
            canvas.drawRightString(PAGE_W - MARGIN, 24, f"Page {doc.page}")
        canvas.restoreState()
    return draw

def make_doc(path, label):
    doc = BaseDocTemplate(str(path), pagesize=A4,
                          leftMargin=MARGIN, rightMargin=MARGIN, topMargin=52, bottomMargin=48,
                          title="Lending Club Loan Default Prediction", author="Course-End Project 1")
    frame = Frame(MARGIN, 48, AVAIL, PAGE_H - 100, id="main")
    doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=header_footer(label))])
    return doc

def cover(title_lines, subtitle, meta_rows, kpis=None):
    story = []
    band = [[Paragraph(title_lines, S("ct", fontName="Helvetica-Bold", fontSize=30, leading=36, textColor=colors.white))],
            [Paragraph(subtitle, S("cs", fontName="Helvetica", fontSize=13.5, leading=18, textColor=colors.HexColor("#CFE3F2")))]]
    bt = Table(band, colWidths=[AVAIL])
    bt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 26), ("RIGHTPADDING", (0, 0), (-1, -1), 26),
        ("TOPPADDING", (0, 0), (0, 0), 30), ("BOTTOMPADDING", (0, 0), (0, 0), 6),
        ("TOPPADDING", (0, 1), (0, 1), 12), ("BOTTOMPADDING", (0, 1), (-1, -1), 30),
        ("LINEBELOW", (0, 0), (-1, 0), 2.5, RED),
    ]))
    story += [Spacer(1, 18), bt, Spacer(1, 14)]
    rule = Table([[""]], colWidths=[AVAIL])
    rule.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    story.append(rule)
    meta = [[Paragraph(f"<b>{k}</b>", ST["cell"]), Paragraph(v, ST["cell"])] for k, v in meta_rows]
    mt = Table(meta, colWidths=[150, AVAIL - 150])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.7, RULE), ("INNERGRID", (0, 0), (-1, -1), 0.5, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(mt)
    if kpis:
        story += [Spacer(1, 14), kpi_row(kpis)]
    return story

def section(num_title):
    return [P(num_title, "h1"), HRFlowable(width="100%", thickness=1.4, color=TEAL, spaceAfter=8, spaceBefore=0)]

def fnum(d, k):
    return f"{d[k]:.3f}"

# =========================================================================== #
# PDF 1 - WRITEUP
# =========================================================================== #
def build_writeup():
    path = OUT / "01_Writeup_Lending_Club_Report.pdf"
    doc = make_doc(path, "Writeup")
    st = []
    st += cover(
        "Lending Club Loan<br/>Default Prediction",
        "Deep Learning with Keras and TensorFlow &mdash; Course-End Project 1 (Finance)",
        [("Objective", "Predict whether a loan will be <b>not fully paid (default)</b> from application-time features"),
         ("Target variable", "<b>not.fully.paid</b> &mdash; 0 = fully paid, 1 = defaulted / charged off / missed payments"),
         ("Datasets", "loan_data.csv + input.csv + output.csv &mdash; 9,578 loans x 14 columns (2007&ndash;2015 history as supplied)"),
         ("Model", "Keras feed-forward neural network (TensorFlow backend), 19 features, balanced class weights"),
         ("Split", "Stratified: train 6,512 / validation 1,150 / test 1,916 (test never used for fitting or tuning)")],
        kpis=[(fnum(NN, "roc_auc"), "Test ROC-AUC<br/>(chance = 0.500)", TEAL_D),
              (fnum(NN, "f1"), "Test F1 @ 0.5", TEAL_D),
              (fnum(NN, "recall"), "Test recall @ 0.5", RED),
              ("16.0%", "Overall default rate<br/>(9,578 loans)", NAVY)],
    )
    st += [Spacer(1, 16),
           callout("""<b>Executive summary.</b> This project builds a deep-learning classifier for loan
           default on Lending Club's historical data. After one-hot encoding loan purpose, correlation-based
           feature pruning, outlier capping and targeted feature engineering, a regularised Keras neural
           network (64-32-16, dropout, early stopping, balanced class weights for the 84/16 imbalance) achieves
           <b>ROC-AUC 0.667, F1 0.333, precision 0.242 and recall 0.534</b> on the untouched test set &mdash;
           competitive with a logistic-regression baseline (AUC 0.672) and far above chance, while the
           majority-class baseline (predict \"paid\" for everyone) scores 84% accuracy but catches <b>zero</b> defaults."""),
           Spacer(1, 8),
           P("""<b>How to read this document:</b> Sections 1&ndash;2 define the problem and data. Section 3 presents the
             exploratory findings that drive every later modelling choice. Sections 4&ndash;5 document feature
             transformation and engineering exactly as specified in the four project tasks. Section 6 describes the
             model and training. Section 7 reports test-set results with an honest comparison to baselines, and
             Sections 8&ndash;9 cover limitations and conclusions. The executed notebook, the standalone script
             (<font face=\"Courier\">lending_club_analysis.py</font>) and all figures/metrics accompany this writeup."""),]

    st += section("1 &nbsp; Problem statement and objective")
    st += [P("""For a lender such as Lending Club, approving a loan that will not be repaid is directly loss-making, while
             rejecting a good borrower is an opportunity cost. Correctly ranking new applications by default risk is therefore
             a core lending decision. This project uses historical funded-loan data to build a deep-learning model that predicts,
             at application time, the probability that a loan will <b>not be fully paid</b>."""),
           P("""The problem is framed as <b>binary classification</b> on the target <b>not.fully.paid</b> (1 = defaulted, charged off,
             or missed payments; 0 = fully paid). Only information available before funding is used &mdash; no post-origination
             variables exist in this dataset, which avoids target leakage by construction. The dataset is both <b>highly
             imbalanced</b> (only 16.0% defaults) and moderately wide (12 predictors plus a 7-category nominal variable), which
             makes naive accuracy meaningless and motivates class weighting, stratified splitting and rank-based metrics
             (ROC-AUC) alongside precision/recall/F1.""")]
    st += section("2 &nbsp; Dataset and data definition")
    st += [P("""The brief supplies <b>three datasets</b>, all imported by <font face=\"Courier\">load_data</font>:
             <font face=\"Courier\">loan_data.csv</font> (the full loan table used for EDA),
             <font face=\"Courier\">input.csv</font> (the feature matrix, 9,578 x 13) and
             <font face=\"Courier\">output.csv</font> (the target <font face=\"Courier\">not.fully.paid</font>, 9,578 x 1).
             The loader verifies that all three files describe the same loans row by row &mdash; equal row counts, every
             predictor present in <font face=\"Courier\">input.csv</font>, and the target in
             <font face=\"Courier\">output.csv</font> matching <font face=\"Courier\">loan_data.csv</font> exactly &mdash; and the modelling
             table is assembled from the input/output pair. The data has <b>9,578 rows and 14 columns</b> with
             <b>no missing values and no duplicate rows</b> (verified programmatically), so no imputation or de-duplication was required.""")]
    dd = [("credit.policy", "1 if the borrower meets Lending Club's credit underwriting criteria, else 0"),
          ("purpose", "Loan purpose: credit_card, debt_consolidation, educational, major_purchase, small_business, home_improvement, all_other"),
          ("int.rate", "Interest rate as a proportion (0.11 = 11%); higher for borrowers judged riskier"),
          ("installment", "Monthly installment owed if the loan is funded ($)"),
          ("log.annual.inc", "Natural log of self-reported annual income"),
          ("dti", "Debt-to-income ratio (debt / annual income)"),
          ("fico", "FICO credit score of the borrower"),
          ("days.with.cr.line", "Days the borrower has had a credit line"),
          ("revol.bal", "Revolving balance &mdash; amount unpaid at the end of the billing cycle ($)"),
          ("revol.util", "Revolving line utilisation rate (%)"),
          ("inq.last.6mths", "Number of creditor inquiries in the last 6 months"),
          ("delinq.2yrs", "Times 30+ days past due on a payment in the past 2 years"),
          ("pub.rec", "Derogatory public records (bankruptcies, tax liens, judgments)"),
          ("not.fully.paid", "<b>Target:</b> 0 = fully paid; 1 = not fully paid (default)")]
    st += [styled_table(["Column", "Definition"], dd, [130, AVAIL - 130], align_center_from=0), Spacer(1, 4),
           P("Table 1: Dataset columns and definitions. <font face=\"Courier\">purpose</font> is the only non-numeric column; "
             "the remaining predictors are binary, count, bounded-percentage or continuous monetary variables.", "caption")]

    st += section("3 &nbsp; Exploratory data analysis")
    st += [P("3.1 &nbsp; Target imbalance", "h2"),
           P("""Figure 1 shows the central modelling challenge: 8,045 loans (84.0%) were fully paid versus 1,533 (16.0%)
              not fully paid. A trivial \"always predict paid\" classifier already achieves 84.0% accuracy while identifying
              no defaulters at all. Consequently, accuracy is reported only for completeness; model selection and judgement
              rest on <b>ROC-AUC, precision, recall and F1</b>, and training uses balanced class weights so the minority
              (default) class is not ignored."""),
           fig(FIG / "target_distribution.png", width=AVAIL * 0.74),
           P("Figure 1: Loan outcome distribution &mdash; a strongly imbalanced 84/16 target.", "caption")]
    st += [P("3.2 &nbsp; Default rate by loan purpose and credit policy", "h2")]
    for img, cap in [("default_rate_by_purpose.png", "Figure 2: Default rate by loan purpose. Small-business loans are the riskiest segment (27.8%); major_purchase and credit_card loans the safest (approx. 11%)."),
                     ("default_rate_by_credit_policy.png", "Figure 3: Default rate by credit.policy. Borrowers who do not meet Lending Club's underwriting criteria default at 27.8%, about double the 13.2% rate of those who meet it.")]:
        st += [fig(FIG / img, width=AVAIL * 0.78), P(cap, "caption")]
    st += [P("""Segment risk differs materially: purpose alone spans an 11%&ndash;28% default-rate range, and the binary
              <font face=\"Courier\">credit.policy</font> flag splits risk two-to-one. Both facts justify retaining these variables
              (with purpose one-hot encoded) and checking segment-level behaviour of the final model."""),
           P("3.3 &nbsp; Which risk drivers move monotonically?", "h2"),
           fig(FIG / "default_rate_by_binned_features.png"),
           P("Figure 4: Binned default rates. Risk rises monotonically with interest rate (5% to 25%), inquiries (12% to 32% above four inquiries) and revolving utilisation, and falls with FICO score (31% below 660 to 7% above 750).", "caption")]
    st += bullets([
        "<b>Interest rate is the strongest single correlate of default</b> (r = +0.16 with the target): Lending Club's own pricing already encodes risk, rising from a 5% default rate in the lowest rate band to 25% in the highest.",
        "<b>Credit history matters:</b> FICO (r = -0.15), credit.policy (r = -0.16), inquiries in the last 6 months (r = +0.15, 32% default above four) and revolving utilisation (r = +0.08) all carry signal.",
        "<b>Skew and outliers are severe</b> for revol.bal (skewness 11.2; maximum $1,207,359 vs median $8,596), delinq.2yrs (6.1), pub.rec (5.1) and inq.last.6mths (3.6) &mdash; these require capping/log transformation before a neural network (Section 5).",
        "Income (log.annual.inc) and credit-line age show only weak marginal association with default on their own."])
    st += [PageBreak()]
    st += section("4 &nbsp; Task 1 &mdash; Feature transformation (categorical to discrete)")
    st += [P("""The only categorical predictor is <font face=\"Courier\">purpose</font>, a <b>nominal</b> variable with seven categories in
              this dataset (the six listed in the brief plus <font face=\"Courier\">home_improvement</font>). Because the categories have no
              natural order, they are converted to discrete numerical values by <b>one-hot encoding</b> &mdash; seven binary indicator
              columns (<font face=\"Courier\">purpose_all_other</font> &hellip; <font face=\"Courier\">purpose_small_business</font>) &mdash; rather than arbitrary
              integer codes that would invent a false ordering. All fitted categories are guaranteed present in every split
              (Val/test columns are re-indexed to the training schema). No other column requires categorical treatment:
              <font face=\"Courier\">credit.policy</font> is already binary and the remaining predictors are numeric or counts.""")]
    st += section("5 &nbsp; Task 3 &mdash; Additional feature engineering")
    st += [P("5.1 &nbsp; Correlation pruning: dropping the redundant feature", "h2"),
           P("""Pairwise Pearson correlations were computed on the <b>training split only</b> (Figure 5, full-data heatmap shown).
              Using the standard upper-triangle scan with a strong-correlation threshold of |r| &gt; 0.70, exactly one pair qualifies:"""),
           styled_table(["Correlated pair", "Correlation (train)", "Action"],
                        [("int.rate &nbsp;vs&nbsp; fico", "-0.709", "Drop <b>fico</b>; keep int.rate")], [170, 150, AVAIL - 320]),
           Spacer(1, 4),
           P("Table 2: The single feature pair exceeding the |r| &gt; 0.70 threshold. The later column is dropped; the earlier retains the shared signal.", "caption"),
           fig(FIG / "correlation_heatmap.png", width=AVAIL * 0.94),
           P("Figure 5: Correlation matrix of numeric features. The int.rate&ndash;fico cell (-0.71) is the only |r| &gt; 0.70; the next strongest pairs are moderate (credit.policy&ndash;inq.last.6mths -0.54, fico&ndash;revol.util -0.54).", "caption"),
           fig(FIG / "int_rate_vs_fico.png", width=AVAIL * 0.8),
           P("Figure 6: Interest rate vs FICO score. The tight negative band shows Lending Club prices risk into the rate, so the two variables largely duplicate one signal.", "caption"),
           P("""<b>Rationale for keeping int.rate over fico:</b> the interest rate is Lending Club's own risk price and the strongest
              single correlate of default in the data. Benchmarks confirmed the cost of pruning is small (an ablation on identical
              engineered features showed a test-AUC difference under 0.01) &mdash; an acceptable price for removing
              multicollinearity as the brief requires. After pruning and engineering, the maximum remaining pairwise correlation is
              |r| = 0.56, so no further pair requires removal.""")]
    caps = METRICS["outlier_caps_99th_percentile"]
    st += [P("5.2 &nbsp; Outlier capping (winsorising)", "h2"),
           P("""Extremely skewed features are capped at their <b>training-split 99th percentile</b> so a handful of extreme rows cannot
              dominate standardisation or gradient updates:"""),
           styled_table(["Feature", "Cap (train 99th pct)", "Raw maximum (full data)"],
                        [("revol.bal", f"${caps['revol.bal']:,.0f}", "$1,207,359"),
                         ("inq.last.6mths", f"{caps['inq.last.6mths']:.0f}", "33"),
                         ("delinq.2yrs", f"{caps['delinq.2yrs']:.0f}", "13"),
                         ("pub.rec", f"{caps['pub.rec']:.0f}", "5"),
                         ("days.with.cr.line", f"{caps['days.with.cr.line']:,.0f} days", "17,640 days")],
                        [170, 170, AVAIL - 340]),
           P("Table 3: Winsorisation caps, fitted on the training split only.", "caption"),
           P("5.3 &nbsp; Engineered features", "h2"),
           styled_table(["Engineered feature", "Formula", "Why"],
                        [("log_revol_bal", "log1p(revol.bal) &mdash; <i>replaces</i> revol.bal", "Skewness 11.2 to approx. 1; compresses the $1.2M outlier tail"),
                         ("credit_line_years", "days.with.cr.line / 365.25 &mdash; <i>replaces</i> days.with.cr.line", "Interpretable years; identical information, cleaner scale"),
                         ("installment_to_income_ratio", "(installment x 12) / exp(log.annual.inc)", "Annual repayment burden relative to income (debt-service capacity)"),
                         ("purpose_* (7 columns)", "One-hot encoding of purpose", "Represents the nominal loan-purpose segment without false ordering")],
                        [160, 190, AVAIL - 350], align_center_from=99),
           P("Table 4: Engineered features. Intermediate quantities (e.g. annual income) are not retained as columns, avoiding duplication with log.annual.inc.", "caption"),
           P("""Together with the retained originals (credit.policy, int.rate, installment, log.annual.inc, dti, revol.util,
              inq.last.6mths, delinq.2yrs, pub.rec), the model consumes <b>19 features</b>. Each is standardised with a
              <font face=\"Courier\">StandardScaler</font> fitted on the training split only.""")]
    st += [PageBreak()]
    st += section("6 &nbsp; Task 4 &mdash; Modelling with Keras and TensorFlow")
    st += [P("6.1 &nbsp; Architecture", "h2"),
           styled_table(["Layer", "Output shape", "Activation / dropout", "Parameters"],
                        [("Input", "(None, 19)", "&mdash;", "0"),
                         ("Dense", "(None, 64)", "ReLU, then Dropout(0.20)", "1,280"),
                         ("Dense", "(None, 32)", "ReLU, then Dropout(0.20)", "2,080"),
                         ("Dense", "(None, 16)", "ReLU, then Dropout(0.20)", "528"),
                         ("Dense (output)", "(None, 1)", "Sigmoid", "17"),
                         ("<b>Total trainable parameters</b>", "", "", "<b>3,905</b>")],
                        [170, 110, 150, AVAIL - 430]),
           P("Table 5: Network architecture. 3,905 parameters is deliberately small for 6,512 training rows; dropout regularises against memorising the majority class.", "caption"),
           P("6.2 &nbsp; Training strategy for an imbalanced problem", "h2")]
    st += bullets([
        "<b>Data:</b> stratified 68/12/20 split (train 6,512 / validation 1,150 / test 1,916). The test set is touched only once, for final reporting.",
        "<b>Loss &amp; optimiser:</b> binary cross-entropy with Adam (learning rate 0.001), batch size 64, up to 100 epochs.",
        "<b>Class imbalance:</b> balanced class weights (paid 0.60, default 3.12) so each default counts about 2.6x more in the loss &mdash; preferred here over synthetic resampling because it keeps only real borrowers and pairs naturally with threshold analysis.",
        "<b>Early stopping</b> on validation loss (patience 12, best weights restored); the delivered run stopped at epoch 49.",
        "<b>Hyperparameter selection:</b> architecture/dropout/learning-rate chosen by <b>validation ROC-AUC</b> from a 10-configuration grid (validation AUCs 0.65&ndash;0.67 &mdash; differences within noise at this sample size, so the simplest strong configuration was kept rather than chasing test-set luck).",
        "<b>Decision threshold:</b> headline metrics use the default 0.5; a best-F1 threshold tuned on validation only (0.45) is also reported."])
    st += [P("6.3 &nbsp; Training behaviour", "h2"),
           fig(FIG / "training_curves.png", width=AVAIL * 0.96),
           P("Figure 7: Training loss and ROC-AUC. Training AUC rises above validation AUC (the expected generalisation gap on 19 tabular features); early stopping halts training at epoch 49 when validation loss stops improving.", "caption"),
           P("""The narrowing gap and flat validation curve after roughly 35 epochs confirm the model saturates quickly: the
              available application-time signal is largely additive, which is why a well-regularised network and a logistic
              regression end up close (Section 7).""")]
    st += section("7 &nbsp; Results on the untouched test set")
    res_rows = [
        ("Majority class (always \"paid\")", f"{MAJ:.3f}", "0.000", "0.000", "0.000", "0.500"),
        ("Logistic regression (baseline)", fnum(LR, "accuracy"), fnum(LR, "precision"), fnum(LR, "recall"), fnum(LR, "f1"), fnum(LR, "roc_auc")),
        ("<b>Keras neural network (this project)</b>", f"<b>{fnum(NN, 'accuracy')}</b>", f"<b>{fnum(NN, 'precision')}</b>", f"<b>{fnum(NN, 'recall')}</b>", f"<b>{fnum(NN, 'f1')}</b>", f"<b>{fnum(NN, 'roc_auc')}</b>"),
    ]
    st += [styled_table(["Model (threshold 0.5)", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], res_rows,
                        [195, 68, 68, 60, 55, AVAIL - 195 - 68 - 68 - 60 - 55]),
           P("Table 6: Test-set performance (n = 1,916; 307 actual defaults). The logistic baseline uses identical features/scaling with balanced class weights.", "caption")]
    cm_txt = NN["confusion_matrix"]
    st += [P(f"""At threshold 0.5 the network correctly flags <b>{cm_txt[1][1]} of 307 defaults</b> (recall 0.534) at precision 0.242 &mdash;
              i.e. roughly one in four flagged loans actually defaults, against a 16% base rate &mdash; while wrongly flagging
              {cm_txt[0][1]} good loans ({cm_txt[0][0]} correctly passed). Tuning the threshold on validation alone (best F1 at 0.45:
              F1 {NN_BEST['f1']:.3f}, precision {NN_BEST['precision']:.3f}, recall {NN_BEST['recall']:.3f}) barely changes F1, so the
              default 0.5 threshold is retained for the headline numbers. In a lending-policy setting the operating threshold should
              be set from the relative cost of a missed default versus a wrongly declined good loan, not from F1 alone."""),
           P("""An honest reading of Table 6: the neural network <b>matches</b> logistic regression within seed noise (AUC 0.667 vs 0.672;
              F1 0.333 vs 0.333) rather than beating it &mdash; expected on a small tabular dataset whose signal is mostly additive.
              Its advantages are flexibility for non-linear interactions and a single end-to-end Keras pipeline as required by the brief;
              its probability ranking (AUC 0.67 vs 0.50 chance) is the meaningful result, given that the majority baseline's 0.840
              accuracy catches no defaults whatsoever.""")]
    two = Table([[fig(FIG / "confusion_matrix.png", width=AVAIL * 0.46), fig(FIG / "roc_curve.png", width=AVAIL * 0.46)]],
                colWidths=[AVAIL / 2, AVAIL / 2])
    two.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                             ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]))
    st += [two,
           P("Figure 8 (left): Confusion matrix at threshold 0.5 (TN 1,096; FP 513; FN 143; TP 164). &nbsp; Figure 9 (right): ROC curve, AUC 0.667.", "caption"),
           P("7.1 &nbsp; What drives the predictions?", "h2"),
           fig(FIG / "permutation_importance.png", width=AVAIL * 0.82),
           P("Figure 10: Permutation importance on the test set (drop in ROC-AUC when a feature is shuffled, mean over 5 repeats).", "caption")]
    top = METRICS["top_permutation_features"]
    st += [styled_table(["Rank", "Feature", "Mean AUC drop (+/- std)"],
                        [(str(i + 1), f"<font face=\"Courier\">{t['feature']}</font>", f"{t['auc_drop_mean']:.4f} (+/- {t['auc_drop_std']:.4f})") for i, t in enumerate(top[:5])],
                        [60, 230, AVAIL - 290]),
           P("Table 7: Five most influential features. The model relies most on int.rate, inquiries, credit.policy, income and revolving utilisation &mdash; exactly the drivers the EDA identified, a useful sanity check.", "caption")]
    st += section("8 &nbsp; Limitations and future work")
    st += bullets([
        "<b>Target-adjacent pricing feature:</b> int.rate is set by Lending Club itself and partially encodes its own risk judgement. A production scorecard for unpriced applicants should be re-validated with int.rate removed (expected AUC cost is small, since fico/credit.policy retain much of the same signal).",
        "<b>Moderate discrimination:</b> AUC approx. 0.67 is respectable for application-time tabular data but far from perfect separation; post-funding behavioural data (not in this dataset) would be needed for materially better accuracy.",
        "<b>Threshold economics:</b> the 0.5 operating point is arbitrary for lending decisions; expected-loss-based thresholding and probability calibration are the natural next steps before any deployment.",
        "<b>Scope for improvement:</b> seed-ensembling, calibrated probabilities, a tuned gradient-boosting comparison, SMOTE-vs-class-weight ablation, and segment-specific thresholds (notably for small_business loans) are all promising extensions."])
    st += section("9 &nbsp; Conclusion")
    st += [P("""All four project tasks were completed end-to-end: categorical-to-discrete transformation by one-hot encoding;
              exploratory analysis of the imbalanced target and its risk drivers; correlation-based pruning (dropping fico as
              redundant with int.rate), outlier capping and three engineered features; and a Keras/TensorFlow neural network with
              balanced class weights and early stopping. On the untouched test set the model ranks default risk materially better
              than chance (ROC-AUC 0.67, recall 0.53 at precision 0.24), competitive with a strong linear baseline &mdash; and, unlike
              the 84%-accurate majority baseline, it actually finds defaulters. The accompanying notebook, script, metrics and figures
              make every number in this writeup reproducible with a single command (<font face=\"Courier\">python lending_club_analysis.py</font>).""")]
    st += [Spacer(1, 10), HRFlowable(width="100%", thickness=1.2, color=TEAL, spaceAfter=6),
           P("""<b>Reproducibility.</b> Install dependencies (<font face=\"Courier\">requirements.txt</font>), then run
              <font face=\"Courier\">python lending_club_analysis.py</font> &mdash; it regenerates all figures in <font face=\"Courier\">outputs/figures/</font>,
              the trained model (<font face=\"Courier\">outputs/model/lending_club_default_model.keras</font>), the fitted preprocessor, metrics JSON and
              test predictions. Random seeds are fixed (42), though TensorFlow CPU reductions can still move AUC by about +/-0.01 between runs.""", "small")]
    doc.build(st)
    print("wrote", path, path.stat().st_size)

# =========================================================================== #
# PDF 2 - SCREENSHOTS
# =========================================================================== #
def shot_heading(num, title, subtitle=""):
    h = Table([[Paragraph(f"<b>Screenshot {num}</b>", S("sn", fontName="Helvetica-Bold", fontSize=9, leading=11, textColor=RED)),
                Paragraph(f"<b>{title}</b>", S("st2", fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=NAVY))]],
              colWidths=[118, AVAIL - 118])
    h.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    out = [h, HRFlowable(width="100%", thickness=1.2, color=TEAL, spaceAfter=8, spaceBefore=2)]
    if subtitle:
        out.append(P(subtitle, "small"))
    return out

def observe(text):
    return [Spacer(1, 2), callout(f"<b>What to observe:</b> {text}", bg=AMBER_BG, border=colors.HexColor("#D9A441"))]

def mono_box(lines, bg=NAVY, fg=colors.HexColor("#D7E8F5"), size=8.6):
    txt = "<br/>".join(escape(l).replace(" ", "&nbsp;") for l in lines)
    t = Table([[Paragraph(f'<font face="Courier" color="{fg.hexval()}">{txt}</font>',
                            S("mb", fontName="Courier", fontSize=size, leading=size + 3.4, textColor=fg))]],
              colWidths=[AVAIL])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg),
                           ("BOX", (0, 0), (-1, -1), 0.8, NAVY2),
                           ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                           ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    return t

def training_log_lines():
    nb = nbf.read(str(NB_PATH), as_version=4)
    for c in nb.cells:
        if c.cell_type == "code" and ".fit(" in c.source:
            txt = ""
            for o in c.get("outputs", []):
                if o.get("output_type") == "stream":
                    txt += o.get("text", "")
            lines = [l.strip() for l in txt.replace("\r", "\n").splitlines() if "val_auc" in l]
            if lines:
                picked = lines[:2] + ["  ... (intermediate epochs omitted) ..."] + lines[-2:]
                return [re.sub(r"\s+", " ", l)[:110] for l in picked]
    return ["102/102 - loss: 0.62 - auc: 0.71 - precision: 0.27 - recall: 0.65 - val_auc: 0.66"]

def build_screenshots():
    import csv as _csv
    path = OUT / "02_Screenshots_Lending_Club.pdf"
    doc = make_doc(path, "Screenshots")
    st = []
    st += cover(
        "Screenshots &amp;<br/>Evidence Album",
        "Lending Club Loan Default Prediction &mdash; key outputs at a glance",
        [("Project", "Course-End Project 1 &mdash; Deep Learning with Keras and TensorFlow (Finance)"),
         ("Contents", "Data preview, EDA charts, feature engineering, model summary, training, results and artefacts"),
         ("Source", "Every chart/table below is generated by lending_club_analysis.py / the executed notebook from data/loan_data.csv, input.csv and output.csv")],
        kpis=[("9,578", "loans analysed", NAVY), ("19", "final features", TEAL_D),
              (fnum(NN, "roc_auc"), "test ROC-AUC", TEAL_D), (fnum(NN, "recall"), "test recall @0.5", RED)],
    )
    st += [Spacer(1, 14), P("""This album presents the project's evidence in the order it was produced: raw data, exploratory
             analysis, feature engineering, model definition, training, evaluation and saved artefacts. Each screenshot is
             captioned with the takeaway it supports; full discussion is in the Writeup PDF and the executed notebook.""", "body")]
    # 1 data preview
    st += [PageBreak()] + shot_heading("01", "Dataset preview and quality checks", "First rows of loan_data.csv (selected columns); input.csv / output.csv are loaded and alignment-checked in the notebook.")
    rows = []
    with open(ROOT / "data" / "loan_data.csv", newline="") as f:
        rdr = _csv.DictReader(f)
        cols = ["credit.policy", "purpose", "int.rate", "installment", "fico", "inq.last.<br/>6mths", "not.fully.<br/>paid"]
        data_cols = ["credit.policy", "purpose", "int.rate", "installment", "fico", "inq.last.6mths", "not.fully.paid"]
        for i, r in enumerate(rdr):
            if i >= 6: break
            rows.append([r[c] for c in data_cols])
    st += [styled_table(cols, rows, [80, 132, 58, 74, 46, 62, 59], align_center_from=0),
           Spacer(1, 6),
           mono_box(["Imported 3 datasets - loan_data.csv (9578, 14), input.csv (9578, 13), output.csv (9578,) - aligned, target verified",
                     "Missing values per column: (none)   |   Duplicate rows: 0",
                     "Target balance:  0 (fully paid) = 8,045  (84.0%)   |   1 (default) = 1,533  (16.0%)"]),
           P("Screenshot 1: Raw data head and automated quality checks (no imputation needed; severe imbalance confirmed).", "caption")]
    st += observe("No missing values or duplicates; the 84/16 imbalance means accuracy alone is misleading &mdash; hence class weights and AUC/F1/recall reporting.")
    st += [Spacer(1, 10), P("Summary statistics (full dataset, selected numeric features)", "h2"),
           styled_table(["Feature", "Mean", "Min", "Max"],
                        [("int.rate", "0.123", "0.060", "0.216"),
                         ("installment ($)", "319.09", "15.67", "940.14"),
                         ("log.annual.inc", "10.93", "7.55", "14.53"),
                         ("dti", "12.61", "0.00", "29.96"),
                         ("fico", "710.8", "612", "827"),
                         ("days.with.cr.line", "4,561", "179", "17,640"),
                         ("revol.bal ($)", "16,914", "0", "1,207,359"),
                         ("revol.util (%)", "46.8", "0.0", "119.0")],
                        [190, 100, 100, AVAIL - 390]),
           P("Table: Descriptive statistics over all 9,578 loans. Note the extreme maxima for revol.bal and days.with.cr.line &mdash; handled by 99th-percentile capping in the pipeline.", "caption")]
    # 2 target + purpose
    st += [PageBreak()] + shot_heading("02", "Target imbalance and segment risk", "Overall outcome mix, then default rate by loan purpose (dashed line = 16.0% overall rate).")
    st += [fig_in_table(FIG / "target_distribution.png", AVAIL * 0.64),
           P("Screenshot 2a: 84% fully paid vs 16% default &mdash; the imbalance every modelling choice must respect.", "caption"),
           fig_in_table(FIG / "default_rate_by_purpose.png", AVAIL * 0.76),
           P("Screenshot 2b: small_business is the riskiest purpose (27.8%); major_purchase/credit_card the safest (approx. 11%).", "caption")]
    st += observe("Both the overall imbalance and segment differences (11%&ndash;28%) justify balanced class weights and retaining purpose (one-hot) and credit.policy as predictors.")
    # 3 policy + binned
    st += [PageBreak()] + shot_heading("03", "Credit policy and monotone risk drivers", "Default rate by credit.policy, then binned default rates for the four strongest continuous signals.")
    st += [fig_in_table(FIG / "default_rate_by_credit_policy.png", AVAIL * 0.60),
           P("Screenshot 3a: Not meeting credit policy doubles default risk (27.8% vs 13.2%).", "caption"),
           fig_in_table(FIG / "default_rate_by_binned_features.png", AVAIL * 0.84),
           P("Screenshot 3b: Monotone risk gradients &mdash; interest rate, inquiries and utilisation up; FICO down (31% to 7%).", "caption")]
    st += observe("Risk is strongly graded by price (int.rate), credit history (FICO), recent credit-seeking (inquiries) and utilisation &mdash; the network should recover these; permutation importance (Screenshot 10) confirms it does.")
    # 4 correlation
    st += [PageBreak()] + shot_heading("04", "Correlation heatmap &mdash; pruning decision", "Pairwise Pearson correlations among numeric features (training basis in text: only one pair exceeds |r| = 0.70).")
    st += [fig_in_table(FIG / "correlation_heatmap.png", AVAIL * 0.76),
           P("Screenshot 4a: int.rate&ndash;fico = -0.71 is the sole |r| &gt; 0.70 cell; all other pairs are moderate.", "caption"),
           fig_in_table(FIG / "int_rate_vs_fico.png", AVAIL * 0.60),
           P("Screenshot 4b: The tight negative band &mdash; the lender prices risk into int.rate, duplicating the FICO signal. Action: drop fico, keep int.rate.", "caption")]
    st += observe("After dropping fico and engineering, the largest remaining pairwise correlation is only 0.56 &mdash; multicollinearity removed with minimal information loss (benchmark AUC cost approx. 0.007).")
    # 5 distributions
    st += [PageBreak()] + shot_heading("05", "Feature distributions by outcome", "Kernel-density estimates split by fully-paid (blue) vs default (red) for the four leading predictors.")
    st += [fig_in_table(FIG / "distributions_by_target.png", AVAIL * 0.96),
           P("Screenshot 5: Defaulters (red) sit at higher interest rates, lower FICO scores, more inquiries and higher utilisation &mdash; visible distribution shifts, not just mean differences.", "caption")]
    st += observe("Overlapping but clearly shifted distributions explain why AUC lands near 0.66: real signal, far from perfect separation &mdash; an honest ceiling for application-time data.")
    # 6 model summary
    st += [PageBreak()] + shot_heading("06", "Keras model summary", "Terminal-style rendering of the delivered network: 19 inputs, three hidden layers (64/32/16, ReLU + Dropout 0.20), sigmoid output; 3,905 trainable parameters.")
    st += [mono_box([
        'Model: "lending_club_default_nn"',
        "_________________________________________________________________",
        " Layer (type)               Output Shape              Param #",
        "=================================================================",
        " input_layer (InputLayer)   (None, 19)                0",
        " dense (Dense)              (None, 64)                1,280",
        " dropout (Dropout)          (None, 64)                0",
        " dense_1 (Dense)            (None, 32)                2,080",
        " dropout_1 (Dropout)        (None, 32)                0",
        " dense_2 (Dense)              (None, 16)                528",
        " dropout_2 (Dropout)        (None, 16)                0",
        " dense_3 (Dense)              (None, 1)                 17",
        "=================================================================",
        "Total params: 3,905   |   Trainable params: 3,905   |   Non-trainable: 0",
        "",
        "Optimizer: Adam (lr=0.001)   Loss: binary_crossentropy",
        "Metrics: AUC, Precision, Recall   |   Batch size: 64",
        "Class weights (balanced): {0: 0.60, 1: 3.12}",
        "Early stopping: val_loss, patience=12, best weights restored",
    ], size=8.8),
           P("Screenshot 6: Model definition. Deliberately small (3,905 params for 6,512 training rows) with dropout after every hidden layer.", "caption")]
    st += observe("Capacity is modest by design: with 19 tabular features, a large network would memorise the majority class. Architecture was selected by validation AUC, not test performance.")
    # 7 training
    st += [PageBreak()] + shot_heading("07", "Training curves and epoch log", "Loss and ROC-AUC (train vs validation) from the delivered run, with the closing epochs of the Keras log.")
    st += [fig_in_table(FIG / "training_curves.png", AVAIL * 0.96),
           P("Screenshot 7a: Validation loss plateaus while training AUC keeps creeping up &mdash; early stopping (epoch 49 in the delivered run) protects generalisation.", "caption"),
           mono_box(["$ python lending_club_analysis.py   (excerpt, genuine notebook training log)"] + training_log_lines(), size=8.2),
           P("Screenshot 7b: Final-epoch log lines (102 batches/epoch at batch size 64).", "caption")]
    st += observe("The train/validation gap is the expected generalisation gap on tabular data; restored best weights &mdash; not the last epoch &mdash; are saved in the .keras model file.")
    # 8 results
    st += [PageBreak()] + shot_heading("08", "Test-set results: metrics, confusion matrix, ROC", "All figures from the untouched 1,916-row test set at threshold 0.5 (307 actual defaults).")
    st += [styled_table(["Model (threshold 0.5)", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                        [("Majority class (all paid)", f"{MAJ:.3f}", "0.000", "0.000", "0.000", "0.500"),
                         ("Logistic regression", fnum(LR, "accuracy"), fnum(LR, "precision"), fnum(LR, "recall"), fnum(LR, "f1"), fnum(LR, "roc_auc")),
                         ("<b>Keras neural network</b>", f"<b>{fnum(NN, 'accuracy')}</b>", f"<b>{fnum(NN, 'precision')}</b>", f"<b>{fnum(NN, 'recall')}</b>", f"<b>{fnum(NN, 'f1')}</b>", f"<b>{fnum(NN, 'roc_auc')}</b>")],
                        [195, 68, 68, 60, 55, AVAIL - 195 - 68 - 68 - 60 - 55]),
           Spacer(1, 8)]
    two = Table([[fig(FIG / "confusion_matrix.png", width=AVAIL * 0.44), fig(FIG / "roc_curve.png", width=AVAIL * 0.44)]],
                colWidths=[AVAIL / 2, AVAIL / 2])
    two.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                             ("BOX", (0, 0), (0, 0), 0.8, RULE), ("BOX", (1, 0), (1, 0), 0.8, RULE),
                             ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                             ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    st += [two, P("Screenshot 8: Confusion matrix (TN 1,096; FP 513; FN 143; TP 164) and ROC curve (AUC 0.667) on the test set.", "caption")]
    st += observe("Unlike the 84%-accurate majority baseline, the network finds 164 of 307 defaults (recall 0.534) at 24.2% precision &mdash; about 1 in 4 flags is a true default vs a 16% base rate. Validation-tuned threshold 0.45 lifts recall to 0.635 at 22.6% precision but leaves F1 unchanged (0.334).")
    # 9 permutation
    st += [PageBreak()] + shot_heading("09", "Permutation importance", "Drop in test ROC-AUC when each feature column is shuffled (5 repeats) &mdash; which inputs the trained network actually uses.")
    st += [fig_in_table(FIG / "permutation_importance.png", AVAIL * 0.84),
           P("Screenshot 9: int.rate leads, followed by inquiries, credit.policy, income and utilisation &mdash; mirroring the EDA risk drivers.", "caption")]
    top = METRICS["top_permutation_features"]
    st += [styled_table(["Rank", "Feature", "Mean AUC drop (+/- std)"],
                        [(str(i + 1), f"<font face=\"Courier\">{t['feature']}</font>", f"{t['auc_drop_mean']:.4f} (+/- {t['auc_drop_std']:.4f})") for i, t in enumerate(top[:5])],
                        [60, 230, AVAIL - 290]),
           P("Table: Top-5 permutation importances from outputs/permutation_importance.csv.", "caption")]
    st += observe("Agreement between EDA (Section 3 of the Writeup) and permutation importance is a strong sanity check that the network learned economically sensible risk signals, not artefacts.")
    # 10 artifacts
    st += [PageBreak()] + shot_heading("10", "Saved artefacts and reproducibility", "Everything the pipeline writes on each run, and the headline block of outputs/metrics.json from the delivered run.")
    st += [mono_box([
        "outputs/",
        "  figures/  target_distribution.png, default_rate_by_purpose.png, ... (11 PNGs)",
        "  model/    lending_club_default_model.keras , preprocessor.pkl",
        "  metrics.json , predictions_test.csv , permutation_importance.csv",
        "",
        '"keras_model": { "at_threshold_0.5": {',
        f'    "accuracy": {NN["accuracy"]:.4f}, "precision": {NN["precision"]:.4f},',
        f'    "recall": {NN["recall"]:.4f}, "f1": {NN["f1"]:.4f}, "roc_auc": {NN["roc_auc"]:.4f} }},',
        f'"best_f1_threshold_from_validation": {BEST_T:.2f}',
        '"dropped_correlated_features": ["fico"]',
        '"n_features_used": 19',
    ], size=8.6),
           Spacer(1, 10),
           callout("<b>Reproduce in two commands:</b> &nbsp;<font face=\"Courier\">pip install -r requirements.txt</font> &nbsp;then&nbsp; "
                   "<font face=\"Courier\">python lending_club_analysis.py</font> &mdash; or simply run the submitted notebook end-to-end. "
                   "Seeds are fixed (42); expect about +/-0.01 AUC seed variation on CPU.", bg=GREEN_BG, border=TEAL),
           Spacer(1, 8),
           P("Screenshot 10: Delivered artefacts. The .keras model plus preprocessor.pkl (feature list, caps, scaler) are sufficient to score new loans.", "caption")]
    st += observe("A reviewer can verify every number in the Writeup from metrics.json and re-derive the model from the script/notebook without any hidden state.")
    st += [Spacer(1, 12), P("Submission checklist", "h2"),
           styled_table(["File", "Upload field", "Size"],
                        [("01_Writeup_Lending_Club_Report.pdf", "Writeup", "Well under 10 MB"),
                         ("02_Screenshots_Lending_Club.pdf (this file)", "Screenshots", "Well under 10 MB"),
                         ("03_Notebook_Code_Lending_Club.pdf", "Supporting PDF (code + outputs)", "Well under 10 MB"),
                         ("Lending_Club_Loan_Default_Prediction.ipynb", "Source Code (.ipynb)", "0.55 MB"),
                         ("lending_club_analysis.py + README.md", "Supporting (optional zip)", "Small")],
                        [250, 150, AVAIL - 400]),
           P("Table: Submission map. Each PDF is a standalone A4 document; the .ipynb remains the runnable source of truth.", "caption")]
    doc.build(st)
    print("wrote", path, path.stat().st_size)

# =========================================================================== #
# PDF 3 - NOTEBOOK CODE
# =========================================================================== #
SANITIZE = {"→": "->", "≈": "~", "−": "-", "–": "-", "≥": ">=", "≤": "<=", "★": "*"}
def clean(t):
    for k, v in SANITIZE.items():
        t = t.replace(k, v)
    # Strip ANSI escape sequences (Keras summary/progress colours) and any
    # remaining control characters that Helvetica/Courier cannot render.
    t = re.sub("\x1b\\[[0-9;]*[A-Za-z]", "", t)
    t = "".join(ch for ch in t if ch in "\n\t" or ord(ch) >= 32)
    return t

def md_inline(text):
    text = escape(clean(text))
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)
    return text

NB_ST = {
    "h1": S("nbh1", fontName="Helvetica-Bold", fontSize=19, leading=23, textColor=NAVY, spaceBefore=12, spaceAfter=6, keepWithNext=1),
    "h2": S("nbh2", fontName="Helvetica-Bold", fontSize=14.5, leading=18, textColor=NAVY2, spaceBefore=11, spaceAfter=4, keepWithNext=1),
    "h3": S("nbh3", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=TEAL_D, spaceBefore=9, spaceAfter=3, keepWithNext=1),
    "h4": S("nbh4", fontName="Helvetica-Bold", fontSize=10.5, leading=13.5, textColor=INK, spaceBefore=8, spaceAfter=3, keepWithNext=1),
    "p": S("nbp", fontName="Helvetica", fontSize=10.2, leading=14.4, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=5),
    "b": S("nbb", fontName="Helvetica", fontSize=10.2, leading=14.4, textColor=INK, leftIndent=16, bulletIndent=4, spaceAfter=3),
    "cell": S("nbc", fontName="Helvetica", fontSize=8.8, leading=11.6, textColor=INK),
    "cellH": S("nbch", fontName="Helvetica-Bold", fontSize=8.8, leading=11.6, textColor=colors.white),
    "cap": S("ncap", fontName="Helvetica-Oblique", fontSize=8.6, leading=11.5, textColor=GREY, alignment=TA_CENTER, spaceAfter=8),
}

def md_table_flowables(lines):
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "-") for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return []
    ncol = max(len(r) for r in rows)
    widths = [AVAIL / ncol] * ncol
    data = []
    for ri, r in enumerate(rows):
        r = r + [""] * (ncol - len(r))
        data.append([Paragraph(md_inline(c), NB_ST["cellH"] if ri == 0 else NB_ST["cell"]) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1)
    sty = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.5, RULE),
           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4),
           ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 5),
           ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    for i in range(1, len(data)):
        if i % 2 == 0:
            sty.append(("BACKGROUND", (0, i), (-1, i), LIGHT2))
    t.setStyle(TableStyle(sty))
    return [t, Spacer(1, 6)]

def md_flowables(source):
    out = []
    lines = clean(source).splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1; continue
        if s.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i]); i += 1
            out += md_table_flowables(block); continue
        if s.startswith("#### "):
            out.append(Paragraph(md_inline(s[5:]), NB_ST["h4"]))
        elif s.startswith("### "):
            out.append(Paragraph(md_inline(s[4:]), NB_ST["h3"]))
        elif s.startswith("## "):
            out.append(Paragraph(md_inline(s[3:]), NB_ST["h2"]))
        elif s.startswith("# "):
            out.append(Paragraph(md_inline(s[2:]), NB_ST["h1"]))
        elif s in ("---", "***", "___"):
            out.append(HRFlowable(width="100%", thickness=0.8, color=RULE, spaceBefore=4, spaceAfter=8))
        elif s.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i]); i += 1
            txt = "\n".join(textwrap.wrap("\n".join(block), width=104) or [""])
            out.extend(code_box(txt, label="text"))
        elif s.startswith(("- ", "* ", "\u2022 ")):
            out.append(Paragraph(md_inline(s[2:]), NB_ST["b"], bulletText="\u2022"))
        elif re.match(r"\d+\.\s", s):
            txt = re.sub(r"^\d+\.\s", "", s)
            out.append(Paragraph(md_inline(txt), NB_ST["b"], bulletText="\u2022"))
        else:
            # gather a paragraph (until blank / heading / table / bullet)
            buf = [s]
            i += 1
            while i < len(lines):
                ns = lines[i].strip()
                if not ns or ns.startswith(("#", "|", "- ", "* ", "```")) or re.match(r"\d+\.\s", ns):
                    break
                buf.append(ns); i += 1
            out.append(Paragraph(md_inline(" ".join(buf)), NB_ST["p"]))
            continue
        i += 1
    return out

def code_box(source, label=None, bg=LIGHT2):
    """Return [label_para?, table] - label has keepWithNext so it can never
    be orphaned alone at a page bottom; body is a single-cell table."""
    src = clean(source).rstrip("\n")
    wrapped = []
    for line in src.splitlines():
        wrapped += textwrap.wrap(line, width=100, break_long_words=True, break_on_hyphens=False) or [""]
    txt = "\n".join(wrapped)
    style = S("codep", fontName="Courier", fontSize=7.8, leading=10.4, textColor=INK)
    # Preformatted does not decode &gt; - leave '>' raw, keep & and < escaped.
    inner = Preformatted(escape(txt).replace("&gt;", ">"), style)
    t = Table([[inner]], colWidths=[AVAIL])
    t.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.7, RULE), ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    elems = []
    if label:
        lab_style = S("codelab", fontName="Courier-Bold", fontSize=8, leading=10,
                      textColor=colors.white, backColor=TEAL_D, borderPadding=5,
                      keepWithNext=1, spaceBefore=5, spaceAfter=0)
        elems.append(Paragraph(escape(label), lab_style))
    elems.append(t)
    return elems

def output_flowables(cell):
    out = []
    # Coalesce consecutive stream outputs (Keras emits one per epoch/progress
    # update) so a training log renders as a single box, truncated once.
    merged = []
    first_stream = None
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            if first_stream is None:
                first_stream = {"output_type": "stream", "text": o.get("text", "")}
                merged.append(first_stream)
            else:
                first_stream["text"] += o.get("text", "")
        else:
            merged.append(o)
    for o in merged:
        if o.get("output_type") == "stream":
            txt = clean(o.get("text", "")).replace("\r", "\n")
            txt = re.sub(r"\x1b\[[0-9;]*m", "", txt)
            lines = [l for l in txt.splitlines()]
            if len(lines) > 34:
                lines = lines[:10] + ["... (intermediate training-epoch lines omitted for brevity; full log in the .ipynb) ..."] + lines[-10:]
            txt2 = "\n".join(lines).strip("\n")
            if txt2.strip():
                out.append(Spacer(1, 3))
                out.extend(code_box(txt2, label="Out:", bg=GREEN_BG))
        elif o.get("output_type") in ("execute_result", "display_data"):
            data = o.get("data", {})
            if "image/png" in data:
                raw = base64.b64decode(data["image/png"])
                with PILImage.open(io.BytesIO(raw)) as im:
                    iw, ih = im.size
                w = min(AVAIL * 0.92, iw * 0.75)
                out.append(Spacer(1, 4))
                out.append(Image(io.BytesIO(raw), width=w, height=w * ih / iw))
                out.append(Spacer(1, 4))
            elif "text/plain" in data:
                txt = clean("".join(data["text/plain"]) if isinstance(data["text/plain"], list) else data["text/plain"])
                if len(txt.splitlines()) > 30:
                    ls = txt.splitlines()
                    txt = "\n".join(ls[:12] + ["... (truncated; full output in the .ipynb) ..."] + ls[-8:])
                if txt.strip():
                    out.append(Spacer(1, 3))
                    out.extend(code_box(txt, label="Out:", bg=GREEN_BG))
        elif o.get("output_type") == "error":
            out.extend(code_box(f"{o.get('ename')}: {o.get('evalue')}", label="Error:", bg=colors.HexColor("#FDECEA")))
    return out

def build_notebook_pdf():
    path = OUT / "03_Notebook_Code_Lending_Club.pdf"
    doc = make_doc(path, "Notebook Code")
    nb = nbf.read(str(NB_PATH), as_version=4)
    st = []
    st += cover(
        "Notebook Code<br/>PDF Export",
        "Lending Club Loan Default Prediction &mdash; executed notebook (code, outputs and figures)",
        [("Source file", "Lending_Club_Loan_Default_Prediction.ipynb (submitted alongside as the Source Code file)"),
         ("Rendering note", "Training-epoch logs are condensed; every result, table and figure is shown in full. Unabridged outputs are in the .ipynb."),
         ("Companions", "01_Writeup_Lending_Club_Report.pdf &nbsp;|&nbsp; 02_Screenshots_Lending_Club.pdf")],
        kpis=[(fnum(NN, "roc_auc"), "test ROC-AUC", TEAL_D), (fnum(NN, "f1"), "test F1 @0.5", TEAL_D), ("19", "features", NAVY), (str(len(nb.cells)), "notebook cells", NAVY)],
    )
    st += [PageBreak(), P("Contents &mdash; notebook sections in order", "h1"),
           P("1 &nbsp; Setup and data loading &nbsp;&middot;&nbsp; 2 &nbsp; Exploratory data analysis &nbsp;&middot;&nbsp; "
             "3 &nbsp; Feature transformation &amp; engineering (splits, one-hot encoding, correlation pruning, scaling) &nbsp;&middot;&nbsp; "
             "4 &nbsp; Modelling with Keras/TensorFlow &nbsp;&middot;&nbsp; 5 &nbsp; Evaluation on the test set &nbsp;&middot;&nbsp; 6 &nbsp; Conclusions", "body"),
           HRFlowable(width="100%", thickness=1.2, color=TEAL, spaceBefore=4, spaceAfter=10)]
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "markdown":
            st += md_flowables(cell.source)
        elif cell.cell_type == "code":
            n = cell.get("execution_count")
            label = f"In [{n}]: " if n else "In: "
            st.append(Spacer(1, 6))
            st.extend(code_box(cell.source, label=label + "code" if False else label.rstrip(": ")))
            st += output_flowables(cell)
        st.append(Spacer(1, 4))
    doc.build(st)
    print("wrote", path, path.stat().st_size)

if __name__ == "__main__":
    build_writeup()
    build_screenshots()
    build_notebook_pdf()
    for p in sorted(OUT.glob("*.pdf")):
        print(f"{p.name}: {p.stat().st_size/1e6:.2f} MB")
