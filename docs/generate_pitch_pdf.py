"""Generate a 2-page preliminary results PDF for the advisor pitch."""

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.lib.colors import HexColor
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether
)

OUTPUT = "/home/claude/bayes-proxy-channel/docs/preliminary_results.pdf"

doc = SimpleDocTemplate(
    OUTPUT,
    pagesize=letter,
    topMargin=0.6 * inch,
    bottomMargin=0.6 * inch,
    leftMargin=0.75 * inch,
    rightMargin=0.75 * inch,
)

styles = getSampleStyleSheet()

# Custom styles
styles.add(ParagraphStyle(
    "DocTitle", parent=styles["Title"],
    fontSize=15, leading=18, spaceAfter=4, alignment=TA_CENTER,
))
styles.add(ParagraphStyle(
    "Authors", parent=styles["Normal"],
    fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=2,
))
styles.add(ParagraphStyle(
    "SectionHead", parent=styles["Heading2"],
    fontSize=11, leading=14, spaceBefore=10, spaceAfter=4,
    textColor=HexColor("#1a1a1a"),
))
styles.add(ParagraphStyle(
    "Body", parent=styles["Normal"],
    fontSize=9.5, leading=13, alignment=TA_JUSTIFY, spaceAfter=4,
))
styles.add(ParagraphStyle(
    "BodyBold", parent=styles["Normal"],
    fontSize=9.5, leading=13, alignment=TA_LEFT, spaceAfter=2,
))
styles.add(ParagraphStyle(
    "Small", parent=styles["Normal"],
    fontSize=8.5, leading=11, alignment=TA_LEFT, spaceAfter=2,
))
styles.add(ParagraphStyle(
    "TableCell", parent=styles["Normal"],
    fontSize=8.5, leading=11, alignment=TA_CENTER,
))

BLUE = HexColor("#185FA5")
GRAY = HexColor("#666666")
LIGHT_GRAY = HexColor("#F0F0F0")
WHITE = HexColor("#FFFFFF")

story = []

# --- Title ---
story.append(Paragraph(
    "Channel Dependence of Bayes-Error Proxies:<br/>"
    "Preliminary Results and Research Plan",
    styles["DocTitle"]
))
story.append(Paragraph(
    "Shreyas Pradeepkumar Khandale &nbsp;&nbsp;|&nbsp;&nbsp; "
    "School of Computing, Binghamton University (SUNY)",
    styles["Authors"]
))
story.append(Paragraph(
    "Prepared for: Prof. Adnan Siraj Rakin &nbsp;&nbsp;|&nbsp;&nbsp; April 2026",
    styles["Authors"]
))
story.append(Spacer(1, 6))
story.append(HRFlowable(width="100%", thickness=0.5, color=GRAY))
story.append(Spacer(1, 6))

# --- 1. Problem ---
story.append(Paragraph("1. Problem Statement", styles["SectionHead"]))
story.append(Paragraph(
    "Ishida et al. (ICLR 2023) proposed a simple Bayes-error estimator: "
    "<b>B(z) = E[min(z, 1-z)]</b>, where z is a probability-valued signal. "
    "This estimator is model-free and instance-free, and was used to show that "
    "Vision Transformers may have reached the Bayes error on CIFAR-10. "
    "However, the estimator implicitly assumes that the input signal z faithfully "
    "represents the underlying posterior. In practice, probabilities come from "
    "diverse mechanisms (human judgments, model outputs, calibration mappings) "
    "that can distort the signal. <b>We show that this proxy is not an intrinsic "
    "task property but depends on the probability-producing channel.</b>",
    styles["Body"]
))

# --- 2. Key Results ---
story.append(Paragraph("2. Preliminary Empirical Results", styles["SectionHead"]))

story.append(Paragraph(
    "<b>Result 1 (Human aggregation channel):</b> On CIFAR-10H, aggregated human "
    "vote fractions u(x) yield proxy values 88-93% lower than a calibrated ensemble "
    "reference posterior across four binary splits. The table below shows the gap:",
    styles["Body"]
))

# Table for HypA
hypA_data = [
    ["Split", "B(human)", "B(reference)", "Gap", "Relative"],
    ["animals vs artifacts", "0.012", "0.156", "-0.144", "-92.5%"],
    ["first5 vs last5", "0.033", "0.283", "-0.251", "-88.5%"],
    ["land vs other", "0.016", "0.217", "-0.201", "-92.8%"],
    ["odd vs even", "0.020", "0.198", "-0.177", "-89.7%"],
]

t1 = Table(hypA_data, colWidths=[130, 65, 75, 55, 60])
t1.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), BLUE),
    ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
    ("FONTSIZE", (0, 0), (-1, -1), 8),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
    ("GRID", (0, 0), (-1, -1), 0.3, GRAY),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
]))
story.append(t1)
story.append(Spacer(1, 6))

story.append(Paragraph(
    "<b>Result 2 (Calibration channel):</b> Temperature scaling a fixed classifier "
    "preserves the decision rule (test error constant at 0.075) while the proxy "
    "B(pT) varies from 0.028 (T=0.5) to 0.189 (T=3.0). The proxy-error gap "
    "spans [-0.047, +0.114], meaning the same classifier appears to have wildly "
    "different Bayes error depending only on how probabilities are scaled.",
    styles["Body"]
))

# Table for HypB
hypB_data = [
    ["T", "Test error", "B(pT)", "Gap", "ECE"],
    ["0.50", "0.075", "0.028", "-0.047", "0.048"],
    ["1.00", "0.075", "0.075", "0.000", "0.012"],
    ["1.50", "0.075", "0.123", "+0.048", "0.028"],
    ["2.00", "0.075", "0.152", "+0.077", "0.058"],
    ["3.00", "0.075", "0.189", "+0.114", "0.092"],
]

t2 = Table(hypB_data, colWidths=[40, 65, 55, 50, 50])
t2.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), BLUE),
    ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
    ("FONTSIZE", (0, 0), (-1, -1), 8),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
    ("GRID", (0, 0), (-1, -1), 0.3, GRAY),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
]))
story.append(t2)
story.append(Spacer(1, 6))

story.append(Paragraph(
    "<i>Note: The above numbers are from preliminary experiments with undertrained "
    "models (2-member ensemble, 3 epochs). The clean codebase is ready; proper "
    "experiments (5-member ensemble, 200 epochs) require ~5h on A100.</i>",
    styles["Small"]
))

# --- 3. Proposed Contributions ---
story.append(Paragraph("3. Proposed Contributions", styles["SectionHead"]))

story.append(Paragraph(
    "<b>(C1) Channel formalization:</b> We define observation channels "
    "C: [0,1] -> [0,1] that map a latent posterior to an observed probability, "
    "and show that B(C(c)) differs from B(c) in structured, predictable ways.",
    styles["Body"]
))
story.append(Paragraph(
    "<b>(C2) Analytical distortion for temperature scaling:</b> Since "
    "min(sigma(z), 1-sigma(z)) = sigma(-|z|), the proxy under temperature T is "
    "B(T) = E[sigma(-|l|/T)] where l is the logit. This is computable from the "
    "empirical logit distribution without retraining. We derive this and validate "
    "it experimentally, showing the analytical prediction matches the observed "
    "curve. For Gaussian-distributed logits, this yields a closed-form integral.",
    styles["Body"]
))
story.append(Paragraph(
    "<b>(C3) Comparison against Ishida et al. Prop. 3.6 bound:</b> "
    "Their bias bound for finite annotator counts is "
    "|B - E[B_tilde]| &lt;= 1/(2*sqrt(m)) + sqrt(log(2n*sqrt(m))/(2m)). "
    "For CIFAR-10H (n=10000, m=50), this gives ~0.101. "
    "We compare the observed human-channel gap to this bound to determine "
    "whether the distortion reflects finite-sample effects (known) or genuine "
    "channel sharpening (new).",
    styles["Body"]
))
story.append(Paragraph(
    "<b>(C4) Practical recommendation:</b> When reporting Bayes-error "
    "proxy values, researchers should describe the probability-producing "
    "mechanism. Comparisons across channels are not meaningful without "
    "channel-aware correction.",
    styles["Body"]
))

# --- 4. Venue and Timeline ---
story.append(Paragraph("4. Target Venues and Timeline", styles["SectionHead"]))

timeline_data = [
    ["Phase", "Period", "Deliverable"],
    ["Rework experiments", "Apr-Jun 2026", "Clean results with proper ensemble"],
    ["Analytical derivation", "May 2026", "Closed-form B(T) + validation"],
    ["Write paper", "Jul-Aug 2026", "8-page + 4-page versions"],
    ["Submit AAAI 2027", "Aug 2026", "8-page main conference"],
    ["Submit NeurIPS workshop", "Sep 2026", "4-page workshop paper"],
    ["Backup: AISTATS / SPL", "Oct-Dec 2026", "Alternative if needed"],
]

t3 = Table(timeline_data, colWidths=[120, 85, 220])
t3.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), BLUE),
    ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
    ("FONTSIZE", (0, 0), (-1, -1), 8),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
    ("GRID", (0, 0), (-1, -1), 0.3, GRAY),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
]))
story.append(t3)
story.append(Spacer(1, 6))

# --- 5. What I need ---
story.append(Paragraph("5. Request", styles["SectionHead"]))
story.append(Paragraph(
    "I am seeking your co-advisorship and co-authorship on this project. "
    "Specifically, I would value your guidance on: (a) framing the contribution "
    "for the target venue, (b) identifying additional experiments that strengthen "
    "the claims, and (c) reviewing the paper drafts. The codebase is clean and "
    "ready for execution. The primary compute requirement is ~5h of A100 time "
    "for the ensemble training, which I can handle via Colab Pro.",
    styles["Body"]
))

story.append(Spacer(1, 8))
story.append(HRFlowable(width="100%", thickness=0.3, color=GRAY))
story.append(Paragraph(
    "Code repository: github.com/sherurox/bayes-proxy-channel (will be created upon approval) "
    "&nbsp;|&nbsp; Contact: skhandale@binghamton.edu",
    styles["Small"]
))

# Build
doc.build(story)
print(f"PDF saved to: {OUTPUT}")
