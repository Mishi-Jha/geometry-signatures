"""Builds docs/research_brief.pdf - a short research brief for sharing (e.g. with a professor).

    python docs/build_brief.py                       # links the default repository
    python docs/build_brief.py --repo-url https://github.com/<user>/<repo>

All numbers are taken from results/qwen2.5-0.5b_mmlu/ (see REPORT.md for the full analysis).
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "qwen2.5-0.5b_mmlu"
FIG = RES / "figures"

ap = argparse.ArgumentParser()
ap.add_argument("--repo-url", default="https://github.com/Mishi-Jha/geometry-signatures")
ap.add_argument("--author", default="Mishi Jha")
ap.add_argument("--out", default=str(ROOT / "docs" / "research_brief.pdf"))
args = ap.parse_args()

# ---------------------------------------------------------------- numbers from the results files
inf = json.load(open(RES / "inference_summary.json"))
diff = pd.read_csv(RES / "id_differences.csv")
la = pd.read_csv(RES / "layer_accuracy.csv").set_index("layer")["logit_lens_accuracy"]
pred = pd.read_csv(RES / "predictions.csv")


def late(comp, lo=16, hi=24, site="residual"):
    d = diff[(diff.comparison == comp) & (diff.site == site) & (diff.estimator == "gride") & diff.layer.between(lo, hi)]
    return d["delta_mean"].mean()


def nsig(comp, est=None):
    d = diff[diff.comparison == comp]
    if est:
        d = d[d.estimator == est]
    return int(d["significant"].fillna(False).sum())


main = diff[(diff.comparison == "correct_vs_incorrect") & (diff.estimator == "gride") & (diff.site == "residual")]
ms = pred.subject == "moral_scenarios"
N = {
    "acc": inf["accuracy"], "nc": inf["n_correct"], "ni": inf["n_incorrect"],
    "mass": inf["letter_mass_median"], "ece": inf["ece"],
    "ll16": la[16], "ll17": la[17],
    "early": late("correct_vs_incorrect", 1, 15), "late": late("correct_vs_incorrect"),
    "minp": main["p_value"].min(), "minq": main["q_value"].min(),
    "sig_main": nsig("correct_vs_incorrect"),
    "ms_n": int(ms.sum()), "ms_inc": int((~pred.correct[ms]).sum()),
    # residual-stream GRIDE layers significant for high vs low confidence, unmatched / subject-matched
    "conf_sig": int(diff[(diff.comparison == "confidence_bins") & (diff.estimator == "gride")
                         & (diff.site == "residual")]["significant"].sum()),
    "conf_subj_sig": int(diff[(diff.comparison == "confidence_bins_subject_matched") & (diff.estimator == "gride")
                              & (diff.site == "residual")]["significant"].sum()),
}
assert N["sig_main"] == 0  # the text below states the null result; fail loudly if results change

# ---------------------------------------------------------------- styles (Type-1 fonts: ASCII-safe text only)
ss = getSampleStyleSheet()
INK, MUTED, ACCENT = colors.HexColor("#191919"), colors.HexColor("#555555"), colors.HexColor("#1659a8")
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Times-Roman", fontSize=10.5, leading=14,
                      alignment=TA_JUSTIFY, textColor=INK, spaceAfter=6)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3)
h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                    textColor=ACCENT, spaceBefore=10, spaceAfter=4)
title = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=16.5, leading=21,
                       textColor=INK, spaceAfter=4)
sub = ParagraphStyle("sub", parent=body, fontName="Helvetica", fontSize=10, alignment=TA_CENTER, textColor=MUTED,
                     spaceAfter=2)
abstract = ParagraphStyle("abs", parent=body, fontSize=10, leading=13.5, leftIndent=18, rightIndent=18)
caption = ParagraphStyle("cap", parent=body, fontName="Times-Italic", fontSize=9, leading=11.5, textColor=MUTED,
                         alignment=TA_JUSTIFY, spaceAfter=8)
cell = ParagraphStyle("cell", parent=body, fontName="Times-Roman", fontSize=9, leading=11, alignment=0, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Times-Bold")

P = lambda t, s=body: Paragraph(t, s)  # noqa: E731
B = lambda t: Paragraph(t, bullet, bulletText="\u2022")  # noqa: E731


def fig(name, width_cm, cap):
    from PIL import Image as PILImage

    w, h = PILImage.open(FIG / name).size
    img = Image(str(FIG / name), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, Spacer(1, 3), P(cap, caption)])


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], hAlign="CENTER")
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, INK),
             ("LINEABOVE", (0, 0), (-1, 0), 0.9, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if not header:
        style = [s for s in style if s[0] != "LINEBELOW" or s[1] != (0, 0)]
    t.setStyle(TableStyle(style))
    return t


# ---------------------------------------------------------------- content
story = [
    P("Do Correct and Incorrect Decisions Leave Different Geometric Signatures?", title),
    P("Intrinsic dimension of last-token representations across the layers of a small language model", sub),
    P(f"{args.author} &nbsp;&middot;&nbsp; Research brief, December 2026", sub),
    Spacer(1, 8),
    P("<b>Abstract.</b> Building on <i>Geometry of Decision Making in Language Models</i>, which tracks how the "
      "intrinsic dimension (ID) of hidden representations evolves across layers during multiple-choice decisions, "
      "I asked whether representations behind <i>correct</i> and <i>incorrect</i> predictions differ in ID, and at "
      f"which layer. On 2000 MMLU questions answered by Qwen2.5-0.5B (accuracy {N['acc']:.1%}), I estimated ID "
      "with GRIDE, TwoNN and MLE at every layer, using equal-size groups, permutation tests with FDR correction, "
      "and controls for confidence, subject and prompt length. <b>No layer shows a significant correct-vs-incorrect "
      "difference.</b> ID rises sharply at the layers where the answer first becomes decodable (layer 15-17), and in "
      "those late layers correct answers show a weak, sign-consistent but non-significant and scale-dependent "
      "tendency towards lower ID. The clearest result is methodological: a single templated MMLU subject creates "
      "large spurious group differences in nearest-neighbour ID estimates unless subject composition is controlled.",
      abstract),

    P("1. Question", h1),
    P("Prior work characterises how ID changes across depth for a model's representations as a whole. I asked "
      "whether that geometry differs with the <i>outcome</i> of the decision: (i) how ID evolves across layers; "
      "(ii) whether correct and incorrect predictions have different ID trajectories; (iii) where they diverge; "
      "(iv) whether the pattern is consistent across question subsets; and (v) how ID, confidence and correctness "
      "relate. ID is a property of a <i>set</i> of representations, so groups are compared, not individual "
      "predictions; lower ID was not assumed to be 'better'."),

    P("2. Setup and method", h1),
    table([
        ["Component", "Choice"],
        ["Model / data", "Qwen2.5-0.5B (base; 24 layers, d = 896), float32 on CPU. MMLU test: 105 exact duplicates "
                         "removed, 2000 questions sampled with a fixed seed (all 57 subjects)."],
        ["Prediction", "Zero-shot prompt ending in 'Answer:'; prediction = arg-max of the next-token logits over "
                       f"' A' ' B' ' C' ' D' (no text parsing). Median probability mass on these letters: {N['mass']:.3f}."],
        ["Representations", "Last prompt token at every layer: residual stream (block output) and MLP output, via "
                            "forward hooks; both verified against the model's own computations in unit tests."],
        ["ID estimators", "GRIDE (primary, n<sub>1</sub> = 4, plus a scale sweep n<sub>1</sub> = 1-32), TwoNN, MLE "
                          "(k = 20). Implementations agree with scikit-dimension and dadapy."],
        ["Comparison", "50 repeats of balanced subsampling without replacement (500 points per group); "
                       "1000-permutation label-shuffle tests on the full groups (stratified for matched designs); "
                       "Benjamini-Hochberg FDR across layers."],
        ["Controls", "Matching on confidence, subject (57), coarse category, prompt length; exclusion of a "
                     "templated subject; disjoint split-halves; per-category analyses."],
    ], [3.2, 13.0]),
    Spacer(1, 4),
    P("A null-calibration check (random labels on the real activations) gave p &lt; 0.05 for 0.8% of 120 null "
      "tests (expected 5%): the test does not manufacture differences and is slightly conservative."),

    P("3. Results", h1),
    P(f"<b>Predictions.</b> Accuracy {N['acc']:.3f} ({N['nc']} correct, {N['ni']} incorrect; chance 0.25); "
      f"expected calibration error {N['ece']:.3f}. A logit-lens readout of the residual stream stays near chance "
      f"until layer 16 ({N['ll16']:.2f}) and jumps to {N['ll17']:.2f} at layer 17: the answer becomes decodable "
      "abruptly in the upper third of the network."),
    fig("fig5_layer_accuracy.png", 11.5,
        "Figure 1. Top: answer accuracy decoded from each layer's residual stream (logit lens). Bottom: GRIDE ID of "
        "all questions (500-point subsamples, band = 95% range over repeats). ID is flat through layer 13 and rises "
        "in a step at layers 14-16, coinciding with the emergence of a decodable answer; it does not decline in "
        "the final layers in this setup."),
    P("<b>Correct vs incorrect.</b> Across all estimators, both sites and all 24 layers, no correct-vs-incorrect "
      "difference survives FDR correction. With GRIDE the mean difference ID(correct) - ID(incorrect) is "
      f"{N['early']:+.2f} over layers 1-15 and {N['late']:+.2f} over layers 16-24 (smallest raw p = {N['minp']:.3f}, "
      f"smallest q = {N['minq']:.2f}). The late-layer sign is negative under every control and in all six disjoint "
      "subsets (four categories, two halves), but it reverses at the smallest and largest GRIDE neighbourhood scales, "
      "and the layer-16 boundary was identified after inspecting the curves. I therefore treat it as a hypothesis, "
      "not a finding."),
    fig("fig3_id_correct_vs_incorrect.png", 15.5,
        "Figure 2. ID across layers for correct (blue) and incorrect (orange) predictions with equal-size "
        "subsamples; columns = estimators, rows = residual stream / MLP output; dashed = all questions. GRIDE and "
        "TwoNN curves overlap up to layer ~15. The large MLE gap is an artefact of one templated subject (see text): "
        "it disappears when subjects are matched."),
    KeepTogether([table([
        ["GRIDE, residual stream", "Layers 1-15", "Layers 16-24", "FDR-significant layers"],
        ["Unmatched", f"{late('correct_vs_incorrect', 1, 15):+.2f}", f"{late('correct_vs_incorrect'):+.2f}", "none"],
        ["Confidence-matched", f"{late('confidence_matched', 1, 15):+.2f}", f"{late('confidence_matched'):+.2f}", "none"],
        ["Subject-matched", f"{late('subject_matched', 1, 15):+.2f}", f"{late('subject_matched'):+.2f}", "none"],
        ["Excluding moral_scenarios", f"{late('excl=moral_scenarios', 1, 15):+.2f}", f"{late('excl=moral_scenarios'):+.2f}", "none"],
    ], [5.2, 2.6, 2.6, 4.2]),
    P("Table 1. Mean ID(correct) - ID(incorrect) (GRIDE). Values are averages of paired subsample differences; "
      "significance comes only from the permutation tests.", caption)]),

    P("<b>A confound that matters.</b> The 119 <i>moral_scenarios</i> questions share one long template; the model "
      f"answers 'A' to all of them, so {N['ms_inc']} of the {N['ms_n']} fall in the incorrect group. Their "
      "representations form an extremely tight cluster: at every layer checked, 96-100% of the 50 smallest "
      "nearest-neighbour distances in the dataset belong to this subject. This single subject produced an apparent "
      "large MLE effect at every layer, a split-half disagreement (MLE significant at all 24 layers in one half, "
      "none in the other), and most of the apparent link between confidence and ID: high-confidence questions have "
      f"higher ID at {N['conf_sig']} of 24 layers unmatched, but at {N['conf_subj_sig']} once subjects are matched. "
      "Group-level ID comparisons on benchmark data therefore need explicit control of content composition."),
    fig("fig6_confidence_id.png", 15.5,
        "Figure 3. (a) Confidence distributions by correctness. (b, c) GRIDE ID by confidence tertile. (d, e) "
        "Correct - incorrect difference without and with matching on confidence, category, prompt length and "
        "subject; dots mark FDR-significant layers (none for GRIDE)."),

    P("4. What this shows - and what it does not", h1),
    B("<b>Supported</b> (this model, prompt and sample): ID rises across depth with a step where the answer becomes "
      "decodable; correct and incorrect predictions show no statistically detectable ID difference at any layer; "
      "subject composition can dominate nearest-neighbour ID comparisons, and MLE is especially sensitive."),
    B("<b>Not established</b>: that correct answers have lower late-layer ID; a specific divergence layer; any "
      "generalisation to other models, prompts or datasets."),

    P("5. Limitations", h1),
    B(f"One small model near chance ({N['acc']:.0%}); under a know-or-guess model about a third of correct answers "
      "would be lucky guesses, diluting any geometric difference. The intended 1.5B model did not fit in memory on "
      "the CPU machine used."),
    B("Zero-shot prompt only; last-token position only (every prompt ends with the same token); letter-logit scoring "
      "is sensitive to letter priors and option order."),
    B("ID values depend on estimator, neighbourhood scale and sample size; raw Euclidean distances without "
      "normalisation. Permutation p-values bottom out at ~0.002, limiting detection of single-layer effects."),

    P("6. Next steps", h1),
    B("A pre-specified confirmatory test of the late-layer hypothesis (GRIDE n<sub>1</sub> = 2-8, layers 16-24, "
      "subject-stratified permutation) on fresh MMLU questions."),
    B("Larger models and other families (GPU), where accuracy is high enough to separate knowing from guessing; "
      "option-permutation consistency to define 'knows the answer'."),
    B("Datasets without templated subjects (ARC, CommonsenseQA), other token positions, and cluster-robust distances "
      "(normalised activations, outlier-dimension removal)."),
    Spacer(1, 6),
    P(("<b>Code and full results.</b> " + (f'<link href="{args.repo_url}" color="#1659a8">{args.repo_url}</link>. '
       if args.repo_url else "")) +
      "The repository contains the modular pipeline (configurable model and dataset, one-command reproduction with "
      "fixed seeds), 34 unit tests, all result tables and figures, and a detailed report (REPORT.md) with every "
      "number in this brief.", body),
]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.drawString(2 * cm, 1.2 * cm, "Geometric signatures of correct and incorrect decisions - research brief")
    canvas.restoreState()


out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=1.8 * cm,
                        bottomMargin=1.8 * cm, title="Do Correct and Incorrect Decisions Leave Different Geometric "
                        "Signatures?", author=args.author, subject="Research brief")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"wrote {out}")
