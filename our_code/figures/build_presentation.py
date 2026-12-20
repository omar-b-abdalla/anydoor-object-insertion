"""Build paper/presentation.pptx from speaker-notes content.

Color palette: Midnight Executive (KFUPM-aligned navy primary).
Slide size: 16:9 widescreen (13.333 x 7.5 in).
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "paper" / "figures"
OUT = ROOT / "paper" / "presentation.pptx"

NAVY = RGBColor(0x1E, 0x27, 0x61)
ICE = RGBColor(0xCA, 0xDC, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0x4A, 0x4A, 0x4A)
LIGHT_GREY = RGBColor(0xF2, 0xF4, 0xF8)
GREEN = RGBColor(0x2D, 0x7D, 0x5F)
RED = RGBColor(0xB2, 0x3A, 0x3A)
AMBER = RGBColor(0xC8, 0x8A, 0x2E)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def add_blank(bg=WHITE):
    s = prs.slides.add_slide(BLANK)
    bg_shape = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    bg_shape.fill.solid()
    bg_shape.fill.fore_color.rgb = bg
    bg_shape.line.fill.background()
    return s


def add_text(slide, text, left, top, width, height, *,
             size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, font="Calibri"):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_bullets(slide, items, left, top, width, height, *,
                size=20, color=GREY, line_spacing=1.25, bullet="•"):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = line_spacing
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = f"{bullet}  {item}"
        r.font.name = "Calibri"
        r.font.size = Pt(size)
        r.font.color.rgb = color
    return tb


def add_card(slide, left, top, width, height, *,
             fill=LIGHT_GREY, border=ICE, radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, left, top, width, height)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = border
    sh.line.width = Pt(0.75)
    sh.shadow.inherit = False
    return sh


def set_notes(slide, say_text, challenged_text=""):
    notes = slide.notes_slide.notes_text_frame
    notes.text = say_text
    if challenged_text:
        p = notes.add_paragraph()
        p.text = ""
        p = notes.add_paragraph()
        p.text = "— If challenged —"
        p = notes.add_paragraph()
        p.text = challenged_text


def title_bar(slide, title_text):
    """Slide title at the top, no decorative line beneath (per skill guidance)."""
    add_text(slide, title_text, Inches(0.6), Inches(0.35),
             Inches(12.1), Inches(0.7),
             size=30, bold=True, color=NAVY, font="Calibri")


# ============================================================
# Slide 1 — Title
# ============================================================
s = add_blank(NAVY)
add_text(s, "Mask-Collapse Bottlenecks and Non-Additive Bypass\n"
            "Mechanisms in Zero-Shot Object Insertion",
         Inches(0.8), Inches(1.6), Inches(11.7), Inches(2.2),
         size=40, bold=True, color=WHITE, align=PP_ALIGN.CENTER, font="Calibri")
add_text(s, "Omar Bahaeldin Abdalla and team",
         Inches(0.5), Inches(4.4), Inches(12.3), Inches(0.5),
         size=18, color=ICE, align=PP_ALIGN.CENTER)
add_text(s, "Information and Computer Science Department, KFUPM",
         Inches(0.5), Inches(5.0), Inches(12.3), Inches(0.4),
         size=16, color=ICE, align=PP_ALIGN.CENTER)
add_text(s, "ICS 483 · April 2026",
         Inches(0.5), Inches(6.6), Inches(12.3), Inches(0.4),
         size=14, color=ICE, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "Good morning. We're presenting our ICS 483 final project: Mask-Collapse "
    "Bottlenecks and Non-Additive Bypass Mechanisms in Zero-Shot Object "
    "Insertion. This is joint work by a team of three students, supervised by "
    "a faculty member who guided the project direction. The paper itself is intended for NeurIPS "
    "2026 main track; what you'll see today is the class-deliverable version.",
    "Paper authors and title: paper/main.tex lines 1-37."
)


# ============================================================
# Slide 2 — The problem in one image
# ============================================================
s = add_blank()
title_bar(s, "The task: zero-shot object insertion")

# Three labeled cards (left → middle → right) with arrows
card_w, card_h = Inches(3.4), Inches(3.2)
card_y = Inches(1.6)
gap = Inches(0.5)
card1_x = Inches(0.7)
card2_x = Inches(0.7) + card_w + gap
card3_x = Inches(0.7) + 2 * (card_w + gap)

for x, label, body in [
    (card1_x, "Reference",
     "A photo of an object\nthe model has never\nseen during training."),
    (card2_x, "Scene",
     "A photo of a target\nlocation where the\nobject should appear."),
    (card3_x, "Result",
     "Object placed in scene:\nright lighting, right scale,\nplausible shadows."),
]:
    add_card(s, x, card_y, card_w, card_h, fill=LIGHT_GREY, border=ICE)
    add_text(s, label, x, card_y + Inches(0.3), card_w, Inches(0.6),
             size=22, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_text(s, body, x + Inches(0.2), card_y + Inches(1.1),
             card_w - Inches(0.4), Inches(2.0),
             size=16, color=GREY, align=PP_ALIGN.CENTER)

# Arrows between cards
for ax in (card2_x - Inches(0.45), card3_x - Inches(0.45)):
    arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                               ax, card_y + Inches(1.4), Inches(0.4), Inches(0.4))
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = NAVY
    arrow.line.fill.background()

add_text(s, '"Zero-shot" — the model has never seen this exact object before.',
         Inches(0.7), Inches(5.5), Inches(11.9), Inches(0.5),
         size=18, color=NAVY, align=PP_ALIGN.CENTER, font="Calibri")
add_text(s, "The hard part: preserve identity while adapting appearance to the new scene.",
         Inches(0.7), Inches(6.1), Inches(11.9), Inches(0.5),
         size=16, color=GREY, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "Here is the task in one picture. We have a photo of an object — in this case, "
    "a grey-and-white sloth plushie. We have a photo of a scene — a desk. We want "
    "a model that can paste the object into the scene so it looks like it actually "
    "belongs there. Same lighting. Same scale. Plausible shadows. And critically — "
    "the model has never seen this exact sloth before. Zero training on this "
    "object. That is what 'zero-shot' means here. The applications are obvious — "
    "e-commerce mockups, design tools, dataset augmentation. The hard part is "
    "preserving identity while adapting appearance.",
    'Q: How is this different from copy-paste? — Copy-paste does not adjust '
    "lighting, perspective, or shadows. The diffusion model re-renders the object "
    "inside the scene's lighting context."
)


# ============================================================
# Slide 3 — Why AnyDoor?
# ============================================================
s = add_blank()
title_bar(s, "AnyDoor (Chen et al., CVPR 2024) — the system we studied")

# Diagram: reference -> two pathways -> diffusion -> output
ref_box = add_card(s, Inches(0.6), Inches(2.8), Inches(2.0), Inches(1.6),
                   fill=LIGHT_GREY, border=ICE)
add_text(s, "Reference\nimage",
         Inches(0.6), Inches(3.0), Inches(2.0), Inches(1.2),
         size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# Identity pathway (top)
id_box = add_card(s, Inches(3.7), Inches(1.7), Inches(3.5), Inches(1.4),
                  fill=ICE, border=NAVY)
add_text(s, "Identity pathway",
         Inches(3.7), Inches(1.85), Inches(3.5), Inches(0.4),
         size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(s, "DINOv2 ViT-G/14 — encodes\nwhat the object IS",
         Inches(3.7), Inches(2.25), Inches(3.5), Inches(0.85),
         size=14, color=GREY, align=PP_ALIGN.CENTER)

# Shape pathway (bottom)
sh_box = add_card(s, Inches(3.7), Inches(4.2), Inches(3.5), Inches(1.4),
                  fill=ICE, border=NAVY)
add_text(s, "Shape pathway",
         Inches(3.7), Inches(4.35), Inches(3.5), Inches(0.4),
         size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(s, "Sobel HF-map — encodes\nthe object's silhouette/edges",
         Inches(3.7), Inches(4.75), Inches(3.5), Inches(0.85),
         size=14, color=GREY, align=PP_ALIGN.CENTER)

# Diffusion generator
gen_box = add_card(s, Inches(8.3), Inches(2.8), Inches(2.6), Inches(1.6),
                   fill=NAVY, border=NAVY)
add_text(s, "Diffusion\ngenerator",
         Inches(8.3), Inches(3.0), Inches(2.6), Inches(1.2),
         size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# Output
out_box = add_card(s, Inches(11.5), Inches(2.8), Inches(1.5), Inches(1.6),
                   fill=LIGHT_GREY, border=ICE)
add_text(s, "Output",
         Inches(11.5), Inches(3.4), Inches(1.5), Inches(0.5),
         size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# Arrows from ref → both pathways
for ty in [Inches(2.4), Inches(4.9)]:
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                           Inches(2.7), ty, Inches(0.9), Inches(0.3))
    a.fill.solid(); a.fill.fore_color.rgb = NAVY; a.line.fill.background()
# Arrows from pathways → generator
for ty in [Inches(2.4), Inches(4.9)]:
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                           Inches(7.3), ty, Inches(0.9), Inches(0.3))
    a.fill.solid(); a.fill.fore_color.rgb = NAVY; a.line.fill.background()
# Arrow generator → output
a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                       Inches(11.0), Inches(3.45), Inches(0.45), Inches(0.3))
a.fill.solid(); a.fill.fore_color.rgb = NAVY; a.line.fill.background()

# Why we chose
add_text(s, "Why AnyDoor?",
         Inches(0.7), Inches(6.0), Inches(4.0), Inches(0.4),
         size=16, bold=True, color=NAVY)
add_bullets(s,
    ["Most-cited zero-shot object insertion baseline",
     "Open-source code; community-benchmarked",
     "We diagnose; we do not redesign"],
    Inches(0.7), Inches(6.4), Inches(12.0), Inches(1.0),
    size=14, color=GREY)
set_notes(
    s,
    "AnyDoor is the model we studied. It came out at CVPR 2024 and quickly "
    "became the dominant baseline in this space. We chose it because it is the "
    "most cited, the code is open-source, and almost every subsequent paper in "
    "zero-shot insertion benchmarks against it. Internally, AnyDoor has two "
    "parallel pathways. The first is the identity pathway — DINOv2 summarizing "
    "what the object looks like. The second is the shape pathway — a Sobel "
    "filter capturing silhouette and edges. Both feed a diffusion-based image "
    "generator that paints the object into the scene over fifty denoising steps. "
    "We did not invent AnyDoor. We treated it as a system to diagnose, not to "
    "redesign.",
    "Q: Why not pick a newer model like OmniPaint? — OmniPaint came out in 2025 "
    "and is on our limitations list. Reproducing its training pipeline was "
    "outside our compute budget."
)


# ============================================================
# Slide 4 — StressDoor: 100 hard cases
# ============================================================
s = add_blank()
title_bar(s, "StressDoor — 100 hard cases × 5 difficulty axes")

axes = [
    ("Occlusion", "Object partially hidden"),
    ("Viewpoint", "Non-canonical angle"),
    ("Geometric", "Thin / unusual structure"),
    ("Lighting", "Mismatch ref ↔ scene"),
    ("Fine-detail", "Small / texture-heavy"),
]
card_w = Inches(2.3)
card_h = Inches(2.3)
total_w = 5 * card_w + 4 * Inches(0.18)
start_x = (SW - total_w) // 2
top_y = Inches(2.0)
for i, (name, desc) in enumerate(axes):
    x = start_x + i * (card_w + Inches(0.18))
    add_card(s, x, top_y, card_w, card_h, fill=LIGHT_GREY, border=ICE)
    add_text(s, name, x, top_y + Inches(0.4), card_w, Inches(0.6),
             size=20, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_text(s, desc, x + Inches(0.15), top_y + Inches(1.1),
             card_w - Inches(0.3), Inches(0.8),
             size=13, color=GREY, align=PP_ALIGN.CENTER)
    add_text(s, "20 cases", x, top_y + Inches(1.7), card_w, Inches(0.4),
             size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

add_text(s, "VLM-assisted curation (Claude Sonnet 4.6) + 100% human review",
         Inches(0.7), Inches(5.0), Inches(11.9), Inches(0.5),
         size=18, color=NAVY, align=PP_ALIGN.CENTER)
add_text(s, "Total VLM API cost:  $5.28",
         Inches(0.7), Inches(5.7), Inches(11.9), Inches(0.5),
         size=20, bold=True, color=AMBER, align=PP_ALIGN.CENTER)
add_text(s, "Curation protocol fully documented in Appendix E of the paper.",
         Inches(0.7), Inches(6.5), Inches(11.9), Inches(0.4),
         size=13, color=GREY, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "Existing benchmarks like DreamBench++ measure average performance across "
    "diverse cases. That is good for ranking models but bad for finding where "
    "one specific model breaks. We wanted the opposite — a benchmark "
    "deliberately stacked with hard cases. So we built StressDoor: one hundred "
    "cases, organized along five difficulty axes. Twenty cases each: occlusion, "
    "viewpoint, geometric, lighting, and fine-detail. The way we built it: we "
    "used a vision-language model — Claude Sonnet four-point-six — to draft "
    "candidate cases by inspecting reference and scene image pairs. Then we "
    "reviewed every single candidate by hand before keeping it. Total API cost "
    "was five dollars and twenty-eight cents. Full curation protocol is in "
    "Appendix E of the paper. StressDoor is the apparatus that made everything "
    "else in this talk possible.",
    "Q: Could the VLM bias the case selection? — Yes — that is one reason every "
    "case got human review. The VLM only proposed; humans accepted or rejected."
)


# ============================================================
# Slide 5 — Finding 1: Mask collapse (figure2 dominates)
# ============================================================
s = add_blank()
title_bar(s, "Finding 1 — A preprocessing step destroys 22% of hard cases")

# Big callout on the right
add_card(s, Inches(10.4), Inches(1.5), Inches(2.5), Inches(2.0),
         fill=NAVY, border=NAVY)
add_text(s, "22 / 100",
         Inches(10.4), Inches(1.55), Inches(2.5), Inches(0.9),
         size=44, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
add_text(s, "byte-identical\nrenders",
         Inches(10.4), Inches(2.5), Inches(2.5), Inches(0.9),
         size=14, color=ICE, align=PP_ALIGN.CENTER)

# Figure 2 — mask collapse trace
s.shapes.add_picture(str(FIG_DIR / "figure2_mask_collapse.png"),
                     Inches(0.6), Inches(1.5),
                     width=Inches(9.5))

add_text(s, "5×5 binary erosion, 2 iterations  →  thin masks become empty  →  zero conditioning signal",
         Inches(0.6), Inches(6.4), Inches(12.1), Inches(0.5),
         size=15, color=GREY, align=PP_ALIGN.CENTER)
add_text(s, "Verified by swapping Sobel for a Haar wavelet — same pixels, same MD5 hash on 22 cases.",
         Inches(0.6), Inches(6.85), Inches(12.1), Inches(0.5),
         size=13, color=GREY, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "Inside AnyDoor's shape pathway, before any edge detection happens, the "
    "reference object's mask gets passed through something called a "
    "morphological erosion. An erosion is an operation that shrinks a binary "
    "mask by removing pixels from its boundary. AnyDoor applies a five-by-five "
    "erosion, twice. That strips eight pixels off the boundary of the mask. "
    "For thin objects — bicycle spokes, chair legs, narrow handles, heavily "
    "occluded items — that erosion erases the mask completely. The mask "
    "becomes empty. The downstream Sobel filter then operates on nothing. The "
    "diffusion generator receives a zero conditioning signal on the entire "
    "shape pathway, and it has no idea what shape the object should have. How "
    "do we know this happens in practice? We ran AnyDoor twice — once with "
    "the original Sobel filter, and once with a completely different edge "
    "detector, a multi-scale Haar wavelet decomposition. On twenty-two out of "
    "one hundred StressDoor cases, the rendered output was byte-identical. "
    "Same pixels. Same MD5 hash. The mask was already gone before either "
    "function ran.",
    "Q: Could AnyDoor authors fix this with one line? — Yes — they could remove "
    "or shrink the erosion. We did not try that fix because our goal was to "
    "characterize the bound, not patch it. Removing the erosion has its own "
    "consequences for training-time mask robustness."
)


# ============================================================
# Slide 6 — The 78% reach ceiling
# ============================================================
s = add_blank()
title_bar(s, "Implication — 78% reach ceiling for any spatial-domain HF-map method")

# Bar chart: 78 / 22 split
bar_left = Inches(1.0)
bar_top = Inches(2.5)
bar_width = Inches(11.3)
bar_height = Inches(1.6)

reach_w = bar_width * 78 // 100
unreach_w = bar_width - reach_w

reach = s.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                           bar_left, bar_top, reach_w, bar_height)
reach.fill.solid(); reach.fill.fore_color.rgb = NAVY
reach.line.color.rgb = NAVY
add_text(s, "78%   reachable", bar_left, bar_top, reach_w, bar_height,
         size=28, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

unreach = s.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                             bar_left + reach_w, bar_top, unreach_w, bar_height)
unreach.fill.solid(); unreach.fill.fore_color.rgb = AMBER
unreach.line.color.rgb = AMBER
add_text(s, "22%", bar_left + reach_w, bar_top, unreach_w, bar_height,
         size=28, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

add_text(s, "Mask already empty before the HF-map function runs",
         bar_left, bar_top + bar_height + Inches(0.2),
         bar_width, Inches(0.4),
         size=14, color=GREY, align=PP_ALIGN.RIGHT)

add_text(s,
         "Output identical for any function applied after erosion: Sobel, "
         "Haar wavelet, learned filter — anything.",
         Inches(1.0), Inches(5.4), Inches(11.3), Inches(0.5),
         size=18, color=NAVY, align=PP_ALIGN.CENTER)
add_text(s, "This is a mechanism-agnostic upper bound — the most durable finding in the paper.",
         Inches(1.0), Inches(6.1), Inches(11.3), Inches(0.5),
         size=15, color=GREY, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "Here is why that twenty-two number matters beyond just our wavelet "
    "experiment. If twenty-two cases have an empty mask going into the edge "
    "map, then any function downstream of that erosion — Sobel, wavelet, "
    "learned filter, anything — gets a zero tensor as input on those cases. "
    "Output is therefore identical regardless of the function. So the maximum "
    "fraction of StressDoor cases any spatial-domain shape-pathway intervention "
    "can ever affect is seventy-eight percent. Full stop. That is a "
    "mechanism-agnostic upper bound. We think this is the most durable finding "
    "in the paper. Anyone benchmarking shape-pathway interventions on thin "
    "objects without checking the mask post-erosion is reporting noise on "
    "twenty-two percent of their cases.",
    "Q: Does this 78% generalize beyond StressDoor? — The mechanism generalizes "
    "— it holds wherever masks are thin. The exact 22-out-of-100 number is "
    "StressDoor-specific."
)


# ============================================================
# Slide 7 — Finding 2: Metric-perception gap
# ============================================================
s = add_blank()
title_bar(s, "Finding 2 — The standard metric does not match what humans see")

# Big callouts: 0 / 2 / 6 / 1
cells = [
    ("0", "clear improvement", NAVY),
    ("2", "marginal-to-clear", AMBER),
    ("6", "sub-perceptual", RED),
    ("1", "scene transformation\n(not clean insertion)", GREY),
]
cell_w = Inches(2.7)
cell_h = Inches(2.4)
gap = Inches(0.25)
total_w = 4 * cell_w + 3 * gap
start_x = (SW - total_w) // 2
cell_y = Inches(1.7)
for i, (num, label, color) in enumerate(cells):
    x = start_x + i * (cell_w + gap)
    add_card(s, x, cell_y, cell_w, cell_h, fill=LIGHT_GREY, border=ICE)
    add_text(s, num, x, cell_y + Inches(0.2), cell_w, Inches(1.2),
             size=72, bold=True, color=color, align=PP_ALIGN.CENTER)
    add_text(s, label, x + Inches(0.2), cell_y + Inches(1.5),
             cell_w - Inches(0.4), Inches(0.8),
             size=14, color=GREY, align=PP_ALIGN.CENTER)

add_text(s, "9 hand-verified (case, intervention) pairs",
         Inches(0.7), Inches(4.4), Inches(11.9), Inches(0.4),
         size=14, color=GREY, align=PP_ALIGN.CENTER)

add_text(s,
         "Below baseline IHT ≈ 0.3, IHT lifts up to +0.171 are essentially invisible to the eye.",
         Inches(0.7), Inches(5.4), Inches(11.9), Inches(0.5),
         size=20, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(s,
         "DINO-Score measures feature-space similarity, not pixel-level identity.",
         Inches(0.7), Inches(6.1), Inches(11.9), Inches(0.5),
         size=15, color=GREY, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "The dominant evaluation metric in this field is called IHT. It is built "
    "on top of DINO-Score, which measures cosine similarity between DINOv2 "
    "features of the inserted region and the original reference object. We "
    "hand-checked nine intervention pairs by viewing the rendered images "
    "side-by-side at native resolution. Of the nine: zero showed unambiguously "
    "clear visible improvement, two were marginal-to-clear, six were "
    "sub-perceptual despite metric lifts as large as plus zero point one-seven-one, "
    "and one showed visible scene transformation but not clean object insertion. "
    "Across the verified pairs, a pattern emerged. Cases where the baseline IHT "
    "was below approximately zero point three produced metric improvements that "
    "were essentially invisible to the eye. Why does this happen? DINOv2 was "
    "trained for view-invariant patch-level discrimination, not pixel-level "
    "identity verification. An intervention can nudge the generation into a "
    "region of feature space that aligns with the reference embedding without "
    "producing a recognizable rendering of the actual object. The metric reads "
    "a partial match. The eye sees nothing.",
    "Q: Is nine pairs a small sample? — Yes — that is one of our limitations. "
    "We stratified across baseline IHT bands to extract a directional pattern, "
    "not a tight estimate. A larger structured study is on our future-work list."
)


# ============================================================
# Slide 8 — Finding 3: Non-additivity (figure3 dominates)
# ============================================================
s = add_blank()
title_bar(s, "Finding 3 — Stacking does not add: 26 / 11 / 63 split")

# Figure 3 on the left
s.shapes.add_picture(str(FIG_DIR / "figure3_scatter.png"),
                     Inches(0.4), Inches(1.4),
                     height=Inches(5.4))

# Right column: callouts + ratios
right_x = Inches(8.5)
add_text(s, "Synergy", right_x, Inches(1.6), Inches(4.4), Inches(0.5),
         size=18, bold=True, color=GREEN)
add_text(s, "26 cases", right_x, Inches(2.0), Inches(4.4), Inches(0.5),
         size=24, bold=True, color=NAVY)

add_text(s, "Saturation", right_x, Inches(2.7), Inches(4.4), Inches(0.5),
         size=18, bold=True, color=AMBER)
add_text(s, "11 cases", right_x, Inches(3.1), Inches(4.4), Inches(0.5),
         size=24, bold=True, color=NAVY)

add_text(s, "Destructive interference", right_x, Inches(3.8),
         Inches(4.4), Inches(0.5), size=18, bold=True, color=RED)
add_text(s, "63 cases", right_x, Inches(4.2), Inches(4.4), Inches(0.5),
         size=32, bold=True, color=NAVY)

# Two ratio rows
add_text(s, "Population-mean additivity ratios:", right_x, Inches(5.2),
         Inches(4.4), Inches(0.4), size=14, color=GREY)
add_text(s, "fusion + CFG:   r₁ = 0.47", right_x, Inches(5.6),
         Inches(4.4), Inches(0.4), size=15, bold=True, color=NAVY)
add_text(s, "LoRA + CFG:     r₂ = 0.86", right_x, Inches(5.95),
         Inches(4.4), Inches(0.4), size=15, bold=True, color=NAVY)
add_text(s, "(0.86 hides the case-level reality — Simpson's paradox)",
         right_x, Inches(6.4), Inches(4.4), Inches(0.4),
         size=12, color=GREY)
set_notes(
    s,
    "We ran two stacking experiments. In the first, we combined a feature-fusion "
    "intervention with a CFG schedule. The expected combined gain — if the two "
    "were additive — was plus zero point zero three two. The measured gain was "
    "plus zero point zero one five. Population-mean additivity ratio of zero "
    "point four-seven. So we are losing more than half of what we expected. "
    "The second experiment combined our LoRA viewpoint adapter with the CFG "
    "schedule. Population-mean ratio: zero point eight-six. That sounds "
    "near-additive. But look at the per-case breakdown. Twenty-six cases "
    "showed synergy. Eleven showed saturation. And sixty-three out of one "
    "hundred cases showed destructive interference — meaning the stack was "
    "actually worse than the better of the two interventions on its own. So "
    "the zero-point-eight-six population mean is what's called a Simpson's-paradox "
    "artifact: the average across all cases looks fine, but when you look case "
    "by case, most cases actually got worse. The takeaway is that the right "
    "unit of analysis for stacking studies is per-case, not population-mean.",
    "Q: Could this be a single-seed artifact? — The population means are likely "
    "stable across seeds. The 63% per-case figure carries roughly plus-or-minus "
    "ten percent uncertainty — it is on our limitations list."
)


# ============================================================
# Slide 9 — Intervention 1: DINO + CLIP fusion
# ============================================================
s = add_blank()
title_bar(s, "Intervention 1 — Pre-projection DINO + CLIP token fusion")

add_text(s,
         "Concatenate OpenCLIP patch tokens with DINOv2 patch tokens before the projector.",
         Inches(0.7), Inches(1.3), Inches(11.9), Inches(0.5),
         size=16, color=GREY, align=PP_ALIGN.CENTER)
add_text(s, "Mix by scalar weight w_dino — and the result is sharply asymmetric.",
         Inches(0.7), Inches(1.85), Inches(11.9), Inches(0.5),
         size=14, color=GREY, align=PP_ALIGN.CENTER)

# Two contrasting boxes
box_y = Inches(2.7)
box_w = Inches(5.6)
box_h = Inches(3.5)
left_x = Inches(0.9)
right_x = Inches(6.85)

# Win box (green)
win = add_card(s, left_x, box_y, box_w, box_h, fill=LIGHT_GREY, border=GREEN)
win.line.width = Pt(2.5)
add_text(s, "w_dino = 0.85", left_x, box_y + Inches(0.25), box_w, Inches(0.5),
         size=20, bold=True, color=GREEN, align=PP_ALIGN.CENTER)
add_text(s, "+0.016", left_x, box_y + Inches(0.9), box_w, Inches(1.4),
         size=72, bold=True, color=GREEN, align=PP_ALIGN.CENTER)
add_text(s, "overall IHT delta", left_x, box_y + Inches(2.3),
         box_w, Inches(0.5), size=15, color=GREY, align=PP_ALIGN.CENTER)
add_text(s, "Mostly DINO, a little CLIP — viable.",
         left_x, box_y + Inches(2.85), box_w, Inches(0.5),
         size=14, color=GREY, align=PP_ALIGN.CENTER)

# Catastrophic box (red)
cat = add_card(s, right_x, box_y, box_w, box_h, fill=LIGHT_GREY, border=RED)
cat.line.width = Pt(2.5)
add_text(s, "w_dino = 0.5", right_x, box_y + Inches(0.25), box_w, Inches(0.5),
         size=20, bold=True, color=RED, align=PP_ALIGN.CENTER)
add_text(s, "−0.070", right_x, box_y + Inches(0.9), box_w, Inches(1.4),
         size=72, bold=True, color=RED, align=PP_ALIGN.CENTER)
add_text(s, "overall IHT delta", right_x, box_y + Inches(2.3),
         box_w, Inches(0.5), size=15, color=GREY, align=PP_ALIGN.CENTER)
add_text(s, "Symmetric blend — catastrophic.",
         right_x, box_y + Inches(2.85), box_w, Inches(0.5),
         size=14, color=GREY, align=PP_ALIGN.CENTER)

add_text(s,
         "The projector was trained on DINO-only inputs; symmetric CLIP injection collapses identity.",
         Inches(0.7), Inches(6.5), Inches(11.9), Inches(0.5),
         size=14, color=GREY, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "AnyDoor's identity pathway only uses DINOv2. We added a second vision "
    "encoder — OpenCLIP — and concatenated its patch features with DINOv2's, "
    "then mixed them by a scalar weight before AnyDoor's projector. The "
    "intuition is that DINOv2 captures geometric and structural identity, CLIP "
    "captures semantic and color identity, and a blend might be a richer "
    "signal. The big surprise is the weight sensitivity. At w-dino equal zero "
    "point eight-five — mostly DINO, a little CLIP — the intervention gains "
    "plus zero point zero one-six on the IHT metric. At the symmetric w-dino "
    "equal zero point five — equal blend — it loses zero point zero seven-zero. "
    "That is a four-fold-larger drop than the gain at zero point eight-five. "
    "The projector was trained on DINO-only inputs and cannot tolerate "
    "symmetric injection of CLIP features without collapsing. We did not "
    "predict this, and it bounds the viable weight regime for this fusion strategy.",
    "Q: Did you sweep w_dino between 0.5 and 0.85? — We did not. Intermediate "
    "values 0.6, 0.7, 0.75, 0.9 are an explicit gap in our work. It is on the "
    "future-work list."
)


# ============================================================
# Slide 10 — Intervention 2: Rank-8 LoRA
# ============================================================
s = add_blank()
title_bar(s, "Intervention 2 — Rank-8 LoRA on DINOv2 terminal blocks (36–39)")

# Spec strip
specs = [
    ("~195k", "trainable params"),
    ("1.1B", "frozen base"),
    ("197", "multi-view pairs"),
    ("~10 min", "A100 training"),
]
spec_w = Inches(2.85)
spec_h = Inches(1.4)
spec_y = Inches(1.6)
total_w = 4 * spec_w + 3 * Inches(0.18)
start_x = (SW - total_w) // 2
for i, (num, label) in enumerate(specs):
    x = start_x + i * (spec_w + Inches(0.18))
    add_card(s, x, spec_y, spec_w, spec_h, fill=LIGHT_GREY, border=ICE)
    add_text(s, num, x, spec_y + Inches(0.2), spec_w, Inches(0.7),
             size=28, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_text(s, label, x, spec_y + Inches(0.95), spec_w, Inches(0.4),
             size=12, color=GREY, align=PP_ALIGN.CENTER)

# Two key result numbers
res_y = Inches(3.5)
res_h = Inches(2.1)
left_x = Inches(1.0)
right_x = Inches(7.0)
res_w = Inches(5.3)

box1 = add_card(s, left_x, res_y, res_w, res_h, fill=LIGHT_GREY, border=ICE)
add_text(s, "+0.012", left_x, res_y + Inches(0.2), res_w, Inches(1.0),
         size=52, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(s, "viewpoint axis  (standalone)",
         left_x, res_y + Inches(1.3), res_w, Inches(0.5),
         size=15, color=GREY, align=PP_ALIGN.CENTER)

box2 = add_card(s, right_x, res_y, res_w, res_h, fill=LIGHT_GREY, border=GREEN)
box2.line.width = Pt(2.0)
add_text(s, "+0.027", right_x, res_y + Inches(0.2), res_w, Inches(1.0),
         size=52, bold=True, color=GREEN, align=PP_ALIGN.CENTER)
add_text(s, "viewpoint axis  (stacked with CFG)",
         right_x, res_y + Inches(1.3), res_w, Inches(0.5),
         size=15, color=GREY, align=PP_ALIGN.CENTER)
add_text(s, "Largest viewpoint lift in the project",
         right_x, res_y + Inches(1.7), res_w, Inches(0.4),
         size=12, bold=True, color=GREEN, align=PP_ALIGN.CENTER)

add_text(s, "Honest caveat: −82.5% loss on training pool vs −40.7% on held-out — partial memorization is real.",
         Inches(0.7), Inches(6.4), Inches(11.9), Inches(0.5),
         size=13, color=GREY, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "Second intervention. A LoRA — low-rank adapter — is a tiny add-on neural "
    "network you bolt onto a frozen large model to teach it new behavior cheaply. "
    "Instead of fine-tuning all one-point-one billion parameters of DINOv2, we "
    "trained roughly one hundred ninety-five thousand rank-eight LoRA factors on "
    "just the final four attention blocks. The training data was a hundred "
    "ninety-seven multi-view image pairs — same object, different angle — and the "
    "objective was to make those views land close in feature space. Training "
    "took about ten minutes on one A100. Standalone, the adapter gains plus "
    "zero point zero one-two on the viewpoint axis. Stacked with the CFG "
    "schedule, plus zero point zero two-seven — the largest viewpoint lift in "
    "the entire project. One honest caveat: the adapter shows a generalization "
    "gap. Loss drops eighty-two-point-five percent on the training pool but "
    "only forty point seven percent on held-out objects. Partial memorization "
    "is real and the held-out number is the honest measure.",
    "Q: Why blocks 36 to 39 specifically? — Hypothesis that viewpoint-invariant "
    "identity coalesces in late ViT layers. We did not ablate alternate block "
    "ranges — that is also future work."
)


# ============================================================
# Slide 11 — The best visual result (figure4)
# ============================================================
s = add_blank()
title_bar(s, "Lighting_002 — baseline → LoRA + CFG stack")

s.shapes.add_picture(str(FIG_DIR / "figure4_fingerprint.png"),
                     Inches(1.5), Inches(1.4),
                     height=Inches(4.6))

# Caption row with IHT numbers
add_text(s, "baseline IHT 0.578",
         Inches(1.0), Inches(6.1), Inches(5.5), Inches(0.5),
         size=18, color=NAVY, align=PP_ALIGN.CENTER)
add_text(s, "→",
         Inches(6.3), Inches(6.1), Inches(0.7), Inches(0.5),
         size=20, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(s, "stack IHT 0.655   (+0.077)",
         Inches(6.8), Inches(6.1), Inches(5.5), Inches(0.5),
         size=18, bold=True, color=GREEN, align=PP_ALIGN.CENTER)

add_text(s,
         "Both renderings sit above the 0.3 perceptibility threshold — this is a visible improvement, not a feature-space artifact.",
         Inches(0.7), Inches(6.7), Inches(11.9), Inches(0.4),
         size=13, color=GREY, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "Here is the figure-four case from the paper. The reference object is a "
    "grey-and-white sloth plushie. The scene is a desk. The baseline rendering "
    "on the left is recognizable but soft. The LoRA-plus-CFG stack on the "
    "right shows a more saturated grey body, crisper dark eye-mask markings, "
    "and a more defined white belly. Plus zero point zero seven-seven on IHT. "
    "We chose this case because both the baseline and the stack sit above our "
    "perceptibility threshold of zero point three — so this lift is a visible "
    "quality improvement on an already-recognizable insertion, not a "
    "sub-perceptual feature-space shift. LoRA-only on this case produces a "
    "barely measurable plus-zero-point-zero-one-zero, visually indistinguishable "
    "from baseline. The visible improvement comes from the stack, not from "
    "LoRA alone — which is consistent with the non-additivity finding two "
    "slides ago.",
    "Q: Did you cherry-pick this case? — We selected lighting_002 from a "
    "ten-case candidate gallery as the visually clearest example of the stack "
    "effect. Selection rationale is documented in §7.3 of the paper. The other "
    "nine candidates produced the same directional improvement at smaller "
    "magnitudes — lighting_002 was chosen because the visible difference is "
    "unambiguous, not because it was the only case where the stack helped."
)


# ============================================================
# Slide 12 — What we did NOT do
# ============================================================
s = add_blank()
title_bar(s, "Limitations — what we did NOT do")

limitations = [
    ("Single-seed runs",
     "no cross-seed variance on any number"),
    ("Only StressDoor",
     "no DreamBench++, Add-it, or DSH-Bench"),
    ("No human-preference study",
     "9-pair spot-check is what we managed"),
    ("No OmniPaint baseline",
     "compute-budget constraint"),
    ("LoRA partial memorization",
     "−82.5% training pool vs −40.7% held-out"),
    ("Fusion weight sweep gap",
     "0.5 and 0.85 tested; intermediate values not"),
]
# 2-column layout
col_w = Inches(5.9)
row_h = Inches(1.3)
gap_x = Inches(0.3)
gap_y = Inches(0.15)
left = Inches(0.6)
top0 = Inches(1.5)
for idx, (head, body) in enumerate(limitations):
    col = idx % 2
    row = idx // 2
    x = left + col * (col_w + gap_x)
    y = top0 + row * (row_h + gap_y)
    add_card(s, x, y, col_w, row_h, fill=LIGHT_GREY, border=ICE)
    add_text(s, head, x + Inches(0.3), y + Inches(0.15),
             col_w - Inches(0.6), Inches(0.5),
             size=18, bold=True, color=NAVY)
    add_text(s, body, x + Inches(0.3), y + Inches(0.65),
             col_w - Inches(0.6), Inches(0.6),
             size=14, color=GREY)

add_text(s, "The mask-collapse mechanism is mechanism-agnostic — it does not depend on a multi-seed study.",
         Inches(0.7), Inches(6.7), Inches(11.9), Inches(0.4),
         size=13, color=GREY, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "Six honest limitations. One — every result you have seen is single-seed. "
    "We do not have cross-seed variance. Two — we tested only on StressDoor. "
    "Generalization to DreamBench-plus-plus or other benchmarks is not "
    "established. Three — fully automated evaluation. Our human verification "
    "is a nine-pair spot-check, not a structured study. Four — we did not "
    "benchmark OmniPaint, the most natural alternative baseline; reproducing "
    "its training pipeline was outside our compute budget. Five — the LoRA "
    "generalization gap I mentioned earlier. Six — we tested w-dino at zero "
    "point five and zero point eight-five but nothing in between. We do not "
    "consider these limitations to undermine the diagnostic findings — the "
    "mask-collapse mechanism, in particular, is mechanism-agnostic and does "
    "not depend on a multi-seed study. But the per-case interference rates "
    "and the perceptibility threshold both have honest uncertainty bands.",
    "Q: Which one matters most? — Single-seed. The 63% destructive-interference "
    "figure carries roughly plus-or-minus ten percent across additional seeds, "
    "by our own estimate."
)


# ============================================================
# Slide 13 — What's next
# ============================================================
s = add_blank()
title_bar(s, "Future work — five next steps in priority order")

steps = [
    ("1", "Multi-seed validation",
     "tightens the most-cited per-case numbers"),
    ("2", "Cross-benchmark validation",
     "DreamBench++, Add-it Affordance, DSH-Bench"),
    ("3", "Human evaluation or VLM-as-judge",
     "directly tests the perceptibility threshold"),
    ("4", "Fusion weight sweep",
     "w_dino values 0.6, 0.7, 0.75, 0.9"),
    ("5", "OmniPaint baseline",
     "the missing comparator most likely to be flagged"),
]
row_h = Inches(0.85)
top_y = Inches(1.4)
gap_y = Inches(0.12)
for i, (num, head, body) in enumerate(steps):
    y = top_y + i * (row_h + gap_y)
    # Numbered circle
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL,
                              Inches(0.6), y + Inches(0.05),
                              Inches(0.75), Inches(0.75))
    circ.fill.solid(); circ.fill.fore_color.rgb = NAVY
    circ.line.fill.background()
    add_text(s, num, Inches(0.6), y + Inches(0.05),
             Inches(0.75), Inches(0.75),
             size=22, bold=True, color=WHITE,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    # Heading + body
    add_text(s, head, Inches(1.55), y + Inches(0.05),
             Inches(11.0), Inches(0.45),
             size=20, bold=True, color=NAVY)
    add_text(s, body, Inches(1.55), y + Inches(0.45),
             Inches(11.0), Inches(0.4),
             size=14, color=GREY)

add_text(s, "This is what is missing, not what is planned.",
         Inches(0.7), Inches(6.85), Inches(11.9), Inches(0.4),
         size=14, bold=True, color=GREY, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "Five next steps in priority order. Multi-seed validation is first because "
    "it directly tightens the most-cited per-case numbers in the paper. "
    "Cross-benchmark validation is second — the mask-collapse mechanism likely "
    "generalizes, but the per-case interference rates may not. Human "
    "evaluation, or alternatively VLM-as-judge automation, would directly test "
    "the perceptibility threshold rather than relying on our nine-pair "
    "spot-check. Sweeping the fusion weight between zero point five and zero "
    "point eight-five would identify the actual transition point. And finally "
    "OmniPaint, the missing baseline most likely to be raised by reviewers. "
    "This is what is missing, not what is planned.",
    "Q: Will you actually do any of these? — Honestly — depends on whether this "
    "becomes a NeurIPS submission or stays a class project. The multi-seed and "
    "cross-benchmark items are the cheapest and most useful starting points."
)


# ============================================================
# Slide 14 — Closing + Q&A
# ============================================================
s = add_blank(NAVY)
add_text(s, "Questions?",
         Inches(0.5), Inches(2.6), Inches(12.3), Inches(1.6),
         size=72, bold=True, color=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
add_text(s,
         "Diagnostic, not a new SOTA — and that's the point.",
         Inches(0.5), Inches(4.5), Inches(12.3), Inches(0.8),
         size=22, color=ICE, align=PP_ALIGN.CENTER)
add_text(s, "Omar Bahaeldin Abdalla and team",
         Inches(0.5), Inches(6.6), Inches(12.3), Inches(0.4),
         size=12, color=ICE, align=PP_ALIGN.CENTER)
set_notes(
    s,
    "One-line takeaway. This is a diagnostic paper, not a 'we built a better "
    "AnyDoor' paper. The mask-collapse bound, the metric-perception gap, and "
    "the non-additivity finding are what we contribute. The two interventions "
    "are positive-direction probes inside those constraints, not the headline. "
    "Thank you. Happy to take questions.",
    "ANTICIPATED Q&A:\n\n"
    "Q: Why didn't you just remove AnyDoor's erosion?\n"
    "A: Removing the erosion has consequences for training-time mask "
    "robustness — AnyDoor uses random dilation and erosion as a training "
    "augmentation, and changing inference-time behavior can break that "
    "contract. Our goal was to characterize the bound, not to patch it. "
    "Patching would have been a one-line code change that produces a "
    "different research question.\n\n"
    "Q: Is the LoRA actually generalizing, or just memorizing?\n"
    "A: Partial memorization is real. Loss drops eighty-two-point-five percent "
    "on the training pool but only forty point seven percent on twelve held-out "
    "unseen objects. The held-out number is the honest one. The +0.027 "
    "viewpoint lift was measured on StressDoor, which is a third independent "
    "set, so the numbers we present do reflect generalization beyond "
    "memorization — just less than the training-pool numbers might suggest.\n\n"
    "Q: Have you compared to OmniPaint?\n"
    "A: No. OmniPaint came out at ICCV 2025 and is a direct AnyDoor "
    "comparator. Reproducing its training pipeline was outside our compute "
    "budget. It is on our future-work list and is the missing baseline most "
    "likely to be flagged by reviewers.\n\n"
    "Q: Why didn't you do a human evaluation study?\n"
    "A: Time and resource constraints in a class project. The nine-pair "
    "spot-check is what we managed to do carefully. We acknowledge a larger "
    "structured human study — or VLM-as-judge automation — is the "
    "highest-priority extension. Our 0.3 threshold is directional, not a "
    "tight point estimate."
)


# ============================================================
# Save
# ============================================================
prs.save(OUT)
print(f"WROTE: {OUT}")
print(f"slides: {len(prs.slides)}")
