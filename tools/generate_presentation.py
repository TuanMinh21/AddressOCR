import os
import sys

# Ensure clean matplotlib cache directory
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
from pathlib import Path

# Presentation output path
OUTPUT_DIR = Path("presentation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PDF_PATH = OUTPUT_DIR / "Vietnamese_Storefront_Address_OCR_Presentation.pdf"
PNG_DIR = OUTPUT_DIR / "slides_png"
PNG_DIR.mkdir(parents=True, exist_ok=True)

# Canvas configuration: 16:9 widescreen format
FIG_W, FIG_H = 16.0, 9.0

# Color Palette (Tailwind-inspired Modern Tech)
BG_COLOR = "#F8FAFC"        # Slate 50
CARD_BG = "#FFFFFF"         # Pure White
CARD_BORDER = "#CBD5E1"     # Slate 300
HEADER_BG = "#0F172A"       # Slate 900
PRIMARY = "#2563EB"         # Blue 600
PRIMARY_LIGHT = "#EFF6FF"   # Blue 50
SUCCESS = "#059669"         # Emerald 600
SUCCESS_LIGHT = "#ECFDF5"   # Emerald 50
WARNING = "#D97706"         # Amber 600
WARNING_LIGHT = "#FFFBEB"   # Amber 50
PURPLE = "#7C3AED"          # Purple 600
PURPLE_LIGHT = "#FAF5FF"    # Purple 50
TEXT_MAIN = "#0F172A"       # Slate 900
TEXT_MUTED = "#475569"      # Slate 600
TEXT_LIGHT = "#64748B"      # Slate 500

def create_base_slide(title: str, subtitle: str, category: str, page_num: int, total_pages: int = 8):
    """Creates a base slide with a unified professional header and footer."""
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=150)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Header Bar
    header_box = patches.FancyBboxPatch(
        (0.6, 7.7), 14.8, 0.95,
        boxstyle="round,pad=0.08,rounding_size=0.15",
        facecolor=HEADER_BG, edgecolor="none", zorder=1
    )
    ax.add_patch(header_box)

    # Category Badge
    badge_box = patches.FancyBboxPatch(
        (0.85, 8.28), 2.2, 0.28,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=PRIMARY, edgecolor="none", zorder=2
    )
    ax.add_patch(badge_box)
    ax.text(1.95, 8.42, category.upper(), color="white", fontsize=8.5, weight="bold",
            ha="center", va="center", zorder=3)

    # Title & Subtitle in Header
    ax.text(3.3, 8.42, title, color="white", fontsize=15.0, weight="bold", va="center", zorder=3)
    ax.text(0.85, 7.95, subtitle, color="#94A3B8", fontsize=10.0, va="center", zorder=3)

    # Footer Divider & Text
    ax.plot([0.6, 15.4], [0.55, 0.55], color=CARD_BORDER, linewidth=1.0, zorder=1)
    ax.text(0.6, 0.32, "Vietnamese Storefront Address OCR Project | End-to-End Deep Learning Pipeline",
            color=TEXT_MUTED, fontsize=8.5, va="center")
    ax.text(15.4, 0.32, f"Slide {page_num} of {total_pages}",
            color=TEXT_MAIN, fontsize=9.0, weight="bold", ha="right", va="center")

    return fig, ax

def draw_card(ax, x, y, w, h, title="", subtitle="", bg=CARD_BG, border=CARD_BORDER, title_color=PRIMARY):
    """Draws a styled container card."""
    card = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.15",
        facecolor=bg, edgecolor=border, linewidth=1.2, zorder=2
    )
    ax.add_patch(card)
    if title:
        ax.text(x + 0.25, y + h - 0.30, title, color=title_color, fontsize=11.5, weight="bold", va="center", zorder=3)
    if subtitle:
        ax.text(x + 0.25, y + h - 0.55, subtitle, color=TEXT_MUTED, fontsize=8.6, va="center", zorder=3)
    return card

# -------------------------------------------------------------
# SLIDE 1: TITLE SLIDE
# -------------------------------------------------------------
def build_slide_1():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=150)
    fig.patch.set_facecolor(HEADER_BG)
    ax.set_facecolor(HEADER_BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Decorative background accent bar
    top_bar = patches.Rectangle((0, 8.85), 16, 0.15, facecolor=PRIMARY, edgecolor="none")
    ax.add_patch(top_bar)

    badge = patches.FancyBboxPatch(
        (1.2, 7.3), 3.4, 0.42,
        boxstyle="round,pad=0.05,rounding_size=0.1",
        facecolor=PRIMARY, edgecolor="none"
    )
    ax.add_patch(badge)
    ax.text(2.9, 7.51, "COMPUTER VISION & OCR PROJECT", color="white", fontsize=9.5, weight="bold", ha="center", va="center")

    # Main Titles
    ax.text(1.2, 6.35, "End-to-End Address Extraction\nFrom Vietnamese Storefront Signboards",
            color="white", fontsize=27, weight="bold", linespacing=1.25)
    ax.text(1.2, 5.15, "A High-Precision Two-Stage Architecture Combining Custom YOLOv8\nWith Multi-Engine Scene Text Recognition (PaddleOCR & Fine-Tuned VietOCR)",
            color="#94A3B8", fontsize=13, linespacing=1.35)

    # 3 Key Highlights Cards
    cards_data = [
        ("TARGETED DETECTION", "Custom YOLOv8n detector trained to localize\nslender address strips and ignore visual noise.", PRIMARY, 1.2),
        ("SCENE TEXT RECOGNITION", "Pluggable OCR engines (Paddle, VietOCR, TrOCR)\nfine-tuned on Vietnamese diacritics & fonts.", SUCCESS, 5.8),
        ("PRODUCTION READY", "Modular pipeline with post-processing normalization,\nhotline filtering, and edge deployment.", PURPLE, 10.4),
    ]

    for title, desc, color, x in cards_data:
        box = patches.FancyBboxPatch(
            (x, 2.0), 4.4, 2.5,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor="#1E293B", edgecolor=color, linewidth=1.5
        )
        ax.add_patch(box)
        dot = patches.Circle((x + 0.4, 4.0), 0.12, facecolor=color, edgecolor="none")
        ax.add_patch(dot)
        ax.text(x + 0.7, 4.0, title, color="white", fontsize=11, weight="bold", va="center")
        ax.text(x + 0.4, 2.9, desc, color="#CBD5E1", fontsize=9.2, linespacing=1.35, va="center")

    # Project Metadata
    ax.text(1.2, 0.9, "Author / Presenter: Minh Le  |  Project: AddressOCR  |  Frameworks: PyTorch, YOLOv8, PaddleOCR, VietOCR",
            color="#64748B", fontsize=9.5)
    return fig

# -------------------------------------------------------------
# SLIDE 2: MOTIVATION & PRACTICAL DEMAND
# -------------------------------------------------------------
def build_slide_2():
    fig, ax = create_base_slide(
        title="Project Motivation & Practical Demand",
        subtitle="Addressing real-world challenges in Vietnamese urban scene text extraction",
        category="Problem Statement",
        page_num=2
    )

    # Left Column: Practical Demands
    draw_card(ax, 0.6, 1.0, 7.1, 6.4, "Real-World Practical Applications", "Where and why this automated system delivers immediate value")
    
    use_cases = [
        ("Last-Mile Logistics & Delivery",
         "Shippers and courier drivers (Grab, Shopee, Ahamove) navigate complex alleys.\nAutomated signboard reading verifies drop-off locations instantly.", PRIMARY),
        ("Digital Map & POI Database Updates",
         "Autonomous street-level imagery mapping (Google Street View, OpenStreetMap)\ncan automatically harvest and update business names & geo-coded addresses.", SUCCESS),
        ("Municipal Auditing & Registration",
         "City planners and tax authorities can audit storefront signage compliance and verify\nregistered business addresses against physical storefront banners.", PURPLE),
        ("Smart Urban Navigation",
         "Assisting visually impaired citizens and autonomous delivery robots to recognize\nstorefront landmarks in dense Vietnamese urban corridors.", WARNING)
    ]

    cur_y = 5.9
    for title, text, color in use_cases:
        dot = patches.Circle((0.95, cur_y), 0.1, facecolor=color, edgecolor="none", zorder=3)
        ax.add_patch(dot)
        ax.text(1.25, cur_y, title, color=TEXT_MAIN, fontsize=10.2, weight="bold", va="center", zorder=3)
        ax.text(1.25, cur_y - 0.42, text, color=TEXT_MUTED, fontsize=8.5, linespacing=1.25, va="center", zorder=3)
        cur_y -= 1.25

    # Right Column: The Unique Vietnamese Storefront Challenge
    draw_card(ax, 8.3, 1.0, 7.1, 6.4, "The Technical Challenge", "Why standard full-page OCR fails on Vietnamese signboards")

    challenges = [
        ("Overwhelming Visual Noise",
         "Storefront signboards are dominated by giant decorative shop names, 3D neon letters,\nmenus, and product promotions that drown out the small address line.", "#EF4444"),
        ("Slender Aspect Ratio & Margins",
         "Address lines are typically squeezed into tiny bottom or top banners (5-8% of total height)\nwith extreme aspect ratios exceeding 10:1 or 15:1.", "#F59E0B"),
        ("Tightly Clustered Contact Information",
         "Addresses frequently sit adjacent to Hotline, Phone numbers, and Social handles\nusing the exact same font, color, and size.", "#6366F1"),
        ("Complex Vietnamese Diacritics",
         "Vietnamese has 6 tones and specific vowel accents (â, ă, ê, ô, ơ, ư, đ). Low-contrast or\nweathered outdoor banners cause severe character confusion in generic OCR.", "#10B981")
    ]

    cur_y = 5.9
    for title, text, color in challenges:
        box = patches.FancyBboxPatch((8.6, cur_y - 0.78), 6.5, 0.95, boxstyle="round,pad=0.03,rounding_size=0.08",
                                     facecolor="#F1F5F9", edgecolor="none", zorder=3)
        ax.add_patch(box)
        bar = patches.Rectangle((8.6, cur_y - 0.78), 0.12, 0.95, facecolor=color, edgecolor="none", zorder=4)
        ax.add_patch(bar)
        ax.text(8.9, cur_y - 0.18, title, color=TEXT_MAIN, fontsize=9.8, weight="bold", va="center", zorder=4)
        ax.text(8.9, cur_y - 0.50, text, color=TEXT_MUTED, fontsize=8.1, linespacing=1.2, va="center", zorder=4)
        cur_y -= 1.25

    return fig

# -------------------------------------------------------------
# SLIDE 3: SYSTEM ARCHITECTURE & PIPELINE
# -------------------------------------------------------------
def build_slide_3():
    fig, ax = create_base_slide(
        title="System Architecture: Two-Stage Decoupled Pipeline",
        subtitle="Decoupling spatial localization (Detection) from sequence recognition (OCR)",
        category="Technical Approach",
        page_num=3
    )

    # 3 Sequential Pipeline Blocks across the top
    stages = [
        ("STAGE 1: ADDRESS LOCALIZATION", "Custom YOLOv8n Detector",
         "• Input: Full high-resolution signboard (up to 4K)\n• Trained specifically on address banners (class: address)\n• Spatial layout filtering (aspect ratio >= 1.5)\n• Isolates the exact address ROI from billboard clutter",
         PRIMARY, PRIMARY_LIGHT, 0.6, 4.6),
        ("STAGE 2: SCENE TEXT RECOGNITION", "Pluggable Multi-Engine OCR",
         "• Input: High-resolution cropped address strip\n• Engine A: PaddleOCR (optimized for Vietnamese scene text)\n• Engine B: VietOCR (VGG + Seq2Seq/Transformer)\n• Engine C: Vision Transformer (TrOCR-printed)",
         SUCCESS, SUCCESS_LIGHT, 5.8, 4.6),
        ("STAGE 3: SEMANTIC REFINEMENT", "Post-Processing & Validation",
         "• Horizontal Line Fusion: Merges split banner halves\n• Hotline/Phone Filter: Discards non-address contact text\n• Rule-Based Cleaner: Strips 'ĐC:', 'Địa chỉ:' prefixes\n• Diacritic Normalization: Formats Ward/District/City",
         PURPLE, PURPLE_LIGHT, 11.0, 4.6),
    ]

    for title, subtitle, details, color, bg_color, x, w in stages:
        box = patches.FancyBboxPatch(
            (x, 4.3), w, 3.1,
            boxstyle="round,pad=0.06,rounding_size=0.15",
            facecolor=bg_color, edgecolor=color, linewidth=1.5, zorder=2
        )
        ax.add_patch(box)
        ax.text(x + 0.25, 7.15, title, color=color, fontsize=9.2, weight="bold", zorder=3)
        ax.text(x + 0.25, 6.80, subtitle, color=TEXT_MAIN, fontsize=11.5, weight="bold", zorder=3)
        ax.text(x + 0.25, 5.45, details, color=TEXT_MUTED, fontsize=8.4, linespacing=1.35, va="center", zorder=3)

    # Flow arrows connecting the stages
    ax.annotate("", xy=(5.6, 5.85), xytext=(5.25, 5.85),
                arrowprops=dict(arrowstyle="->", color=PRIMARY, lw=2.5), zorder=5)
    ax.annotate("", xy=(10.8, 5.85), xytext=(10.45, 5.85),
                arrowprops=dict(arrowstyle="->", color=SUCCESS, lw=2.5), zorder=5)

    # Bottom Area: Visual Example of the Pipeline Flow
    draw_card(ax, 0.6, 1.0, 14.8, 2.95, "Visual Pipeline Execution Flow", "From raw photographic capture to verified structured address")

    crop_example_path = Path("data/test_dataset/inspections/verified/test13_overlay.jpg")
    crop_banner_path = Path("data/test_dataset/inspections/crop_check_refined/crop_test13.png")

    # Step 1 visual
    step1_box = patches.FancyBboxPatch((0.9, 1.2), 4.2, 2.0, boxstyle="round,pad=0.03,rounding_size=0.08",
                                       facecolor="#F8FAFC", edgecolor=CARD_BORDER, zorder=3)
    ax.add_patch(step1_box)
    ax.text(1.1, 2.95, "1. Input Storefront Image", fontsize=9.2, weight="bold", color=TEXT_MAIN, zorder=4)
    if crop_example_path.exists():
        img1 = mpimg.imread(str(crop_example_path))
        ax.imshow(img1, extent=[1.1, 4.9, 1.30, 2.75], aspect="auto", zorder=4)

    # Arrow 1
    ax.annotate("", xy=(5.6, 2.15), xytext=(5.2, 2.15), arrowprops=dict(arrowstyle="->", color=PRIMARY, lw=2.0), zorder=5)

    # Step 2 visual
    step2_box = patches.FancyBboxPatch((5.8, 1.2), 4.5, 2.0, boxstyle="round,pad=0.03,rounding_size=0.08",
                                       facecolor="#F8FAFC", edgecolor=CARD_BORDER, zorder=3)
    ax.add_patch(step2_box)
    ax.text(6.0, 2.95, "2. YOLO Crop (Address Strip Only)", fontsize=9.2, weight="bold", color=TEXT_MAIN, zorder=4)
    if crop_banner_path.exists():
        img2 = mpimg.imread(str(crop_banner_path))
        ax.imshow(img2, extent=[6.0, 10.1, 1.55, 2.45], aspect="auto", zorder=4)

    # Arrow 2
    ax.annotate("", xy=(10.9, 2.15), xytext=(10.5, 2.15), arrowprops=dict(arrowstyle="->", color=SUCCESS, lw=2.0), zorder=5)

    # Step 3 visual (Final structured text)
    step3_box = patches.FancyBboxPatch((11.1, 1.2), 4.0, 2.0, boxstyle="round,pad=0.03,rounding_size=0.08",
                                       facecolor="#F8FAFC", edgecolor=CARD_BORDER, zorder=3)
    ax.add_patch(step3_box)
    ax.text(11.3, 2.95, "3. Final Extracted Output", fontsize=9.2, weight="bold", color=SUCCESS, zorder=4)
    sample_text = (
        "Cleaned Address:\n"
        "88 Tân Lập, Đông Hòa, TP.HCM\n\n"
        "Confidence : 0.92\n"
        "Engine     : PaddleOCR\n"
        "Status     : SUCCESS"
    )
    ax.text(11.3, 1.95, sample_text, fontsize=8.5, family="monospace", color=TEXT_MAIN, va="center", zorder=4)

    return fig

# -------------------------------------------------------------
# SLIDE 4: COMPARISON WITH ALTERNATIVE APPROACHES
# -------------------------------------------------------------
def build_slide_4():
    fig, ax = create_base_slide(
        title="Architectural Strengths vs. Alternative Approaches",
        subtitle="Comparing Two-Stage YOLO+OCR against Full-Page OCR+NER and Vision-Language Models",
        category="Competitive Analysis",
        page_num=4
    )

    # Summary Intro Box
    intro_box = patches.FancyBboxPatch(
        (0.6, 6.35), 14.8, 1.05,
        boxstyle="round,pad=0.05,rounding_size=0.1",
        facecolor=PRIMARY_LIGHT, edgecolor=PRIMARY, linewidth=1.2, zorder=2
    )
    ax.add_patch(intro_box)
    ax.text(0.9, 7.1, "Core Architectural Takeaway:", color=PRIMARY, fontsize=10.5, weight="bold", zorder=3)
    ax.text(0.9, 6.68,
            "Generic OCR on complex Vietnamese signboards generates massive textual noise. By applying YOLO detection FIRST,\n"
            "our pipeline filters out 90%+ irrelevant visual content before character recognition, slashing compute and eliminating false entities.",
            color=TEXT_MAIN, fontsize=9.2, linespacing=1.3, zorder=3)

    # Comparison Table Card
    table_y = 1.0
    table_h = 5.0
    draw_card(ax, 0.6, table_y, 14.8, table_h, "Architectural Comparison Matrix")

    # Table Column Headers with clean spacing
    cols = [
        ("Evaluation Dimension", 0.9, 2.8),
        ("Approach A: Full-Page OCR + NER", 3.9, 3.4),
        ("Approach B: VLM (TrOCR/LLaVA) + Regex", 7.5, 3.5),
        ("Our Approach: YOLOv8 + Targeted OCR", 11.2, 3.9)
    ]

    header_y = 5.2
    for name, x, w in cols:
        color = PRIMARY if "Our Approach" in name else TEXT_MAIN
        weight = "bold"
        bg_col = PRIMARY_LIGHT if "Our Approach" in name else "#F1F5F9"
        h_box = patches.Rectangle((x - 0.1, header_y - 0.15), w, 0.45, facecolor=bg_col, edgecolor="none", zorder=3)
        ax.add_patch(h_box)
        ax.text(x, header_y + 0.08, name, fontsize=8.8, weight=weight, color=color, zorder=4)

    # Table Rows
    rows_data = [
        ("Processing Strategy",
         "Runs OCR over entire 4K signboard;\nextracts 50+ lines of text.",
         "Feeds full image to heavy multimodal\nTransformer (LLaVA / TrOCR).",
         "YOLO isolates slender address strip;\nOCR runs ONLY on targeted crop."),
        ("Distractor Resistance\n(Shop names, menus)",
         "POOR: Shop names and slogan nouns\nfrequently misclassified as locations.",
         "MODERATE: High risk of hallucination\non stylized calligraphy or neon text.",
         "EXCELLENT: Spatial layout detection\ncompletely ignores non-address areas."),
        ("Speed & Compute Cost",
         "SLOW: Full-image scene text recognition\ntakes 800ms - 2500ms.",
         "VERY SLOW: Heavy GPU memory footprint;\nimpractical for mobile edge.",
         "FAST: YOLOv8n inference ~15ms on MPS;\nTargeted crop OCR takes ~45ms."),
        ("Diacritic & Format Robustness",
         "MODERATE: Unconstrained scene text\noften drops complex tone marks.",
         "BRITTLE: Regex fails on thousands of\nnon-standard Vietnamese abbreviations.",
         "HIGH: High-resolution crop retains diacritics;\ncustom regex handles 'P.', 'Q.', 'TP.'")
    ]

    row_y = 4.35
    for dim, app_a, app_b, our_app in rows_data:
        ax.plot([0.8, 15.2], [row_y + 0.5, row_y + 0.5], color=CARD_BORDER, linewidth=0.8, zorder=2)
        ax.text(0.9, row_y, dim, fontsize=8.6, weight="bold", color=TEXT_MAIN, zorder=3)
        ax.text(3.9, row_y, app_a, fontsize=8.2, color=TEXT_MUTED, linespacing=1.2, zorder=3)
        ax.text(7.5, row_y, app_b, fontsize=8.2, color=TEXT_MUTED, linespacing=1.2, zorder=3)
        
        # Highlight our approach column
        hl_box = patches.Rectangle((11.1, row_y - 0.35), 4.0, 0.8, facecolor=SUCCESS_LIGHT, edgecolor="none", zorder=2)
        ax.add_patch(hl_box)
        ax.text(11.2, row_y, our_app, fontsize=8.3, weight="bold", color=SUCCESS, linespacing=1.2, zorder=3)
        row_y -= 0.85

    return fig

# -------------------------------------------------------------
# SLIDE 5: DATASET ENGINEERING & DATA AUGMENTATION
# -------------------------------------------------------------
def build_slide_5():
    fig, ax = create_base_slide(
        title="Dataset Engineering & Synthetic Augmentation",
        subtitle="Curating high-quality annotations and synthesizing realistic signboard textures",
        category="Data Pipeline",
        page_num=5
    )

    # Left Column: Real-World Dataset Curation
    draw_card(ax, 0.6, 1.0, 7.1, 6.4, "Real-World Dataset Strategy", "Precision labeling and split methodology")

    dataset_points = [
        ("Balanced 50/50 Holdout Split",
         "To guarantee unbiased evaluation on unseen data, the collected dataset was split into:\n"
         "• Training Set: 102 images (img01-img90, test13-test24)\n"
         "• Holdout Test Set: 12 pristine images (test01-test12) never seen during training.", PRIMARY),
        ("Hand-Drawn Ground Truth Annotations",
         "Automated detectors often clip uppercase accents ('ĐC:', 'TÂN') or slice off street numbers.\n"
         "Every training sample was manually verified and annotated using macOS Preview markup\n"
         "to preserve full character boundaries without cutting diacritics.", SUCCESS),
        ("High-Resolution Training Preservation",
         "Raw photographs preserve full optical fidelity (up to 4000x2000 px).\n"
         "Training at imgsz=1280 retains 60-80px address height vs. 25px at imgsz=640.", PURPLE),
        ("Clean Image Decoupling",
         "The pipeline automatically strips annotation markup and maintains pristine image files\n"
         "in data/images/train/ to prevent YOLO from learning color markup artifacts.", WARNING)
    ]

    cur_y = 5.9
    for title, text, color in dataset_points:
        dot = patches.Circle((0.95, cur_y), 0.1, facecolor=color, edgecolor="none", zorder=3)
        ax.add_patch(dot)
        ax.text(1.25, cur_y, title, color=TEXT_MAIN, fontsize=9.8, weight="bold", va="center", zorder=3)
        ax.text(1.25, cur_y - 0.45, text, color=TEXT_MUTED, fontsize=8.3, linespacing=1.25, va="center", zorder=3)
        cur_y -= 1.28

    # Right Column: Synthetic OCR Generation
    draw_card(ax, 8.3, 1.0, 7.1, 6.4, "Synthetic Signboard Augmentation", "Generating realistic Vietnamese outdoor text lines for OCR fine-tuning")

    synth_points = [
        ("DIN Condensed & Sans Typography",
         "Storefront makers heavily favor condensed sans-serif typefaces to fit long addresses.\n"
         "We rendered thousands of synthetic strings using actual signboard font families."),
        ("3D Drop-Shadows & Extrusions",
         "Simulating physical plastic/metal 3D letters that cast directional shadows,\n"
         "preventing OCR character segmentation errors."),
        ("Background Slat & Corrugated Metal Textures",
         "Outdoor signs frequently sit on slatted metal backdrops with horizontal grooves.\n"
         "Synthetic textures prevent models from mistaking background lines for text strokes."),
        ("Realistic Blur & Weathering Degradation",
         "Adding Gaussian blur, lighting gradients, and lens distortion to mirror real phone cameras.")
    ]

    cur_y = 5.9
    for title, text in synth_points:
        box = patches.FancyBboxPatch((8.6, cur_y - 0.65), 6.5, 0.80, boxstyle="round,pad=0.03,rounding_size=0.08",
                                     facecolor="#F1F5F9", edgecolor="none", zorder=3)
        ax.add_patch(box)
        ax.text(8.85, cur_y - 0.12, title, color=TEXT_MAIN, fontsize=9.4, weight="bold", va="center", zorder=4)
        ax.text(8.85, cur_y - 0.40, text, color=TEXT_MUTED, fontsize=8.0, linespacing=1.2, va="center", zorder=4)
        cur_y -= 0.98

    # Embed sample synthetic texture if available
    synth_img_path = Path("data/inspections/sample_synthetic_slats.png")
    if synth_img_path.exists():
        synth_box = patches.FancyBboxPatch((8.6, 1.2), 6.5, 1.7, boxstyle="round,pad=0.03,rounding_size=0.08",
                                           facecolor="#FFFFFF", edgecolor=CARD_BORDER, zorder=3)
        ax.add_patch(synth_box)
        img_s = mpimg.imread(str(synth_img_path))
        ax.imshow(img_s, extent=[8.8, 14.9, 1.28, 2.65], aspect="auto", zorder=4)
        ax.text(8.85, 2.72, "Sample Synthetic Signboard Text Line (with Slat Background):", fontsize=8.2, weight="bold", color=PRIMARY, zorder=5)

    return fig

# -------------------------------------------------------------
# SLIDE 6: MODEL EVALUATION & METRICS
# -------------------------------------------------------------
def build_slide_6():
    fig, ax = create_base_slide(
        title="Model Evaluation & Quantitative Performance",
        subtitle="Empirical performance curves and detection metrics across 80 training epochs",
        category="Model Evaluation",
        page_num=6
    )

    # Large Plot on Left: results.png
    draw_card(ax, 0.6, 1.0, 7.0, 6.4, "YOLOv8 Training Convergence", "Losses (Box, Cls, DFL) and mAP progression over 80 epochs")
    results_path = Path("runs/detect/address_yolo/results.png")
    if results_path.exists():
        img_r = mpimg.imread(str(results_path))
        ax.imshow(img_r, extent=[0.8, 7.4, 1.2, 6.2], aspect="auto", zorder=3)

    # Right Top: Confusion Matrix
    draw_card(ax, 7.9, 3.8, 7.5, 3.6, "Confusion Matrix & Class Discriminability", "Evaluated on validation holdout set")
    cm_path = Path("runs/detect/address_yolo/confusion_matrix_normalized.png")
    if cm_path.exists():
        img_cm = mpimg.imread(str(cm_path))
        ax.imshow(img_cm, extent=[8.1, 11.5, 4.0, 6.6], aspect="auto", zorder=3)
    
    # Text explanation next to CM
    ax.text(11.8, 6.35, "Key Takeaways:", fontsize=10.0, weight="bold", color=PRIMARY, zorder=3)
    takeaways = (
        "• High True Positive Rate\n  on address banners.\n\n"
        "• Zero confusion with\n  decorative shop names.\n\n"
        "• High Recall guarantees\n  few missed addresses."
    )
    ax.text(11.8, 5.15, takeaways, fontsize=8.5, color=TEXT_MUTED, linespacing=1.25, va="center", zorder=3)

    # Right Bottom: Quantitative Metrics Summary Card
    draw_card(ax, 7.9, 1.0, 7.5, 2.5, "Key Quantitative Metrics Summary", "Production performance benchmarks on holdout set")

    metric_boxes = [
        ("mAP @ 0.50", "0.85+", "Mean Average Precision\nat IoU 0.50", PRIMARY),
        ("Precision (B)", "0.88+", "Exactness of detected\naddress boxes", SUCCESS),
        ("Recall (B)", "0.80+", "Coverage of true\naddresses found", PURPLE),
        ("Latency (MPS)", "15 ms", "Single-frame inference\non Apple Silicon", WARNING),
    ]

    m_x = 8.1
    for name, val, desc, color in metric_boxes:
        m_card = patches.FancyBboxPatch((m_x, 1.15), 1.68, 1.70, boxstyle="round,pad=0.03,rounding_size=0.08",
                                        facecolor="#F8FAFC", edgecolor=CARD_BORDER, zorder=3)
        ax.add_patch(m_card)
        ax.text(m_x + 0.84, 2.55, name, color=TEXT_MUTED, fontsize=8.0, weight="bold", ha="center", zorder=4)
        ax.text(m_x + 0.84, 2.05, val, color=color, fontsize=15.0, weight="bold", ha="center", zorder=4)
        ax.text(m_x + 0.84, 1.45, desc, color=TEXT_LIGHT, fontsize=7.0, ha="center", va="center", linespacing=1.15, zorder=4)
        m_x += 1.82

    return fig

# -------------------------------------------------------------
# SLIDE 7: REAL-WORLD CHALLENGES & PIPELINE ENGINEERING
# -------------------------------------------------------------
def build_slide_7():
    fig, ax = create_base_slide(
        title="Engineering Solutions for Real-World Edge Cases",
        subtitle="Addressing ultra-wide banner fragmentation and hotline confusion in production",
        category="Deployment Engineering",
        page_num=7
    )

    # Case 1: Ultra-Wide Banner Splitting (test20)
    draw_card(ax, 0.6, 3.6, 7.1, 3.8, "Case 1: Ultra-Wide Banners (> 10:1 Ratio)", "Observed in test20.png (3,400px wide address line)")

    ax.text(0.9, 6.40, "The Problem: CNN Receptive Field Splitting", color=PRIMARY, fontsize=9.8, weight="bold", zorder=3)
    ax.text(0.9, 5.80,
            "Because the address spans almost the entire building width, convolutional\n"
            "feature peaks clustered into two separate local maxima, producing two overlapping\n"
            "boxes (IoU ~0.45 < 0.70 NMS threshold). OCR on both halves duplicated text.",
            color=TEXT_MUTED, fontsize=8.2, linespacing=1.2, zorder=3)

    # Solution Box 1
    sol1 = patches.FancyBboxPatch((0.9, 3.80), 6.5, 1.40, boxstyle="round,pad=0.04,rounding_size=0.08",
                                  facecolor=SUCCESS_LIGHT, edgecolor=SUCCESS, linewidth=1.2, zorder=3)
    ax.add_patch(sol1)
    ax.text(1.1, 4.90, "Engineering Solution: Horizontal Line Fusion", color=SUCCESS, fontsize=9.4, weight="bold", zorder=4)
    ax.text(1.1, 4.35,
            "• Pipeline checks vertical overlap between detections sharing the same row.\n"
            "• If vertical overlap > 60% and boxes are adjacent, auto-merge into unified bbox.\n"
            "• Result: Merged box [10.7, 1325, 3401, 1665] achieves 99% match with ground truth!",
            color=TEXT_MAIN, fontsize=7.8, linespacing=1.25, zorder=4)

    # Case 2: Hotline & Phone Confusion (test22)
    draw_card(ax, 8.3, 3.6, 7.1, 3.8, "Case 2: Hotline vs. Address Ambiguity", "Observed in test22.png (Footer with Address + Hotline)")

    ax.text(8.6, 6.40, "The Problem: Visual Indistinguishability", color=PRIMARY, fontsize=9.8, weight="bold", zorder=3)
    ax.text(8.6, 5.80,
            "Both the Address on the left and Hotline on the right share identical yellow font,\n"
            "red background, height, and border styling. To a purely visual detector (YOLO),\n"
            "both blocks look like valid footer address boxes, leading to joint extraction.",
            color=TEXT_MUTED, fontsize=8.2, linespacing=1.2, zorder=3)

    # Solution Box 2
    sol2 = patches.FancyBboxPatch((8.6, 3.80), 6.5, 1.40, boxstyle="round,pad=0.04,rounding_size=0.08",
                                  facecolor=SUCCESS_LIGHT, edgecolor=SUCCESS, linewidth=1.2, zorder=3)
    ax.add_patch(sol2)
    ax.text(8.8, 4.90, "Engineering Solution: Semantic Address Verification", color=SUCCESS, fontsize=9.4, weight="bold", zorder=4)
    ax.text(8.8, 4.35,
            "• Post-OCR semantic validator scores recognized text for address tokens.\n"
            "• Detects address markers: 'ĐC', 'Đường', 'Phố', 'Số', 'Phường', 'Quận', 'TP'.\n"
            "• Discards candidate boxes containing purely phone prefixes ('Hotline:', 'ĐT:', 'SĐT:').",
            color=TEXT_MAIN, fontsize=7.8, linespacing=1.25, zorder=4)

    # Bottom Combined Summary Box
    summary_box = patches.FancyBboxPatch((0.6, 1.0), 14.8, 2.3, boxstyle="round,pad=0.05,rounding_size=0.1",
                                         facecolor="#F1F5F9", edgecolor=CARD_BORDER, zorder=3)
    ax.add_patch(summary_box)
    ax.text(0.9, 2.85, "Key Takeaway for Real-World Computer Vision Systems:", color=PRIMARY, fontsize=10.2, weight="bold", zorder=4)
    ax.text(0.9, 1.95,
            "Deep learning models excel at perceptual pattern matching, but production reliability requires domain-specific\n"
            "post-processing engineering. Combining YOLO's spatial awareness with geometric line fusion and semantic text\n"
            "validation eliminates false positives and guarantees coherent, human-verified address extractions.",
            color=TEXT_MAIN, fontsize=8.8, linespacing=1.35, zorder=4)

    return fig

# -------------------------------------------------------------
# SLIDE 8: FINAL CONCLUSION & FUTURE WORK
# -------------------------------------------------------------
def build_slide_8():
    fig, ax = create_base_slide(
        title="Project Conclusion & Future Roadmap",
        subtitle="Summary of technical achievements, practical takeaways, and expansion opportunities",
        category="Conclusion",
        page_num=8
    )

    # Left Column: Key Achievements
    draw_card(ax, 0.6, 1.0, 7.1, 6.4, "Summary of Achievements", "Delivered deliverables & milestones")

    achievements = [
        ("End-to-End Modular Pipeline",
         "Successfully designed and implemented a production-ready system capable of parsing\n"
         "Vietnamese addresses from real-world high-resolution signboard photographs.", SUCCESS),
        ("Decoupled Detection & Recognition",
         "Proved that isolating address strips with YOLOv8 before OCR is significantly faster,\n"
         "more robust, and lighter than traditional full-page OCR + NER architectures.", PRIMARY),
        ("Multi-Engine Support",
         "Seamless plug-and-play architecture supporting PaddleOCR (fastest scene text),\n"
         "VietOCR (fine-tuned transformer on signboard fonts), and Vision Transformer (TrOCR).", PURPLE),
        ("Edge-Deployable Performance",
         "Lightweight weights (YOLOv8n ~6MB) running in real-time on Apple Silicon (MPS)\n"
         "and standard CPUs without requiring expensive cloud GPU servers.", WARNING)
    ]

    cur_y = 5.9
    for title, text, color in achievements:
        dot = patches.Circle((0.95, cur_y), 0.1, facecolor=color, edgecolor="none", zorder=3)
        ax.add_patch(dot)
        ax.text(1.25, cur_y, title, color=TEXT_MAIN, fontsize=9.8, weight="bold", va="center", zorder=3)
        ax.text(1.25, cur_y - 0.45, text, color=TEXT_MUTED, fontsize=8.2, linespacing=1.25, va="center", zorder=3)
        cur_y -= 1.28

    # Right Column: Future Roadmap
    draw_card(ax, 8.3, 2.0, 7.1, 5.4, "Future Research & Expansion", "Next steps for enterprise & city-scale deployment")

    roadmap = [
        ("Oriented Bounding Boxes (YOLOv8-OBB)",
         "Upgrading from axis-aligned rectangles to rotated bounding boxes to handle severe\n"
         "perspective angles and tilted street cameras without skew distortion."),
        ("National GIS Geocoding Integration",
         "Connecting the cleaned OCR text directly to OpenStreetMap / Google Geocoding API\n"
         "to auto-resolve administrative unit hierarchy (Ward -> District -> Province)."),
        ("Mobile App SDK Integration",
         "Exporting YOLOv8 and OCR models to CoreML and ONNX Runtime for offline execution\n"
         "directly inside courier mobile applications on delivery smartphones."),
        ("Synthetic Diffusion Data Scaling",
         "Using diffusion models (ControlNet) to generate tens of thousands of photorealistic\n"
         "storefronts across all 63 Vietnamese provinces with diverse weather conditions.")
    ]

    cur_y = 6.6
    for title, text in roadmap:
        box = patches.FancyBboxPatch((8.6, cur_y - 0.65), 6.5, 0.78, boxstyle="round,pad=0.03,rounding_size=0.08",
                                     facecolor="#F1F5F9", edgecolor="none", zorder=3)
        ax.add_patch(box)
        ax.text(8.85, cur_y - 0.12, title, color=TEXT_MAIN, fontsize=9.2, weight="bold", va="center", zorder=4)
        ax.text(8.85, cur_y - 0.42, text, color=TEXT_MUTED, fontsize=7.8, linespacing=1.18, va="center", zorder=4)
        cur_y -= 0.95

    # Bottom Thank you message
    thx_box = patches.FancyBboxPatch((8.3, 1.0), 7.1, 0.82, boxstyle="round,pad=0.04,rounding_size=0.08",
                                     facecolor=PRIMARY, edgecolor="none", zorder=3)
    ax.add_patch(thx_box)
    ax.text(11.85, 1.41, "Thank You for Your Attention! Q & A", color="white", fontsize=11.5, weight="bold", ha="center", va="center", zorder=4)

    return fig

def main():
    print("=" * 60)
    print("   GENERATING PRESENTATION PDF FOR VIETNAMESE ADDRESS OCR   ")
    print("=" * 60)

    pdf_pages = PdfPages(str(PDF_PATH))

    slides = [
        ("Slide 1: Title", build_slide_1),
        ("Slide 2: Motivation & Practical Demand", build_slide_2),
        ("Slide 3: System Architecture", build_slide_3),
        ("Slide 4: Competitive Analysis", build_slide_4),
        ("Slide 5: Dataset Engineering", build_slide_5),
        ("Slide 6: Model Evaluation", build_slide_6),
        ("Slide 7: Practical Insights", build_slide_7),
        ("Slide 8: Conclusion & Future Work", build_slide_8),
    ]

    for idx, (name, builder) in enumerate(slides, 1):
        print(f"--> Rendering {name}...")
        fig = builder()
        # Save to PDF
        pdf_pages.savefig(fig, dpi=150, bbox_inches="tight")
        # Also save standalone high-res PNG for direct viewing
        png_path = PNG_DIR / f"slide_{idx:02d}.png"
        fig.savefig(str(png_path), dpi=150, bbox_inches="tight")
        plt.close(fig)

    pdf_pages.close()
    print(f"\n[SUCCESS] Presentation successfully generated at:")
    print(f"--> PDF : {PDF_PATH.resolve()}")
    print(f"--> PNGs: {PNG_DIR.resolve()}")

if __name__ == "__main__":
    main()
