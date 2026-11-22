import os
import random
import glob
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

# -------------------------------------------------------------
# Vietnamese Address Corpus Components
# -------------------------------------------------------------
PREFIXES = [
    "ĐC:", "ĐC :", "Đ/c:", "Đ/C:", "Địa chỉ:", "ĐỊA CHỈ:",
    "Add:", "Số", "Số:", ""
]

HOUSE_NUMBERS = [
    "10", "12", "72C", "45", "108", "24A", "36/2", "15B", "99", "120/4",
    "LK6C", "LK04", "BT2", "Tầng 1", "Số 3", "88", "168", "250", "5"
]

STREETS = [
    "Đường Nguyễn Văn Lộc", "Đường Lê Lợi", "Đường Nguyễn Trãi", "Phạm Ngũ Lão",
    "Xóm Chiếu", "Đường Trần Hưng Đạo", "Phố Huế", "Đường Cầu Giấy", "Đường Giải Phóng",
    "Đường Quang Trung", "Đường Hai Bà Trưng", "Đường Hoàng Hoa Thám", "Đường Láng",
    "Đường Võ Văn Tần", "Đường Pasteur", "Đường Cách Mạng Tháng 8", "Đường Nguyễn Thị Minh Khai",
    "Đường Phan Đăng Lưu", "Đường Bạch Đằng", "Đường Đinh Tiên Hoàng", "Đường Điện Biên Phủ",
    "Đường Trường Chinh", "Đường Hoàng Diệu", "Đường Hùng Vương", "Đường Lý Thường Kiệt"
]

WARDS = [
    "P.14", "P.3", "P.1", "P.Bến Nghé", "P.Bến Thành", "P.Dịch Vọng",
    "P.Mộ Lao", "P.Văn Quán", "X.Vĩnh Hưng A", "X.Hàm Chính", "X.Tân Triều",
    "Phường 12", "Phường 5", "Xã An Khánh", "Xã Bình Hưng", "P.Tân Định"
]

DISTRICTS = [
    "Q.1", "Q.4", "Q.Gò Vấp", "Q.Bình Thạnh", "Q.Hà Đông", "Q.Cầu Giấy",
    "Q.Đống Đa", "Q.Hoàn Kiếm", "Q.Ba Đình", "Q.Thanh Xuân", "H.Vĩnh Lợi",
    "H.Hàm Thuận Bắc", "H.Thanh Trì", "H.Gia Lâm", "H.Bình Chánh", "Q.Phú Nhuận"
]

CITIES = [
    "Hà Nội", "TP. HCM", "TP. Hồ Chí Minh", "Bạc Liêu", "Bình Thuận",
    "Đà Nẵng", "Hải Phòng", "Cần Thơ", "Nha Trang", "Huế", "Vũng Tàu"
]

# -------------------------------------------------------------
# Color Palettes (Foreground, Background, Shadow)
# -------------------------------------------------------------
COLOR_THEMES = [
    # 1. Yellow text on Dark Brown / Slat background (like img04)
    {"fg": (255, 225, 20), "shadow": (15, 10, 10), "bg_type": "slats", "bg_base": (45, 25, 20)},
    # 2. White text on Red background (like img26)
    {"fg": (255, 255, 255), "shadow": (120, 10, 10), "bg_type": "solid", "bg_base": (195, 20, 20)},
    # 3. Dark Blue text on White Ribbon (like img91)
    {"fg": (20, 40, 95), "shadow": None, "bg_type": "solid", "bg_base": (245, 245, 248)},
    # 4. White text on Cyan / Blue sign (like img94)
    {"fg": (255, 255, 255), "shadow": (0, 60, 120), "bg_type": "solid", "bg_base": (0, 120, 205)},
    # 5. Red text on Yellow sign
    {"fg": (210, 20, 20), "shadow": (180, 140, 20), "bg_type": "solid", "bg_base": (250, 215, 30)},
    # 6. Gold text on Black / Dark Gray sign
    {"fg": (245, 200, 45), "shadow": (5, 5, 5), "bg_type": "solid", "bg_base": (25, 25, 25)},
    # 7. Black text on White Ribbon
    {"fg": (20, 20, 20), "shadow": None, "bg_type": "solid", "bg_base": (250, 250, 250)},
    # 8. Cyan text on Dark Navy Slats
    {"fg": (0, 235, 255), "shadow": (5, 15, 30), "bg_type": "slats", "bg_base": (15, 25, 45)},
]


def get_vietnamese_fonts():
    """
    Finds system TTF fonts that have 100% Vietnamese character coverage.
    """
    test_chars = "Số Đường Nguyễn Văn Lộc, Hà Đông, Hà Nội - Ấp Trung Hưng, X. Vĩnh Hưng A, H. Vĩnh Lợi, T. Bạc Liêu"
    search_dirs = [
        "/System/Library/Fonts",
        "/Library/Fonts",
        os.path.expanduser("~/Library/Fonts")
    ]
    candidate_files = []
    for d in search_dirs:
        if os.path.exists(d):
            candidate_files.extend(glob.glob(f"{d}/**/*.ttf", recursive=True))

    verified_fonts = []
    for fp in candidate_files:
        try:
            tt = TTFont(fp)
            cmap = tt.getBestCmap()
            if cmap is None:
                continue
            missing = [c for c in test_chars if ord(c) not in cmap]
            if not missing:
                verified_fonts.append(fp)
        except Exception:
            continue

    if not verified_fonts:
        # Fallback to standard Arial
        verified_fonts = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf"]

    return verified_fonts


def generate_random_address_text():
    """
    Generates a realistic Vietnamese address string with variable components.
    """
    prefix = random.choice(PREFIXES)
    num = random.choice(HOUSE_NUMBERS)
    street = random.choice(STREETS)
    ward = random.choice(WARDS)
    district = random.choice(DISTRICTS)
    city = random.choice(CITIES)

    # Random format variations
    fmt = random.choice([1, 2, 3, 4])
    if fmt == 1:
        # Full address: Số 10 Đường Nguyễn Văn Lộc, P. Mộ Lao, Q. Hà Đông, Hà Nội
        body = f"{num} {street}, {ward}, {district}, {city}"
    elif fmt == 2:
        # Without ward: 72C Xóm Chiếu - Q.4 - TP. HCM
        body = f"{num} {street} - {district} - {city}"
    elif fmt == 3:
        # Comma separated: 10 LK6C Đường Nguyễn Văn Lộc, Hà Đông, Hà Nội
        body = f"{num} {street}, {district.replace('Q.', '').replace('H.', '')}, {city}"
    else:
        # Short format: Đường Lê Lợi, Q.1, TP. HCM
        body = f"{street}, {district}, {city}"

    if prefix:
        return f"{prefix} {body}".strip()
    return body.strip()


def create_background(w, h, theme):
    """
    Creates a background image (either slatted wood, solid color, or subtle gradient).
    """
    bg_type = theme["bg_type"]
    base_bgr = theme["bg_base"]  # (B, G, R)

    if bg_type == "slats":
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        slat_h = random.randint(10, 16)
        gap_h = random.choice([2, 3])
        total_cycle = slat_h + gap_h

        b, g, r = base_bgr
        for y in range(h):
            pos = y % total_cycle
            if pos >= slat_h:  # Dark gap between slats
                bg[y, :] = [max(5, b // 3), max(5, g // 3), max(5, r // 3)]
            else:  # Slat surface with subtle shading
                factor = 0.85 + 0.3 * np.sin(pos / slat_h * np.pi)
                bg[y, :] = [
                    min(255, int(b * factor)),
                    min(255, int(g * factor)),
                    min(255, int(r * factor))
                ]
        return bg
    else:
        # Solid or vertical gradient ribbon
        b, g, r = base_bgr
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        grad_type = random.choice(["flat", "grad_v", "grad_h"])
        if grad_type == "flat":
            bg[:, :] = [b, g, r]
        else:
            for y in range(h):
                factor = 0.88 + 0.24 * (y / max(1, h))
                bg[y, :] = [
                    min(255, int(b * factor)),
                    min(255, int(g * factor)),
                    min(255, int(r * factor))
                ]
        return bg


def generate_single_sample(fonts, sample_idx, out_dir):
    """
    Renders one realistic synthetic signboard text crop and saves it.
    Returns: (rel_img_path, ground_truth_text)
    """
    text = generate_random_address_text()
    font_path = random.choice(fonts)
    theme = random.choice(COLOR_THEMES)

    # Font size: typical address height 22px to 42px
    font_size = random.randint(22, 40)
    font = ImageFont.truetype(font_path, font_size)

    # Measure text bounding box
    dummy_img = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(dummy_img)
    try:
        t_box = font.getbbox(text)
        text_w = t_box[2] - t_box[0]
        text_h = t_box[3] - t_box[1]
    except Exception:
        text_w = len(text) * int(font_size * 0.6)
        text_h = font_size

    # Target crop dimensions with padding
    pad_x = random.randint(12, 28)
    pad_y = random.randint(8, 16)
    img_w = max(100, text_w + pad_x * 2)
    img_h = max(32, text_h + pad_y * 2)

    # Generate background
    bg_np = create_background(img_w, img_h, theme)
    pil_img = Image.fromarray(cv2.cvtColor(bg_np, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    text_x = pad_x
    text_y = pad_y

    fg_color = theme["fg"]
    shadow_color = theme["shadow"]

    # 1. Draw 3D Drop Shadow (if theme specifies shadow)
    if shadow_color is not None:
        shadow_dx = random.choice([1, 2, 3])
        shadow_dy = random.choice([1, 2, 3])
        # Multi-layer extrusion
        for step in range(1, shadow_dy + 1):
            draw.text((text_x + shadow_dx * step // shadow_dy, text_y + step),
                      text, font=font, fill=shadow_color)

    # 2. Draw optional outline/stroke
    if random.random() < 0.35:
        stroke_color = shadow_color if shadow_color else (0, 0, 0)
        draw.text((text_x, text_y), text, font=font, fill=fg_color,
                  stroke_width=1, stroke_fill=stroke_color)
    else:
        draw.text((text_x, text_y), text, font=font, fill=fg_color)

    # Convert back to OpenCV BGR for realistic camera augmentations
    result_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # 3. Apply Camera Blur & Noise
    aug = random.random()
    if aug < 0.25:
        # Slight camera motion blur
        k_sz = random.choice([3, 5])
        kernel = np.zeros((k_sz, k_sz))
        kernel[int((k_sz - 1) / 2), :] = np.ones(k_sz) / k_sz
        result_bgr = cv2.filter2D(result_bgr, -1, kernel)
    elif aug < 0.50:
        # Slight Gaussian blur
        result_bgr = cv2.GaussianBlur(result_bgr, (3, 3), 0.5)

    # 4. Realistic JPEG compression artifacting
    quality = random.randint(45, 85)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode(".jpg", result_bgr, encode_param)
    result_bgr = cv2.imdecode(enc, 1)

    # Save to disk
    fname = f"syn_{sample_idx:06d}.jpg"
    fpath = os.path.join(out_dir, fname)
    cv2.imwrite(fpath, result_bgr)

    return fname, text


def build_synthetic_dataset(num_train=8000, num_val=800, output_root="data/synthetic_ocr"):
    """
    Main generator routine: creates training and validation sets of synthetic signboard text lines.
    """
    print("=" * 60)
    print("   SYNTHETIC VIETNAMESE SIGNBOARD DATASET GENERATOR   ")
    print("=" * 60)

    train_dir = os.path.join(output_root, "train")
    val_dir = os.path.join(output_root, "val")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    print("--> Scanning system for 100% Vietnamese Unicode fonts...")
    fonts = get_vietnamese_fonts()
    print(f"--> Found {len(fonts)} verified fonts:")
    for f in fonts[:8]:
        print(f"    - {os.path.basename(f)}")

    # 1. Generate Training Set
    print(f"\n--> Generating {num_train} training samples in: {train_dir}...")
    train_labels_file = os.path.join(output_root, "train_labels.txt")
    with open(train_labels_file, "w", encoding="utf-8") as f_lbl:
        for idx in range(1, num_train + 1):
            fname, text = generate_single_sample(fonts, idx, train_dir)
            f_lbl.write(f"train/{fname}\t{text}\n")
            if idx % 1000 == 0 or idx == num_train:
                print(f"    [{idx}/{num_train}] generated...")

    # 2. Generate Validation Set
    print(f"\n--> Generating {num_val} validation samples in: {val_dir}...")
    val_labels_file = os.path.join(output_root, "val_labels.txt")
    with open(val_labels_file, "w", encoding="utf-8") as f_lbl:
        for idx in range(1, num_val + 1):
            fname, text = generate_single_sample(fonts, idx, val_dir)
            f_lbl.write(f"val/{fname}\t{text}\n")
            if idx % 200 == 0 or idx == num_val:
                print(f"    [{idx}/{num_val}] generated...")

    print("\n" + "=" * 60)
    print("--> Dataset generation complete!")
    print(f"    Train labels : {train_labels_file}")
    print(f"    Val labels   : {val_labels_file}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate synthetic Vietnamese signboard OCR dataset")
    parser.add_argument("--train-count", type=int, default=5000, help="Number of training images to generate")
    parser.add_argument("--val-count", type=int, default=500, help="Number of validation images to generate")
    parser.add_argument("--out-dir", type=str, default="data/synthetic_ocr", help="Output root directory")
    args = parser.parse_args()

    build_synthetic_dataset(
        num_train=args.train_count,
        num_val=args.val_count,
        output_root=args.out_dir
    )

