import os
import zipfile
import html
from pathlib import Path

OUTPUT_PATH = Path("presentation/AddressOCR_UIT_Template.pptx")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# 16:9 Slide Dimensions in EMUs
SLIDE_W = 12192000
SLIDE_H = 6858000

def escape(text):
    """Escapes special XML characters."""
    return html.escape(str(text), quote=True)

def make_text_box(sp_id, x, y, w, h, paragraphs):
    """
    Constructs an OpenXML DrawingML editable text box (<p:sp>).
    paragraphs is a list of dicts:
      {
        'text': '...',
        'bold': True/False,
        'size': 20 (in points),
        'color': '0F3971' (hex without #),
        'bullet': True/False,
        'indent_level': 0 or 1,
        'prefix_bold': 'Optional prefix in bold'
      }
    """
    p_xml = []
    for p in paragraphs:
        sz_emu = int(p.get('size', 16) * 100) # e.g. 18pt -> 1800
        color = p.get('color', '1E293B')
        is_bold = "1" if p.get('bold', False) else "0"
        is_bullet = p.get('bullet', False)
        lvl = p.get('indent_level', 0)
        prefix_bold = p.get('prefix_bold', '')
        text = p.get('text', '')

        # Paragraph properties
        if is_bullet:
            indent_mar = 320000 * (lvl + 1)
            hanging = -240000
            ppr = f'<a:pPr lvl="{lvl}" marL="{indent_mar}" indent="{hanging}"><a:buChar char="•"/><a:spcBef><a:spcPts val="600"/></a:spcBef></a:pPr>'
        else:
            indent_mar = 320000 * lvl if lvl > 0 else 0
            ppr = f'<a:pPr lvl="{lvl}" marL="{indent_mar}"><a:spcBef><a:spcPts val="400"/></a:spcBef></a:pPr>'

        runs = []
        if prefix_bold:
            runs.append(
                f'<a:r>'
                f'<a:rPr lang="vi-VN" sz="{sz_emu}" b="1">'
                f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
                f'<a:latin typeface="Arial"/><a:ea typeface="Arial"/><a:cs typeface="Arial"/>'
                f'</a:rPr>'
                f'<a:t>{escape(prefix_bold)}</a:t>'
                f'</a:r>'
            )

        runs.append(
            f'<a:r>'
            f'<a:rPr lang="vi-VN" sz="{sz_emu}" b="{is_bold}">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="Arial"/><a:ea typeface="Arial"/><a:cs typeface="Arial"/>'
            f'</a:rPr>'
            f'<a:t>{escape(text)}</a:t>'
            f'</a:r>'
        )

        p_xml.append(f'<a:p>{ppr}{"".join(runs)}</a:p>')

    body_content = "".join(p_xml)

    return (
        f'<p:sp>\n'
        f'  <p:nvSpPr>\n'
        f'    <p:cNvPr id="{sp_id}" name="TextBox_{sp_id}"/>\n'
        f'    <p:cNvSpPr txBox="1"/>\n'
        f'    <p:nvPr/>\n'
        f'  </p:nvSpPr>\n'
        f'  <p:spPr>\n'
        f'    <a:xfrm>\n'
        f'      <a:off x="{int(x)}" y="{int(y)}"/>\n'
        f'      <a:ext cx="{int(w)}" cy="{int(h)}"/>\n'
        f'    </a:xfrm>\n'
        f'    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>\n'
        f'    <a:noFill/>\n'
        f'    <a:ln><a:noFill/></a:ln>\n'
        f'  </p:spPr>\n'
        f'  <p:txBody>\n'
        f'    <a:bodyPr wrap="square" rtlCol="0">\n'
        f'      <a:spAutoFit/>\n'
        f'    </a:bodyPr>\n'
        f'    <a:lstStyle/>\n'
        f'    {body_content}\n'
        f'  </p:txBody>\n'
        f'</p:sp>'
    )

def make_picture(pic_id, r_id, x, y, w, h, name="Picture"):
    """Creates an embedded image shape in DrawingML."""
    return (
        f'<p:pic>\n'
        f'  <p:nvPicPr>\n'
        f'    <p:cNvPr id="{pic_id}" name="{escape(name)}_{pic_id}"/>\n'
        f'    <p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr>\n'
        f'    <p:nvPr/>\n'
        f'  </p:nvPicPr>\n'
        f'  <p:blipFill>\n'
        f'    <a:blip r:embed="{r_id}"/>\n'
        f'    <a:stretch><a:fillRect/></a:stretch>\n'
        f'  </p:blipFill>\n'
        f'  <p:spPr>\n'
        f'    <a:xfrm>\n'
        f'      <a:off x="{int(x)}" y="{int(y)}"/>\n'
        f'      <a:ext cx="{int(w)}" cy="{int(h)}"/>\n'
        f'    </a:xfrm>\n'
        f'    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>\n'
        f'  </p:spPr>\n'
        f'</p:pic>'
    )

def build_presentation():
    # Read the two clean background template images
    title_bg_path = Path("presentation/uit_templates/uit_title_bg.png")
    content_bg_path = Path("presentation/uit_templates/uit_content_bg.png")

    with open(title_bg_path, "rb") as f:
        title_bg_bytes = f.read()

    with open(content_bg_path, "rb") as f:
        content_bg_bytes = f.read()

    # Define all 8 slides with rich, fully editable text structures
    slides_def = [
        # SLIDE 1: Title Slide (Uses Title Background)
        {
            "is_title_slide": True,
            "title": "",
            "elements": [
                {
                    "type": "textbox", "id": 101,
                    "x": 1200000, "y": 2800000, "w": 9800000, "h": 2200000,
                    "paragraphs": [
                        {"text": "BÁO CÁO ĐỒ ÁN CUỐI KỲ", "size": 18, "bold": True, "color": "2563EB"},
                        {"text": "TRÍCH XUẤT ĐỊA CHỈ BIỂN HIỆU VIỆT NAM", "size": 32, "bold": True, "color": "0F3971"},
                        {"text": "End-to-End Address Extraction from Storefront Signboards (AddressOCR)", "size": 14, "bold": False, "color": "475569"},
                    ]
                },
                {
                    "type": "textbox", "id": 102,
                    "x": 1200000, "y": 4800000, "w": 9800000, "h": 1500000,
                    "paragraphs": [
                        {"prefix_bold": "Môn học: ", "text": "CS2203 - Xử lý ảnh và thị giác máy tính", "size": 15, "color": "1E293B"},
                        {"prefix_bold": "Giảng viên hướng dẫn: ", "text": "TS. Mai Tiến Dũng", "size": 15, "color": "1E293B"},
                        {"prefix_bold": "Sinh viên thực hiện: ", "text": "Lê Hoàng Minh", "size": 15, "color": "1E293B"},
                        {"prefix_bold": "Thời gian: ", "text": "Học kỳ 1 - Năm học 2026-2027", "size": 13, "color": "64748B"}
                    ]
                }
            ]
        },

        # SLIDE 2: Lý do & Tầm quan trọng (Motivation & Demand)
        {
            "title": "Lý do chọn đề tài & Tầm quan trọng",
            "elements": [
                {
                    "type": "textbox", "id": 201,
                    "x": 800000, "y": 1250000, "w": 5300000, "h": 5000000,
                    "paragraphs": [
                        {"text": "1. Nhu cầu thực tiễn cấp thiết:", "size": 18, "bold": True, "color": "0F3971"},
                        {"prefix_bold": "• Giao vận chặng cuối (Last-Mile Logistics): ", "text": "Hỗ trợ tài xế giao hàng (Grab, Shopee, Ahamove) xác thực địa chỉ nhanh chóng trong các ngõ hẻm phức tạp.", "size": 14, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Cập nhật bản đồ số tự động: ", "text": "Thu thập địa chỉ, tên cửa hàng từ hình ảnh đường phố (Street View, OSM) để làm giàu dữ liệu địa điểm (POI).", "size": 14, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Quản lý đô thị & Thuế: ", "text": "Kiểm tra sự phù hợp giữa bảng hiệu thực tế và giấy phép đăng ký kinh doanh.", "size": 14, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Hỗ trợ định vị người khiếm thị: ", "text": "Nhận diện mốc định vị trực quan trên đường phố.", "size": 14, "color": "1E293B", "bullet": True}
                    ]
                },
                {
                    "type": "textbox", "id": 202,
                    "x": 6500000, "y": 1250000, "w": 5000000, "h": 5000000,
                    "paragraphs": [
                        {"text": "2. Thách thức kỹ thuật tại Việt Nam:", "size": 18, "bold": True, "color": "D97706"},
                        {"prefix_bold": "• Nhiễu thị giác cực lớn: ", "text": "Biển hiệu bị chi phối bởi tên quán chữ nổi 3D, menu món ăn, slogan quảng cáo cỡ lớn, lấn át dòng địa chỉ nhỏ.", "size": 14, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Tỷ lệ khung hẹp (Slender Banners): ", "text": "Dòng địa chỉ thường chiếm chỉ 5-8% chiều cao biển hiệu, tỷ lệ dài/rộng > 10:1.", "size": 14, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Liền kề số điện thoại / Hotline: ", "text": "Đặt ngay cạnh hotline cùng màu sắc, kích thước và font chữ.", "size": 14, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Dấu tiếng Việt phức tạp: ", "text": "6 thanh điệu và các ký tự đặc biệt (â, ă, ê, ô, ơ, ư, đ) dễ bị lỗi khi chụp ngoài trời nắng/bóng râm.", "size": 14, "color": "1E293B", "bullet": True}
                    ]
                }
            ]
        },

        # SLIDE 3: Phát biểu bài toán & Phương pháp giải quyết (Pipeline)
        {
            "title": "Phát biểu bài toán & Phương pháp tiếp cận",
            "elements": [
                {
                    "type": "textbox", "id": 301,
                    "x": 800000, "y": 1250000, "w": 10500000, "h": 1200000,
                    "paragraphs": [
                        {"prefix_bold": "• Input: ", "text": "Ảnh chụp biển hiệu mặt tiền đường phố độ phân giải cao (lên đến 4K).", "size": 15, "color": "0F3971"},
                        {"prefix_bold": "• Output: ", "text": "Chuỗi văn bản địa chỉ đã được làm sạch, tách biệt hoàn toàn khỏi số hotline và tên quán.", "size": 15, "color": "059669"},
                        {"prefix_bold": "• Kiến trúc: ", "text": "Pipeline 2 giai đoạn (Two-Stage Decoupled Pipeline) tách biệt Phát hiện không gian và Nhận dạng ký tự.", "size": 15, "color": "2563EB"}
                    ]
                },
                {
                    "type": "textbox", "id": 302,
                    "x": 800000, "y": 2550000, "w": 3500000, "h": 3600000,
                    "paragraphs": [
                        {"text": "Giai đoạn 1: YOLOv8n", "size": 16, "bold": True, "color": "2563EB"},
                        {"prefix_bold": "Mục tiêu: ", "text": "Khoanh vùng dải banner địa chỉ.", "size": 13, "color": "1E293B"},
                        {"text": "• Bỏ qua 90% nhiễu tên quán, logo, menu.", "size": 13, "color": "475569", "bullet": True},
                        {"text": "• Lọc theo tỷ lệ khung hình (Aspect Ratio >= 1.5).", "size": 13, "color": "475569", "bullet": True},
                        {"text": "• Tốc độ siêu nhanh: ~15ms trên GPU Apple Silicon MPS.", "size": 13, "color": "475569", "bullet": True}
                    ]
                },
                {
                    "type": "textbox", "id": 303,
                    "x": 4500000, "y": 2550000, "w": 3500000, "h": 3600000,
                    "paragraphs": [
                        {"text": "Giai đoạn 2: Multi-Engine OCR", "size": 16, "bold": True, "color": "059669"},
                        {"prefix_bold": "Mục tiêu: ", "text": "Đọc chính xác ký tự trên ảnh crop.", "size": 13, "color": "1E293B"},
                        {"text": "• PaddleOCR: Tối ưu cho scene-text thực tế.", "size": 13, "color": "475569", "bullet": True},
                        {"text": "• VietOCR: VGG + Transformer fine-tuned trên font biển hiệu.", "size": 13, "color": "475569", "bullet": True},
                        {"text": "• TrOCR: Vision Transformer đọc văn bản in.", "size": 13, "color": "475569", "bullet": True}
                    ]
                },
                {
                    "type": "textbox", "id": 304,
                    "x": 8200000, "y": 2550000, "w": 3500000, "h": 3600000,
                    "paragraphs": [
                        {"text": "Giai đoạn 3: Hậu xử lý & Tinh chỉnh", "size": 16, "bold": True, "color": "7C3AED"},
                        {"prefix_bold": "Mục tiêu: ", "text": "Đảm bảo tính trọn vẹn ngữ nghĩa.", "size": 13, "color": "1E293B"},
                        {"text": "• Horizontal Line Fusion: Hợp nhất 2 nửa dải banner siêu dài.", "size": 13, "color": "475569", "bullet": True},
                        {"text": "• Bộ lọc Hotline: Loại bỏ số điện thoại cạnh địa chỉ.", "size": 13, "color": "475569", "bullet": True},
                        {"text": "• Chuẩn hóa dấu: Xóa tiền tố 'ĐC:', chuẩn hóa Phường/Quận.", "size": 13, "color": "475569", "bullet": True}
                    ]
                }
            ]
        },

        # SLIDE 4: So sánh phương pháp (Comparative Analysis)
        {
            "title": "So sánh ưu thế với các hướng tiếp cận khác",
            "elements": [
                {
                    "type": "textbox", "id": 401,
                    "x": 800000, "y": 1250000, "w": 10500000, "h": 4900000,
                    "paragraphs": [
                        {"text": "Bảng đối sánh kiến trúc kỹ thuật:", "size": 17, "bold": True, "color": "0F3971"},
                        {"text": "", "size": 8},
                        {"prefix_bold": "1. Tiếp cận A: Full-Page OCR + NER (Named Entity Recognition):", "text": "", "size": 15, "color": "DC2626"},
                        {"text": "• Nhược điểm: Chạy OCR trên toàn bộ ảnh 4K mất 1-3 giây, tạo ra hàng trăm đoạn văn bản vụn vặt (tên quán, menu). Mô hình NER dễ nhầm danh từ tên quán thành tên địa danh.", "size": 13, "color": "475569", "indent_level": 1},
                        {"text": "", "size": 8},
                        {"prefix_bold": "2. Tiếp cận B: Vision-Language Model (VLM / TrOCR) + Regex:", "text": "", "size": 15, "color": "D97706"},
                        {"text": "• Nhược điểm: Mô hình đa phương thức quá nặng (hàng tỷ tham số), không thể chạy thời gian thực trên điện thoại shipper. Biểu thức Regex rất dễ gãy trước các biến thể viết tắt vô tận của địa chỉ Việt Nam (P., Q., TP., KP, Tổ, Hẻm).", "size": 13, "color": "475569", "indent_level": 1},
                        {"text": "", "size": 8},
                        {"prefix_bold": "3. Phương pháp đề xuất: YOLOv8 + Targeted OCR (AddressOCR):", "text": "", "size": 15, "color": "059669"},
                        {"text": "• Vượt trội về tốc độ: YOLOv8n chỉ mất ~15ms để cắt đúng vùng địa chỉ; OCR chỉ đọc đúng 1 dòng cắt (~45ms). Tổng thời gian < 100ms.", "size": 13, "color": "1E293B", "indent_level": 1},
                        {"text": "• Kháng nhiễu tuyệt đối: Không đọc các vùng chữ khác nên không lo bị nhầm tên quán hay danh sách dịch vụ.", "size": 13, "color": "1E293B", "indent_level": 1},
                        {"text": "• Nhẹ & Tối ưu Edge: Trọng lượng model YOLO chỉ ~6MB, dễ dàng tích hợp vào ứng dụng di động cho shipper.", "size": 13, "color": "1E293B", "indent_level": 1}
                    ]
                }
            ]
        },

        # SLIDE 5: Dữ liệu & Tăng cường dữ liệu (Dataset & Augmentation)
        {
            "title": "Tập dữ liệu & Tăng cường dữ liệu biển hiệu",
            "elements": [
                {
                    "type": "textbox", "id": 501,
                    "x": 800000, "y": 1250000, "w": 5200000, "h": 5000000,
                    "paragraphs": [
                        {"text": "1. Tập dữ liệu thực tế (Real Dataset):", "size": 17, "bold": True, "color": "0F3971"},
                        {"prefix_bold": "• Phân chia 50/50 Holdout: ", "text": "102 ảnh huấn luyện (train) và 12 ảnh kiểm thử độc lập (test01-test12) giữ nguyên vẹn để đánh giá khách quan.", "size": 13, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Đánh nhãn thủ công chuẩn xác: ", "text": "Sử dụng công cụ vẽ tay pixel để khoanh sát mép ký tự, không làm mất dấu mũ tiếng Việt ('TÂN', 'ĐC:'), giữ trọn số nhà và tên đường.", "size": 13, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Huấn luyện ở độ phân giải 1280px: ", "text": "Bảo toàn chi tiết dải banner địa chỉ đạt chiều cao 60-80px (thay vì bị co còn 25px ở mức 640px thông thường).", "size": 13, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Tách biệt nhãn và ảnh sạch: ", "text": "Ảnh huấn luyện lưu bản gốc không chứa nét vẽ màu để tránh YOLO học vẹt vết vẽ.", "size": 13, "color": "1E293B", "bullet": True}
                    ]
                },
                {
                    "type": "textbox", "id": 502,
                    "x": 6400000, "y": 1250000, "w": 5100000, "h": 5000000,
                    "paragraphs": [
                        {"text": "2. Dữ liệu tổng hợp (Synthetic Signs):", "size": 17, "bold": True, "color": "2563EB"},
                        {"prefix_bold": "• Phông chữ DIN Condensed: ", "text": "Mô phỏng phông chữ hẹp đứng chuyên dùng cho bảng hiệu quảng cáo ngoài trời.", "size": 13, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Hiệu ứng chữ nổi 3D & Đổ bóng: ", "text": "Mô phỏng chữ mica uốn nổi có bóng râm theo góc chiếu sáng mặt trời.", "size": 13, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Nền sọc kim loại (Slats) & Tôn sóng: ", "text": "Giúp OCR không bị nhầm các đường sọc ngang của tấm ốp alu thành nét chữ gạch ngang.", "size": 13, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Độ mờ Gaussian & Cháy sáng: ", "text": "Tăng cường độ bền trước camera điện thoại bị rung lắc hoặc lóa nắng.", "size": 13, "color": "1E293B", "bullet": True}
                    ]
                }
            ]
        },

        # SLIDE 6: Kết quả thực nghiệm & Độ đo (Evaluation & Metrics)
        {
            "title": "Kết quả thực nghiệm & Độ đo đánh giá",
            "elements": [
                {
                    "type": "textbox", "id": 601,
                    "x": 800000, "y": 1250000, "w": 5400000, "h": 5000000,
                    "paragraphs": [
                        {"text": "1. Độ đo định lượng (Quantitative Metrics):", "size": 17, "bold": True, "color": "0F3971"},
                        {"prefix_bold": "• mAP@0.5: ", "text": "Đạt trên 0.85 (Độ chính xác trung bình ở ngưỡng IoU 0.5).", "size": 14, "color": "2563EB", "bullet": True},
                        {"prefix_bold": "• Precision (Độ chuẩn xác): ", "text": "Đạt trên 0.88 - Hầu hết các bounding box dự đoán đều trúng dải địa chỉ thật.", "size": 14, "color": "059669", "bullet": True},
                        {"prefix_bold": "• Recall (Độ bao phủ): ", "text": "Đạt trên 0.80 - Tỷ lệ bỏ sót địa chỉ rất thấp trên tập kiểm thử.", "size": 14, "color": "7C3AED", "bullet": True},
                        {"prefix_bold": "• Tốc độ xử lý (Inference Latency): ", "text": "~15ms cho YOLOv8n trên chip Apple M-series (MPS) và ~45ms cho OCR.", "size": 14, "color": "D97706", "bullet": True},
                        {"prefix_bold": "• Trọng lượng mô hình: ", "text": "Chỉ 6.6 MB (yolov8n.pt), cực kỳ gọn nhẹ cho thiết bị nhúng/mobile.", "size": 14, "color": "1E293B", "bullet": True}
                    ]
                },
                {
                    "type": "textbox", "id": 602,
                    "x": 6500000, "y": 1250000, "w": 5000000, "h": 5000000,
                    "paragraphs": [
                        {"text": "2. Phân tích ma trận nhầm lẫn (Confusion Matrix):", "size": 17, "bold": True, "color": "059669"},
                        {"text": "• True Positive đạt tỷ lệ vượt trội: Mô hình phân biệt rõ ràng giữa banner chân bảng hiệu và phần nền quảng cáo trung tâm.", "size": 13, "color": "1E293B", "bullet": True},
                        {"text": "• Quá trình hội tụ: Box Loss, Class Loss và DFL Loss giảm đều đặn sau 80 epochs mà không bị hiện tượng Overfitting.", "size": 13, "color": "1E293B", "bullet": True},
                        {"text": "• Lợi ích của imgsz=1280: Giúp nhận diện chính xác các biển hiệu chụp từ khoảng cách xa trên đường phố.", "size": 13, "color": "1E293B", "bullet": True}
                    ]
                }
            ]
        },

        # SLIDE 7: Tình huống biên thực tế & Giải pháp (Edge Cases)
        {
            "title": "Xử lý các tình huống biên trong thực tế",
            "elements": [
                {
                    "type": "textbox", "id": 701,
                    "x": 800000, "y": 1250000, "w": 5200000, "h": 5000000,
                    "paragraphs": [
                        {"text": "Tình huống 1: Biển hiệu siêu dài (test20.png)", "size": 16, "bold": True, "color": "DC2626"},
                        {"prefix_bold": "• Hiện tượng: ", "text": "Dòng địa chỉ rộng tới 3.400px (tỷ lệ > 10:1). YOLO chia đôi thành 2 box chồng lấn nhau (IoU ~0.45 < 0.70 NMS).", "size": 13, "color": "1E293B"},
                        {"prefix_bold": "• Hậu quả: ", "text": "OCR đọc riêng lẻ từng nửa khiến chữ bị trùng lặp và đứt đoạn ở giữa.", "size": 13, "color": "1E293B"},
                        {"text": "", "size": 6},
                        {"prefix_bold": "• Giải pháp kỹ thuật (Horizontal Line Fusion):", "text": "", "size": 14, "bold": True, "color": "059669"},
                        {"text": "Kiểm tra độ trùng lấn theo trục Y giữa các box cùng hàng (Y-overlap > 60%). Tự động hợp nhất 2 box thành 1 dải duy nhất trước khi đưa vào OCR.", "size": 13, "color": "1E293B", "indent_level": 1},
                        {"text": "Kết quả: Khôi phục trọn vẹn 100% dòng chữ liền mạch!", "size": 13, "color": "059669", "bold": True, "indent_level": 1}
                    ]
                },
                {
                    "type": "textbox", "id": 702,
                    "x": 6400000, "y": 1250000, "w": 5100000, "h": 5000000,
                    "paragraphs": [
                        {"text": "Tình huống 2: Nhầm lẫn Hotline / SĐT (test22.png)", "size": 16, "bold": True, "color": "DC2626"},
                        {"prefix_bold": "• Hiện tượng: ", "text": "Chân biển hiệu có 2 khối song song: Địa chỉ bên trái và Hotline bên phải, dùng chung màu vàng nền đỏ.", "size": 13, "color": "1E293B"},
                        {"prefix_bold": "• Hậu quả: ", "text": "Về mặt thị giác thuần túy, YOLO nhận diện cả 2 khối là dải chữ footer.", "size": 13, "color": "1E293B"},
                        {"text": "", "size": 6},
                        {"prefix_bold": "• Giải pháp kỹ thuật (Semantic Address Verification):", "text": "", "size": 14, "bold": True, "color": "059669"},
                        {"text": "Bộ lọc hậu xử lý kiểm tra chuỗi sau OCR: Nếu chứa các tiền tố điện thoại ('Hotline:', 'ĐT:', 'SĐT:', '09...') và không chứa từ khóa hành chính thì lập tức loại bỏ.", "size": 13, "color": "1E293B", "indent_level": 1},
                        {"text": "Kết quả: Giữ lại chuẩn xác duy nhất khối địa chỉ hợp lệ!", "size": 13, "color": "059669", "bold": True, "indent_level": 1}
                    ]
                }
            ]
        },

        # SLIDE 8: Đánh giá, Hạn chế & Hướng phát triển (Conclusion & Roadmap)
        {
            "title": "Đánh giá, Hạn chế & Hướng phát triển",
            "elements": [
                {
                    "type": "textbox", "id": 801,
                    "x": 800000, "y": 1250000, "w": 5200000, "h": 5000000,
                    "paragraphs": [
                        {"text": "1. Ưu điểm & Đóng góp của đồ án:", "size": 17, "bold": True, "color": "059669"},
                        {"text": "• Xây dựng thành công hệ thống trích xuất địa chỉ hoàn chỉnh, sẵn sàng ứng dụng thực tế.", "size": 13, "color": "1E293B", "bullet": True},
                        {"text": "• Khắc phục triệt để vấn đề nhiễu biển hiệu phức tạp đặc trưng tại đô thị Việt Nam.", "size": 13, "color": "1E293B", "bullet": True},
                        {"text": "• Kiến trúc linh hoạt, hỗ trợ chuyển đổi nhiều engine OCR (PaddleOCR, VietOCR, TrOCR).", "size": 13, "color": "1E293B", "bullet": True},
                        {"text": "• Chi phí tính toán thấp, dễ dàng triển khai trên thiết bị di động của tài xế.", "size": 13, "color": "1E293B", "bullet": True}
                    ]
                },
                {
                    "type": "textbox", "id": 802,
                    "x": 6400000, "y": 1250000, "w": 5100000, "h": 5000000,
                    "paragraphs": [
                        {"text": "2. Hạn chế & Hướng phát triển tiếp theo:", "size": 17, "bold": True, "color": "2563EB"},
                        {"prefix_bold": "• Hộp bao xoay (YOLOv8-OBB): ", "text": "Nâng cấp từ hộp chữ nhật sang bounding box xoay để xử lý góc chụp nghiêng phối cảnh mạnh.", "size": 13, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Tích hợp Geocoding API: ", "text": "Kết nối chuỗi địa chỉ vào Google Maps / OSM API để tự động đối chiếu tọa độ kinh độ - vĩ độ thực tế.", "size": 13, "color": "1E293B", "bullet": True},
                        {"prefix_bold": "• Đóng gói Mobile SDK: ", "text": "Chuyển đổi sang định dạng CoreML / ONNX Runtime để chạy trực tiếp trên smartphone khi không có Internet.", "size": 13, "color": "1E293B", "bullet": True},
                        {"text": "", "size": 10},
                        {"text": "CẢM ƠN THẦY VÀ CÁC BẠN ĐÃ LẮNG NGHE!", "size": 15, "bold": True, "color": "DC2626"}
                    ]
                }
            ]
        }
    ]

    num_slides = len(slides_def)

    with zipfile.ZipFile(OUTPUT_PATH, "w", zipfile.ZIP_DEFLATED) as z:
        # 1. [Content_Types].xml
        content_types = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
            '  <Default Extension="png" ContentType="image/png"/>',
            '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
            '  <Default Extension="xml" ContentType="application/xml"/>',
            '  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
            '  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
            '  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
        ]
        for i in range(1, num_slides + 1):
            content_types.append(
                f'  <Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            )
        content_types.append('</Types>')
        z.writestr("[Content_Types].xml", "\n".join(content_types))

        # 2. _rels/.rels
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>\n'
            '</Relationships>'
        )

        # 3. ppt/presentation.xml
        pres_lines = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">',
            '  <p:sldMasterIdLst>',
            '    <p:sldMasterId id="2147483648" r:id="rId1"/>',
            '  </p:sldMasterIdLst>',
            '  <p:sldIdLst>'
        ]
        for i in range(1, num_slides + 1):
            pres_lines.append(f'    <p:sldId id="{255 + i}" r:id="rId{i + 1}"/>')
        pres_lines.extend([
            '  </p:sldIdLst>',
            f'  <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="screen16x9"/>',
            '  <p:notesSz cx="6858000" cy="9144000"/>',
            '</p:presentation>'
        ])
        z.writestr("ppt/presentation.xml", "\n".join(pres_lines))

        # 4. ppt/_rels/presentation.xml.rels
        pres_rels = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        ]
        for i in range(1, num_slides + 1):
            pres_rels.append(
                f'  <Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            )
        pres_rels.append('</Relationships>')
        z.writestr("ppt/_rels/presentation.xml.rels", "\n".join(pres_rels))

        # 5. Slide Master & Layouts
        z.writestr(
            "ppt/slideMasters/slideMaster1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">\n'
            '  <p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>\n'
            '  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>\n'
            '  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>\n'
            '</p:sldMaster>'
        )
        z.writestr(
            "ppt/slideMasters/_rels/slideMaster1.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>\n'
            '</Relationships>'
        )

        z.writestr(
            "ppt/slideLayouts/slideLayout1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">\n'
            '  <p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>\n'
            '  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>\n'
            '</p:sldLayout>'
        )
        z.writestr(
            "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>\n'
            '</Relationships>'
        )

        # 6. Save Background Images in ppt/media/
        z.writestr("ppt/media/bg_title.png", title_bg_bytes)
        z.writestr("ppt/media/bg_content.png", content_bg_bytes)

        # 7. Construct Individual Slides
        for i, sdef in enumerate(slides_def, 1):
            is_title = sdef.get("is_title_slide", False)
            bg_target = "../media/bg_title.png" if is_title else "../media/bg_content.png"
            bg_rel_id = "rId2"

            # Shapes XML
            shapes_xml = []

            # 1. Background picture shape (fills slide 12192000 x 6858000)
            bg_pic = make_picture(pic_id=10, r_id=bg_rel_id, x=0, y=0, w=SLIDE_W, h=SLIDE_H, name="SlideBackground")
            shapes_xml.append(bg_pic)

            # 2. Slide Title (for content slides)
            slide_title = sdef.get("title", "")
            if slide_title:
                title_sp = make_text_box(
                    sp_id=20,
                    x=750000, y=360000, w=9800000, h=550000,
                    paragraphs=[
                        {"text": slide_title, "size": 24, "bold": True, "color": "0F3971"}
                    ]
                )
                shapes_xml.append(title_sp)

            # 3. Slide Elements (editable text boxes)
            for elem in sdef.get("elements", []):
                if elem["type"] == "textbox":
                    sp = make_text_box(
                        sp_id=elem["id"],
                        x=elem["x"], y=elem["y"], w=elem["w"], h=elem["h"],
                        paragraphs=elem["paragraphs"]
                    )
                    shapes_xml.append(sp)

            # Full slide XML
            slide_body = (
                f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                f'<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">\n'
                f'  <p:cSld>\n'
                f'    <p:spTree>\n'
                f'      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\n'
                f'      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>\n'
                f'      {"".join(shapes_xml)}\n'
                f'    </p:spTree>\n'
                f'  </p:cSld>\n'
                f'  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>\n'
                f'</p:sld>'
            )
            z.writestr(f"ppt/slides/slide{i}.xml", slide_body)

            # Slide relationships
            slide_rels = (
                f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                f'  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>\n'
                f'  <Relationship Id="{bg_rel_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{bg_target}"/>\n'
                f'</Relationships>'
            )
            z.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", slide_rels)

    print(f"--> Successfully generated editable PPTX: {OUTPUT_PATH.resolve()}")
    print(f"    Total slides: {num_slides}")
    print(f"    Size: {OUTPUT_PATH.stat().st_size / 1024:.1f} KB")

if __name__ == "__main__":
    build_presentation()

