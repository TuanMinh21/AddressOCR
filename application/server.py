import os
import sys
import json
import time
import base64
import urllib.parse
from pathlib import Path
from http.server import HTTPServer, SimpleHTTPRequestHandler, ThreadingHTTPServer

# Add project root to sys.path so pipeline.py can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from pipeline import AddressExtractor
except ImportError as e:
    print(f"Error importing AddressExtractor from pipeline.py: {e}")
    sys.exit(1)

# Global extractor cache: {(weights_path, ocr_engine): AddressExtractor}
EXTRACTOR_CACHE = {}

def get_available_models():
    """Returns a list of detected model weights for the UI."""
    models = []
    
    # Resolve primary YOLO26n checkpoint (prefer newly trained best_yolo26n.pt, fallback to best_yolov26n.pt)
    yolo26_path = (
        "weights/best_yolo26n.pt"
        if (PROJECT_ROOT / "weights/best_yolo26n.pt").exists()
        else "weights/best_yolov26n.pt"
    )

    # Candidate model configurations
    candidates = [
        {"id": "yolo26n", "name": "YOLO26 Nano (NMS-Free Dual-Head)", "path": yolo26_path, "default": True, "type": "YOLO"},
        {"id": "yolov8n", "name": "YOLOv8 Nano", "path": "weights/best_yolov8n.pt", "default": False, "type": "YOLO"},
        {"id": "best_pt", "name": "YOLO Default (weights/best.pt)", "path": "weights/best.pt", "default": False, "type": "YOLO"},
        {"id": "rcnn_mobilenet", "name": "Faster R-CNN MobileNetV3-Large", "path": "weights/best_faster_rcnn_mobilenet.pth", "default": False, "type": "Faster R-CNN"},
    ]
    
    # Also scan runs/detect/ for any newly trained checkpoints
    # runs_dir = PROJECT_ROOT / "runs" / "detect"
    # if runs_dir.exists():
    #     for pt in runs_dir.glob("*/weights/best.p*"):
    #         rel_path = str(pt.relative_to(PROJECT_ROOT))
    #         run_name = pt.parent.parent.name
    #         m_type = "Faster R-CNN" if pt.suffix == ".pth" else "YOLO"
    #         candidates.append({
    #             "id": run_name,
    #             "name": f"{m_type} ({run_name})",
    #             "path": rel_path,
    #             "default": False,
    #             "type": m_type
    #         })

    # Filter to only existing files on disk
    for c in candidates:
        full_p = PROJECT_ROOT / c["path"]
        if full_p.exists() and not any(m["path"] == c["path"] for m in models):
            models.append(c)

    return models

def get_available_samples():
    """Lists available sample images from data/images/val."""
    val_dir = PROJECT_ROOT / "data" / "images" / "val"
    if not val_dir.exists():
        return []
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    samples = sorted([f.name for f in val_dir.iterdir() if f.suffix.lower() in valid_exts and not f.name.startswith(".")])
    return samples

class AddressOCRRequestHandler(SimpleHTTPRequestHandler):
    """HTTP Request Handler providing REST API and serving UI assets."""

    def __init__(self, *args, **kwargs):
        static_dir = os.path.join(os.path.dirname(__file__), "static")
        super().__init__(*args, directory=static_dir, **kwargs)

    def _send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/models":
            models = get_available_models()
            ocr_engines = [
                {"id": "paddle", "name": "PaddleOCR (Việt Hóa Scene-Text, Khuyên dùng)", "default": True},
                {"id": "vietocr", "name": "VietOCR (VGG Transformer)", "default": False},
            ]
            self._send_json({"models": models, "ocr_engines": ocr_engines})
            return

        elif path == "/api/samples":
            samples = get_available_samples()
            self._send_json({"samples": samples})
            return

        elif path == "/sample_image":
            query = urllib.parse.parse_qs(parsed.query)
            filename = query.get("name", [""])[0]
            if not filename:
                self.send_error(400, "Missing sample filename")
                return
            safe_name = os.path.basename(filename)
            file_path = PROJECT_ROOT / "data" / "images" / "val" / safe_name
            if not file_path.exists():
                self.send_error(404, "Sample image not found")
                return

            ext = file_path.suffix.lower()
            content_type = "image/png" if ext == ".png" else "image/jpeg"

            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(file_path.stat().st_size))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            with open(file_path, "rb") as f:
                self.wfile.write(f.read())
            return

        # Default: Serve static files or index.html
        if path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/extract":
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length == 0:
                self._send_json({"error": "Empty request body"}, 400)
                return

            try:
                body_str = self.rfile.read(content_length).decode("utf-8")
                payload = json.loads(body_str)
            except Exception as e:
                self._send_json({"error": f"Invalid JSON payload: {str(e)}"}, 400)
                return

            weights_path = payload.get("weights_path", "weights/best_yolov26n.pt")
            ocr_engine = payload.get("ocr_engine", "paddle")
            conf_threshold = float(payload.get("conf", 0.35))
            padding = int(payload.get("padding", 4))
            sample_name = payload.get("sample_name", "")
            image_b64 = payload.get("image_base64", "")

            # Resolve input image path
            uploads_dir = PROJECT_ROOT / "application" / "uploads"
            uploads_dir.mkdir(parents=True, exist_ok=True)
            input_image_path = None

            if sample_name:
                safe_name = os.path.basename(sample_name)
                candidate = PROJECT_ROOT / "data" / "images" / "val" / safe_name
                if candidate.exists():
                    input_image_path = str(candidate)

            if not input_image_path and image_b64:
                # Decode uploaded image
                try:
                    if "," in image_b64:
                        image_b64 = image_b64.split(",", 1)[1]
                    img_data = base64.b64decode(image_b64)
                    temp_input = uploads_dir / f"input_{int(time.time()*1000)}.jpg"
                    with open(temp_input, "wb") as f:
                        f.write(img_data)
                    input_image_path = str(temp_input)
                except Exception as e:
                    self._send_json({"error": f"Failed to decode base64 image: {str(e)}"}, 400)
                    return

            if not input_image_path or not os.path.exists(input_image_path):
                self._send_json({"error": "No valid image provided"}, 400)
                return

            # Resolve model weights path
            abs_weights = PROJECT_ROOT / weights_path
            if not abs_weights.exists():
                # Fallback to default weights/best.pt if specified not found
                abs_weights = PROJECT_ROOT / "weights" / "best.pt"
                if not abs_weights.exists():
                    self._send_json({"error": f"Weights not found at '{weights_path}'"}, 400)
                    return

            # Retrieve or initialize cached AddressExtractor
            cache_key = (str(abs_weights), ocr_engine)
            start_load = time.time()
            if cache_key not in EXTRACTOR_CACHE:
                try:
                    print(f"--> Initializing Extractor with weights '{abs_weights.name}', OCR '{ocr_engine}'...")
                    extractor = AddressExtractor(
                        yolo_weights_path=str(abs_weights),
                        conf_threshold=conf_threshold,
                        ocr_engine=ocr_engine
                    )
                    EXTRACTOR_CACHE[cache_key] = extractor
                except Exception as e:
                    self._send_json({"error": f"Failed to load model: {str(e)}"}, 500)
                    return
            else:
                extractor = EXTRACTOR_CACHE[cache_key]
                extractor.conf_threshold = conf_threshold

            # Run extraction
            start_infer = time.time()
            try:
                result = extractor.extract(input_image_path, padding=padding, conf=conf_threshold)
            except Exception as e:
                self._send_json({"error": f"Extraction error: {str(e)}"}, 500)
                return
            infer_duration = (time.time() - start_infer) * 1000.0  # in ms

            # Generate visual output
            vis_output_path = uploads_dir / f"vis_{int(time.time()*1000)}.jpg"
            try:
                extractor.visualize(input_image_path, result, output_path=str(vis_output_path))
                with open(vis_output_path, "rb") as vf:
                    vis_b64 = "data:image/jpeg;base64," + base64.b64encode(vf.read()).decode("utf-8")
                # Clean up temporary visualization file
                try:
                    os.remove(vis_output_path)
                except Exception:
                    pass
            except Exception as e:
                print(f"Warning: Visualization failed: {e}")
                vis_b64 = None

            # Clean up uploaded temporary input if created
            if "uploads" in str(input_image_path) and os.path.exists(input_image_path):
                try:
                    os.remove(input_image_path)
                except Exception:
                    pass

            response_data = {
                "status": result.get("status", "unknown"),
                "address": result.get("address", ""),
                "engine": ocr_engine,
                "model_path": weights_path,
                "model_type": getattr(extractor, "detector_type", "YOLO").upper(),
                "latency_ms": round(infer_duration, 1),
                "detections": result.get("detections", []),
                "image_size": result.get("image_size", [0, 0]),
                "visualized_image": vis_b64
            }
            self._send_json(response_data)
            return

        self.send_error(404, "Endpoint not found")

def run_server(port=8000, host="localhost"):
    server_address = (host, port)
    httpd = ThreadingHTTPServer(server_address, AddressOCRRequestHandler)
    print("=" * 70)
    print("       VIETNAMESE STOREFRONT ADDRESS OCR - LOCAL SERVER       ")
    print("=" * 70)
    print(f"--> Server running at: http://{host}:{port}/")
    print(f"--> Static UI folder : {PROJECT_ROOT / 'application' / 'static'}")
    print(f"--> Detected models  : {len(get_available_models())} checkpoints")
    print(f"--> Detected samples : {len(get_available_samples())} validation images")
    print("Press Ctrl+C to stop the server.")
    print("=" * 70)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n--> Shutting down server gracefully...")
        httpd.server_close()
        print("--> Server stopped.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Vietnamese Address OCR Local Web Server")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind server (default: 8000)")
    parser.add_argument("--host", type=str, default="localhost", help="Host address (default: localhost)")
    args = parser.parse_args()
    run_server(port=args.port, host=args.host)
