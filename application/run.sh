#!/usr/bin/env bash
# Khởi động Local Web Server cho AddressOCR Application
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR" || exit 1

PYTHON_BIN="/opt/homebrew/Caskroom/miniforge/base/envs/AddressOCR/bin/python"
if [ ! -f "$PYTHON_BIN" ]; then
  PYTHON_BIN="python"
fi

echo "======================================================================"
echo "          KHỞI CHẠY STOREFRONT ADDRESS OCR LOCAL WEB SERVER           "
echo "======================================================================"
echo "--> Thư mục dự án: $PROJECT_DIR"
echo "--> Python       : $PYTHON_BIN"
echo "--> Địa chỉ truy cập UI: http://localhost:8000"
echo "======================================================================"

"$PYTHON_BIN" application/server.py --port 8000 --host localhost
