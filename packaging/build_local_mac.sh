#!/bin/bash
# Tự build bộ cài .dmg trên chính MacBook — chỉ cần chạy 1 lệnh này.
# Build the .dmg installer on your own Mac — just run this one script.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> [1/5] Kiểm tra Xcode Command Line Tools / Checking Xcode Command Line Tools"
if ! xcode-select -p >/dev/null 2>&1; then
  xcode-select --install || true
  echo ">>> Một cửa sổ cài đặt đã mở. Bấm 'Install', đợi xong rồi chạy lại lệnh này."
  echo ">>> An installer window opened. Click 'Install', wait, then run this command again."
  exit 1
fi

echo "==> [2/5] Cài công cụ Python (uv) / Installing Python tooling (uv)"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> [3/5] Tạo môi trường Python 3.11 + cài thư viện (~10 phút) / Python 3.11 env + packages (~10 min)"
uv venv --allow-existing --python 3.11 .venv-build
source .venv-build/bin/activate
uv pip install cython "numpy>=1.26,<2" setuptools wheel
uv pip install -r requirements.txt -r requirements-build.txt pillow

echo "==> [4/5] Đóng gói ứng dụng (~5 phút) / Packaging the app (~5 min)"
python packaging/make_icon.py
echo "BUILD = \"$(date '+%Y-%m-%d %H:%M')\"" > app/_build.py
ARCH_LABEL=$( [ "$(uname -m)" = arm64 ] && echo AppleSilicon || echo Intel )
export ARCH_LABEL
pyinstaller --noconfirm --clean packaging/FaceVoiceStudio.spec

echo "==> [5/5] Tạo file .dmg / Creating the .dmg"
bash packaging/build_dmg.sh
echo
echo "XONG / DONE: $(ls dist/*.dmg)"
open dist
