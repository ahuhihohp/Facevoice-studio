#!/bin/bash
# Phương án dự phòng: tự build bộ cài trên chính MacBook (Apple Silicon).
# Fallback: build the installer on your own Mac. Needs Python 3.11 (python.org) and Xcode Command Line Tools.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3.11}
$PY -m venv .venv-build
source .venv-build/bin/activate
pip install --upgrade pip wheel setuptools
pip install cython "numpy>=1.26,<2"
pip install -r requirements.txt -r requirements-build.txt pillow
python packaging/make_icon.py
pyinstaller --noconfirm --clean packaging/FaceVoiceStudio.spec
bash packaging/build_dmg.sh
open dist
