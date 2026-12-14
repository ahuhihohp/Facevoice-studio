"""Thư mục dữ liệu & tải mô hình / Data folders and model downloads."""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

APP_NAME = "FaceVoiceStudio"


def data_dir() -> Path:
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


def sub(name: str) -> Path:
    p = data_dir() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


MODELS = lambda: sub("models")          # noqa: E731
CHARACTERS = lambda: sub("characters")  # noqa: E731
VOICES = lambda: sub("voices")          # noqa: E731

# Mỗi mô hình có nhiều nguồn dự phòng / several mirrors per model
DOWNLOADS = {
    "inswapper_128_fp16.onnx": [
        "https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx",
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/inswapper_128_fp16.onnx",
    ],
    "openvoice_v2/config.json": [
        "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/converter/config.json",
    ],
    "openvoice_v2/checkpoint.pth": [
        "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/converter/checkpoint.pth",
    ],
}


def ensure_model(name: str, progress=None) -> Path:
    """Tải mô hình nếu chưa có. progress(done_bytes, total_bytes, name)."""
    dest = MODELS() / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in DOWNLOADS[name]:
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FaceVoiceStudio/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total, name)
            tmp.replace(dest)
            return dest
        except Exception as e:  # thử nguồn tiếp theo / try next mirror
            last_err = e
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Không tải được / Could not download {name}: {last_err}")


def safe_name(s: str) -> str:
    keep = "".join(c if c.isalnum() or c in " -_" else "_" for c in s).strip()
    return keep or "untitled"
