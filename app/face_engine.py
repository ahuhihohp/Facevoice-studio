"""Đổi khuôn mặt thời gian thực / Real-time face swap (InsightFace + inswapper)."""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from . import paths


def _providers():
    import onnxruntime as ort
    avail = ort.get_available_providers()
    order = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return [p for p in order if p in avail] or avail


def _on_cpu(model) -> bool:
    return model.session.get_providers() == ["CPUExecutionProvider"]


def _use_cpu(model):
    import onnxruntime as ort
    model.session = ort.InferenceSession(model.model_file, providers=["CPUExecutionProvider"])


def _session_works(session) -> bool:
    """Chạy thử 1 lần với dữ liệu giả; False nếu CoreML lỗi. / Dry run with dummy inputs."""
    feeds = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        dtype = np.float16 if "float16" in inp.type else np.float32
        feeds[inp.name] = np.random.rand(*shape).astype(dtype)
    try:
        session.run(None, feeds)
        return True
    except Exception as e:
        print("Provider test failed, using CPU:", e)
        return False


class FaceEngine:
    """Phát hiện khuôn mặt và thay bằng khuôn mặt nhân vật.

    Detects faces in each frame and replaces them with the character's face.
    """

    def __init__(self, det_size: int = 320):
        self.det_size = det_size
        self.analyser = None
        self.swapper = None
        self.source_face = None
        self.lock = threading.Lock()
        self.all_faces = False      # thay mọi khuôn mặt hay chỉ mặt lớn nhất
        self.mouth_keep = False     # giữ miệng thật (khẩu hình tự nhiên hơn)
        self.blend = 1.0            # 0..1 mức hoà trộn

    # --- tải mô hình / load models ---
    def load(self, progress=None):
        if self.analyser is not None:
            return
        import insightface
        from insightface.app import FaceAnalysis

        root = paths.MODELS()
        # Nhận diện mặt chạy CPU: CoreML lỗi với đầu ra kích thước động của mô hình phát hiện mặt.
        # Face analysis on CPU: CoreML fails on the detector's dynamic output shapes.
        analyser = FaceAnalysis(name="buffalo_l", root=str(root), providers=["CPUExecutionProvider"],
                                allowed_modules=["detection", "recognition", "landmark_2d_106"])
        analyser.prepare(ctx_id=0, det_size=(self.det_size, self.det_size))
        model_path = paths.ensure_model("inswapper_128_fp16.onnx", progress)
        swapper = insightface.model_zoo.get_model(str(model_path), providers=_providers())
        if not _session_works(swapper.session):
            _use_cpu(swapper)
        self.analyser, self.swapper = analyser, swapper

    # --- khuôn mặt nhân vật / character face ---
    def set_source_image(self, image_path: str | Path) -> bool:
        img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Không đọc được ảnh / Cannot read image")
        faces = self.analyser.get(img)
        if not faces:
            # thử ảnh lớn hơn cho ảnh nhân vật nhỏ / retry with upscaled image
            faces = self.analyser.get(cv2.resize(img, None, fx=2, fy=2))
        if not faces:
            return False
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        with self.lock:
            self.source_face = face
        return True

    def clear_source(self):
        with self.lock:
            self.source_face = None

    # --- xử lý khung hình / process a frame ---
    def process(self, frame: np.ndarray) -> tuple[np.ndarray, int]:
        """Trả về (khung hình đã đổi mặt, số mặt đã thay)."""
        with self.lock:
            src = self.source_face
        if src is None or self.swapper is None:
            return frame, 0
        faces = self.analyser.get(frame)
        if not faces:
            return frame, 0
        if not self.all_faces:
            faces = [max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))]
        out = frame
        for f in faces:
            try:
                swapped = self.swapper.get(out, f, src, paste_back=True)
            except Exception as e:
                if _on_cpu(self.swapper):
                    raise
                print("CoreML failed, switching swapper to CPU:", e)
                _use_cpu(self.swapper)
                swapped = self.swapper.get(out, f, src, paste_back=True)
            if self.mouth_keep and getattr(f, "landmark_2d_106", None) is not None:
                swapped = _restore_mouth(out, swapped, f.landmark_2d_106)
            out = swapped
        if self.blend < 1.0:
            out = cv2.addWeighted(out, self.blend, frame, 1.0 - self.blend, 0)
        return out, len(faces)


def _restore_mouth(original, swapped, lm106):
    """Dán lại vùng miệng thật để khẩu hình khớp giọng nói."""
    mouth = lm106[52:72].astype(np.int32)
    mask = np.zeros(original.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(mouth), 255)
    mask = cv2.GaussianBlur(cv2.dilate(mask, np.ones((9, 9), np.uint8)), (21, 21), 0)
    a = (mask.astype(np.float32) / 255.0)[..., None]
    return (original * a + swapped * (1 - a)).astype(np.uint8)
