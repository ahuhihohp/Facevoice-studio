"""Đổi khuôn mặt thời gian thực / Real-time face swap (InsightFace + inswapper).

Tối ưu cho Apple Silicon / tuned for Apple Silicon:
- Mỗi khung hình chỉ chạy phát hiện mặt (không nhận dạng danh tính).
- Mô hình thay mặt chạy trên cấu hình nhanh nhất đo được ngay trên máy (CoreML/CPU), ghi nhớ lựa chọn.
- Dán mặt chỉ trong vùng quanh khuôn mặt, không xử lý cả khung hình.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import paths

SWAPPER_FILE = "inswapper_128_fp16.onnx"


def _candidates():
    """Các cấu hình chạy mô hình thay mặt để đo / swapper execution configs to benchmark."""
    import onnxruntime as ort
    cands = []
    if "CoreMLExecutionProvider" in ort.get_available_providers():
        cands += [
            ("coreml-mlprogram-all", [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}), "CPUExecutionProvider"]),
            ("coreml-mlprogram-gpu", [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}), "CPUExecutionProvider"]),
            ("coreml-default", ["CoreMLExecutionProvider", "CPUExecutionProvider"]),
        ]
    cands.append(("cpu", ["CPUExecutionProvider"]))
    return cands


def _dummy_feed(session):
    feeds = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        dtype = np.float16 if "float16" in inp.type else np.float32
        feeds[inp.name] = np.random.rand(*shape).astype(dtype)
    return feeds


def _make_session(model_file, providers):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_file), sess_options=so, providers=providers)


def _bench(session, runs=4) -> float:
    feed = _dummy_feed(session)
    session.run(None, feed)  # khởi động / warm-up
    t = time.perf_counter()
    for _ in range(runs):
        session.run(None, feed)
    return (time.perf_counter() - t) / runs


def choose_swapper_session(model_file: Path, log=print):
    """Đo và chọn cấu hình nhanh nhất; nhớ lựa chọn trong models/swapper_choice.json."""
    import onnxruntime as ort
    cache = paths.MODELS() / "swapper_choice.json"
    cands = dict(_candidates())
    try:
        saved = json.loads(cache.read_text())
        if saved.get("ort") == ort.__version__ and saved.get("choice") in cands:
            sess = _make_session(model_file, cands[saved["choice"]])
            sess.run(None, _dummy_feed(sess))
            log(f"swapper: {saved['choice']} (saved, {saved.get('ms')} ms)")
            return sess, saved["choice"]
    except Exception:
        pass
    best = None
    for label, providers in cands.items():
        try:
            sess = _make_session(model_file, providers)
            dt = _bench(sess)
            log(f"swapper bench {label}: {dt * 1000:.0f} ms")
            if best is None or dt < best[0]:
                best = (dt, label, sess)
        except Exception as e:
            log(f"swapper bench {label}: failed ({str(e).splitlines()[0][:160]})")
    dt, label, sess = best
    try:
        cache.write_text(json.dumps({"ort": ort.__version__, "choice": label, "ms": round(dt * 1000)}))
    except OSError:
        pass
    log(f"swapper: using {label} ({dt * 1000:.0f} ms)")
    return sess, label


class FaceEngine:
    """Phát hiện khuôn mặt và thay bằng khuôn mặt nhân vật.

    Detects faces in each frame and replaces them with the character's face.
    """

    def __init__(self, det_size: int = 320):
        self.det_size = det_size
        self.analyser = None
        self.detector = None
        self.lmk106 = None
        self.session = None
        self.emap = None
        self.device_label = "?"
        self.source_face = None
        self.latent = None
        self.lock = threading.Lock()
        self.all_faces = False      # thay mọi khuôn mặt hay chỉ mặt lớn nhất
        self.mouth_keep = False     # giữ miệng thật (khẩu hình tự nhiên hơn)
        self.blend = 1.0            # 0..1 mức hoà trộn

    # --- tải mô hình / load models ---
    def load(self, progress=None):
        if self.analyser is not None:
            return
        import onnx
        from onnx import numpy_helper
        from insightface.app import FaceAnalysis

        # Phân tích mặt chạy CPU: CoreML lỗi với đầu ra kích thước động của mô hình phát hiện mặt.
        # Face analysis on CPU: CoreML fails on the detector's dynamic output shapes.
        analyser = FaceAnalysis(name="buffalo_l", root=str(paths.MODELS()), providers=["CPUExecutionProvider"],
                                allowed_modules=["detection", "recognition", "landmark_2d_106"])
        analyser.prepare(ctx_id=0, det_size=(self.det_size, self.det_size))
        model_path = paths.ensure_model(SWAPPER_FILE, progress)
        self.emap = numpy_helper.to_array(onnx.load(str(model_path)).graph.initializer[-1])
        self.session, self.device_label = choose_swapper_session(model_path)
        self.in_names = [i.name for i in self.session.get_inputs()]
        self.out_names = [o.name for o in self.session.get_outputs()]
        self.model_path = model_path
        self.detector = analyser.models["detection"]
        self.lmk106 = analyser.models.get("landmark_2d_106")
        self.analyser = analyser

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
        latent = face.normed_embedding.reshape((1, -1)) @ self.emap
        latent = (latent / np.linalg.norm(latent)).astype(np.float32)
        with self.lock:
            self.source_face, self.latent = face, latent
        return True

    def clear_source(self):
        with self.lock:
            self.source_face = self.latent = None

    # --- xử lý khung hình / process a frame ---
    def process(self, frame: np.ndarray) -> tuple[np.ndarray, int]:
        """Trả về (khung hình đã đổi mặt, số mặt đã thay)."""
        with self.lock:
            latent = self.latent
        if latent is None or self.session is None:
            return frame, 0
        bboxes, kpss = self.detector.detect(frame, max_num=0, metric="default")
        if bboxes is None or len(bboxes) == 0:
            return frame, 0
        order = np.argsort(-(bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1]))
        if not self.all_faces:
            order = order[:1]
        out = frame.copy()
        for i in order:
            lm106 = None
            if self.mouth_keep and self.lmk106 is not None:
                from insightface.app.common import Face
                f = Face(bbox=bboxes[i, :4], kps=kpss[i], det_score=bboxes[i, 4])
                self.lmk106.get(frame, f)
                lm106 = f.landmark_2d_106
            self._swap_one(out, kpss[i], latent, lm106, frame)
        if self.blend < 1.0:
            out = cv2.addWeighted(out, self.blend, frame, 1.0 - self.blend, 0)
        return out, len(order)

    def _run_model(self, blob, latent):
        try:
            return self.session.run(self.out_names, {self.in_names[0]: blob, self.in_names[1]: latent})[0]
        except Exception as e:  # CoreML lỗi giữa chừng → chuyển CPU / fall back to CPU
            if self.device_label == "cpu":
                raise
            print("swapper failed on", self.device_label, "→ CPU:", e)
            self.session = _make_session(self.model_path, ["CPUExecutionProvider"])
            self.device_label = "cpu"
            return self.session.run(self.out_names, {self.in_names[0]: blob, self.in_names[1]: latent})[0]

    def _swap_one(self, out, kps, latent, lm106, original):
        from insightface.utils import face_align
        size = 128
        aimg, M = face_align.norm_crop2(out, kps, size)
        blob = cv2.dnn.blobFromImage(aimg, 1.0 / 255.0, (size, size), (0, 0, 0), swapRB=True)
        pred = self._run_model(blob, latent)
        fake = np.clip(255 * pred[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)[:, :, ::-1]

        # dán lại chỉ trong vùng quanh mặt / paste back inside the face region only
        IM = cv2.invertAffineTransform(M)
        corners = np.array([[0, 0, 1], [size, 0, 1], [0, size, 1], [size, size, 1]], np.float32) @ IM.T
        H, W = out.shape[:2]
        x0, y0 = np.floor(corners.min(0)).astype(int) - 4
        x1, y1 = np.ceil(corners.max(0)).astype(int) + 4
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        IMr = IM.copy()
        IMr[:, 2] -= (x0, y0)
        w, h = x1 - x0, y1 - y0
        fake_r = cv2.warpAffine(fake, IMr, (w, h), borderValue=0.0).astype(np.float32)
        mask = cv2.warpAffine(np.full((size, size), 255, np.float32), IMr, (w, h), borderValue=0.0)
        mask[mask > 20] = 255
        ys, xs = np.where(mask == 255)
        if len(ys) == 0:
            return
        msize = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
        k = max(msize // 10, 10)
        mask = cv2.erode(mask, np.ones((k, k), np.uint8), iterations=1)
        k = max(msize // 20, 5)
        mask = cv2.GaussianBlur(mask, (2 * k + 1, 2 * k + 1), 0) / 255.0
        if lm106 is not None:
            mouth = (lm106[52:72] - (x0, y0)).astype(np.int32)
            mm = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(mm, cv2.convexHull(mouth), 255)
            mm = cv2.GaussianBlur(cv2.dilate(mm, np.ones((9, 9), np.uint8)), (21, 21), 0) / 255.0
            mask = mask * (1 - mm)
        mask = mask[..., None]
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (mask * fake_r + (1 - mask) * roi).astype(np.uint8)
