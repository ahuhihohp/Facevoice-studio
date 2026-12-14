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


class OrtRunner:
    def __init__(self, model_file, providers):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_file), sess_options=so, providers=providers)
        self.ins = [i.name for i in self.session.get_inputs()]
        self.outs = [o.name for o in self.session.get_outputs()]

    def __call__(self, blob, latent):
        return self.session.run(self.outs, {self.ins[0]: blob, self.ins[1]: latent})[0]


class TorchRunner:
    """Chạy mô hình thay mặt bằng PyTorch trên GPU Apple (MPS). / inswapper on the Apple GPU via PyTorch MPS."""

    def __init__(self, model_file, device="mps"):
        import torch
        cache = Path(model_file).with_suffix(".torch.pt")
        model = None
        if cache.exists():
            try:
                model = torch.load(cache, map_location="cpu", weights_only=False)
            except Exception:
                model = None
        if model is None:
            import onnx
            from onnx2torch import convert
            model = convert(onnx.load(str(model_file)))
            try:
                torch.save(model, cache)
            except Exception:
                pass
        self.torch = torch
        self.device = torch.device(device)
        self.model = model.eval().to(self.device)

    def __call__(self, blob, latent):
        t = self.torch
        with t.inference_mode():
            out = self.model(t.from_numpy(blob).to(self.device), t.from_numpy(latent).to(self.device))
            return out.float().cpu().numpy()


def _candidates(model_file):
    """Các cách chạy mô hình thay mặt để đo / swapper execution configs to benchmark."""
    import onnxruntime as ort
    cands = []
    try:
        import torch
        if torch.backends.mps.is_available():
            cands.append(("torch-mps", lambda: TorchRunner(model_file, "mps")))
    except Exception:
        pass
    if "CoreMLExecutionProvider" in ort.get_available_providers():
        cands += [
            ("coreml-mlprogram-all", lambda: OrtRunner(model_file, [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}), "CPUExecutionProvider"])),
            ("coreml-default", lambda: OrtRunner(model_file, ["CoreMLExecutionProvider", "CPUExecutionProvider"])),
        ]
    cands.append(("cpu", lambda: OrtRunner(model_file, ["CPUExecutionProvider"])))
    return cands


def _bench(runner, runs=4) -> float:
    blob = np.random.rand(1, 3, 128, 128).astype(np.float32)
    latent = np.random.rand(1, 512).astype(np.float32)
    runner(blob, latent)  # khởi động / warm-up
    runner(blob, latent)
    t = time.perf_counter()
    for _ in range(runs):
        runner(blob, latent)
    return (time.perf_counter() - t) / runs


CHOICE_VERSION = 2


def choose_swapper(model_file: Path, log=print):
    """Đo và chọn cách chạy nhanh nhất; nhớ lựa chọn trong models/swapper_choice.json."""
    import onnxruntime as ort
    cache = paths.MODELS() / "swapper_choice.json"
    cands = dict(_candidates(model_file))
    try:
        saved = json.loads(cache.read_text())
        if (saved.get("v") == CHOICE_VERSION and saved.get("ort") == ort.__version__
                and saved.get("choice") in cands):
            runner = cands[saved["choice"]]()
            runner(np.zeros((1, 3, 128, 128), np.float32), np.zeros((1, 512), np.float32))
            log(f"swapper: {saved['choice']} (saved, {saved.get('ms')} ms)")
            return runner, saved["choice"], saved.get("ms", 0) / 1000
    except Exception:
        pass
    best = None
    for label, make in cands.items():
        try:
            runner = make()
            dt = _bench(runner)
            log(f"swapper bench {label}: {dt * 1000:.0f} ms")
            if best is None or dt < best[0]:
                best = (dt, label, runner)
        except Exception as e:
            log(f"swapper bench {label}: failed ({str(e).splitlines()[0][:160] if str(e) else type(e).__name__})")
    dt, label, runner = best
    try:
        cache.write_text(json.dumps({"v": CHOICE_VERSION, "ort": ort.__version__, "choice": label,
                                     "ms": round(dt * 1000)}))
    except OSError:
        pass
    log(f"swapper: using {label} ({dt * 1000:.0f} ms)")
    return runner, label, dt


class FaceEngine:
    """Phát hiện khuôn mặt và thay bằng khuôn mặt nhân vật.

    Detects faces in each frame and replaces them with the character's face.
    """

    def __init__(self, det_size: int = 320):
        self.det_size = det_size
        self.analyser = None
        self.detector = None
        self.lmk106 = None
        self.runner = None
        self.model_ms = 0.0
        self.emap = None
        # chế độ song song: mô hình chạy ở luồng riêng, khung hình dán mặt mới nhất theo vị trí hiện tại
        # async mode: the model runs in its own thread; frames paste the newest face at the current position
        self.async_mode = None     # None = tự động / auto
        self._req = None
        self._fake = None
        self._cond = threading.Condition()
        self._worker = None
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
        self.runner, self.device_label, dt = choose_swapper(model_path)
        self.model_ms = dt * 1000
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
            self._fake = None
        return True

    def clear_source(self):
        with self.lock:
            self.source_face = self.latent = None
            self._fake = None

    # --- xử lý khung hình / process a frame ---
    @property
    def use_async(self) -> bool:
        if self.async_mode is not None:
            return self.async_mode
        return self.model_ms > 40  # chậm hơn ~25 khung/giây → chạy song song

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, int]:
        """Trả về (khung hình đã đổi mặt, số mặt đã thay)."""
        with self.lock:
            latent = self.latent
        if latent is None or self.runner is None:
            return frame, 0
        bboxes, kpss = self.detector.detect(frame, max_num=0, metric="default")
        if bboxes is None or len(bboxes) == 0:
            return frame, 0
        order = np.argsort(-(bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1]))
        if not self.all_faces or self.use_async:
            order = order[:1]
        out = frame.copy()
        done = 0
        for i in order:
            lm106 = None
            if self.mouth_keep and self.lmk106 is not None:
                from insightface.app.common import Face
                f = Face(bbox=bboxes[i, :4], kps=kpss[i], det_score=bboxes[i, 4])
                self.lmk106.get(frame, f)
                lm106 = f.landmark_2d_106
            done += self._swap_one(out, kpss[i], latent, lm106)
        if self.blend < 1.0:
            out = cv2.addWeighted(out, self.blend, frame, 1.0 - self.blend, 0)
        return out, done

    def _run_model(self, blob, latent):
        try:
            return self.runner(blob, latent)
        except Exception as e:  # lỗi giữa chừng → chuyển CPU / fall back to CPU
            if self.device_label == "cpu":
                raise
            print("swapper failed on", self.device_label, "→ CPU:", e)
            self.runner, self.device_label = OrtRunner(self.model_path, ["CPUExecutionProvider"]), "cpu"
            return self.runner(blob, latent)

    def _generate(self, aimg, latent):
        blob = cv2.dnn.blobFromImage(aimg, 1.0 / 255.0, (128, 128), (0, 0, 0), swapRB=True)
        pred = self._run_model(blob, latent)
        return np.clip(255 * pred[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)[:, :, ::-1]

    def _worker_loop(self):
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._req is not None)
                aimg, latent = self._req
                self._req = None
            try:
                t = time.perf_counter()
                fake = self._generate(aimg, latent)
                self.model_ms = 0.8 * self.model_ms + 0.2 * (time.perf_counter() - t) * 1000
                with self.lock:
                    if self.latent is latent:  # bỏ kết quả của nhân vật cũ / drop results for an old character
                        self._fake = fake
            except Exception as e:
                print("swap worker error:", e)

    def _swap_one(self, out, kps, latent, lm106) -> int:
        from insightface.utils import face_align
        aimg, M = face_align.norm_crop2(out, kps, 128)
        if self.use_async:
            if self._worker is None:
                self._worker = threading.Thread(target=self._worker_loop, daemon=True)
                self._worker.start()
            with self._cond:
                self._req = (aimg, latent)
                self._cond.notify()
            with self.lock:
                fake = self._fake
            if fake is None:
                return 0
        else:
            fake = self._generate(aimg, latent)
        self._paste(out, fake, M, lm106)
        return 1

    @staticmethod
    def _paste(out, fake, M, lm106):
        """Dán mặt đã tạo vào khung hình, chỉ trong vùng quanh mặt. / paste inside the face region only."""
        size = 128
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
