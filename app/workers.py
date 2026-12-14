"""Luồng xử lý camera và âm thanh / Camera and audio processing threads."""
from __future__ import annotations

import queue
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .voice_engine import StreamConverter


def list_cameras(max_n: int = 5) -> list[int]:
    found = []
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    for i in range(max_n):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            found.append(i)
        cap.release()
    return found or [0]


class VideoWorker(QThread):
    frame = Signal(QImage)
    stats = Signal(float, int)
    failed = Signal(str)

    def __init__(self, face_engine, cam_index=0, size=(1280, 720), mirror=True):
        super().__init__()
        self.face = face_engine
        self.cam_index, self.size, self.mirror = cam_index, size, mirror
        self.swap = True
        self.sinks = []           # hàm nhận khung BGR / callables receiving BGR frames
        self.sinks_lock = threading.Lock()
        self._run = True

    def add_sink(self, fn):
        with self.sinks_lock:
            self.sinks.append(fn)

    def remove_sink(self, fn):
        with self.sinks_lock:
            if fn in self.sinks:
                self.sinks.remove(fn)

    def stop(self):
        self._run = False
        self.wait(3000)

    def run(self):
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        cap = None
        for _ in range(3):  # lần đầu macOS có thể đang hỏi quyền / first try may be waiting on permission
            cap = cv2.VideoCapture(self.cam_index, backend)
            if cap.isOpened():
                break
            cap.release()
            time.sleep(1.5)
        if cap is None or not cap.isOpened():
            self.failed.emit("camera")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        # luồng đọc camera riêng: luôn xử lý khung hình mới nhất, không chờ camera
        # separate grabber thread: always process the newest frame, never wait on the camera
        latest = {"img": None, "n": 0}
        cond = threading.Condition()

        def grab():
            while self._run:
                ok, im = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                with cond:
                    latest["img"], latest["n"] = im, latest["n"] + 1
                    cond.notify()

        grabber = threading.Thread(target=grab, daemon=True)
        grabber.start()
        t0, n, seen = time.time(), 0, 0
        while self._run:
            with cond:
                cond.wait_for(lambda: latest["n"] != seen or not self._run, timeout=0.5)
                img, cur = latest["img"], latest["n"]
            if img is None or cur == seen:
                continue
            seen = cur
            if self.mirror:
                img = cv2.flip(img, 1)
            faces = 0
            if self.swap:
                try:
                    img, faces = self.face.process(img)
                except Exception as e:  # không dừng luồng vì một khung lỗi
                    print("face error:", e)
            with self.sinks_lock:
                sinks = list(self.sinks)
            for s in sinks:
                try:
                    s(img)
                except Exception as e:
                    print("sink error:", e)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self.frame.emit(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())
            n += 1
            if time.time() - t0 >= 1.0:
                self.stats.emit(n / (time.time() - t0), faces)
                t0, n = time.time(), 0
        grabber.join(timeout=2)
        cap.release()


class AudioPipeline:
    """Micro → (đổi giọng) → thiết bị đầu ra (+ nghe lại, + RTMP)."""

    IO_SR = 48000

    def __init__(self, voice_engine, in_dev=None, out_dev=None, monitor_dev=None,
                 block_ms=500, gate_db=-45.0, on_stats=None):
        self.voice = voice_engine
        self.in_dev, self.out_dev, self.monitor_dev = in_dev, out_dev, monitor_dev
        self.block_ms, self.gate_db = block_ms, gate_db
        self.on_stats = on_stats
        self.enabled = True
        self.in_q: queue.Queue = queue.Queue()
        self.out_bufs = {}
        self.sinks = []
        self.streams = []
        self._run = False

    def _make_out(self, dev):
        import sounddevice as sd
        buf = {"data": np.zeros(0, np.float32), "lock": threading.Lock()}

        def cb(outdata, frames, t, status):
            with buf["lock"]:
                d = buf["data"]
                n = min(frames, len(d))
                outdata[:n, 0] = d[:n]
                outdata[n:, 0] = 0
                buf["data"] = d[n:]
                # tránh trễ tích luỹ / drop excess backlog (> 1.5 s)
                if len(buf["data"]) > self.IO_SR * 1.5:
                    buf["data"] = buf["data"][-int(self.IO_SR * 0.3):]
            if outdata.shape[1] > 1:
                outdata[:, 1:] = outdata[:, :1]

        ch = min(2, sd.query_devices(dev)["max_output_channels"]) if dev is not None else 1
        st = sd.OutputStream(device=dev, samplerate=self.IO_SR, channels=max(1, ch),
                             dtype="float32", callback=cb, blocksize=512)
        self.out_bufs[id(st)] = buf
        return st

    def start(self):
        import sounddevice as sd
        self._run = True

        def in_cb(indata, frames, t, status):
            self.in_q.put(indata[:, 0].copy())

        self.streams = [sd.InputStream(device=self.in_dev, samplerate=self.IO_SR, channels=1,
                                       dtype="float32", callback=in_cb, blocksize=1024)]
        seen = set()
        for d in (self.out_dev, self.monitor_dev):
            key = "default" if d is None else d
            if key in seen or d == -1:
                continue
            seen.add(key)
            self.streams.append(self._make_out(d))
        for s in self.streams:
            s.start()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        import soxr
        vsr = self.voice.sr
        conv = StreamConverter(self.voice.convert, vsr, block_s=self.block_ms / 1000, gate_db=self.gate_db)
        t_proc, t_audio = 0.0, 0.0
        last = time.time()
        while self._run:
            try:
                chunk = self.in_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.enabled and self.voice.ready:
                t = time.time()
                blocks = conv.push(soxr.resample(chunk, self.IO_SR, vsr))
                if not blocks:
                    continue
                t_proc += time.time() - t
                out = soxr.resample(np.concatenate(blocks), vsr, self.IO_SR).astype(np.float32)
                t_audio += len(out) / self.IO_SR
            else:
                out = chunk
            out = np.clip(out, -1, 1)
            for b in self.out_bufs.values():
                with b["lock"]:
                    b["data"] = np.concatenate([b["data"], out])
            for s in list(self.sinks):
                try:
                    s(out)
                except Exception:
                    pass
            if self.on_stats and time.time() - last > 1 and t_audio > 0:
                self.on_stats(int(self.block_ms * 1.08 + 40), t_audio / max(t_proc, 1e-6))
                last, t_proc, t_audio = time.time(), 0.0, 0.0

    def stop(self):
        self._run = False
        for s in self.streams:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        self.streams, self.out_bufs = [], {}


def record_seconds(seconds: float, device=None, sr: int = 48000) -> np.ndarray:
    import sounddevice as sd
    data = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=device)
    sd.wait()
    return data[:, 0]
