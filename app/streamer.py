"""Đầu ra live: camera ảo + phát RTMP trực tiếp / Live outputs: virtual camera + direct RTMP."""
from __future__ import annotations

import os
import queue
import shutil
import subprocess
import tempfile
import threading

import numpy as np


class VirtualCam:
    """Camera ảo (cần OBS Studio ≥ 30 đã cài; bật 'Start Virtual Camera' một lần)."""

    def __init__(self):
        self.cam = None

    def start(self, width, height, fps=30):
        import pyvirtualcam
        self.cam = pyvirtualcam.Camera(width=width, height=height, fps=fps,
                                       fmt=pyvirtualcam.PixelFormat.BGR)
        return self.cam.device

    def send(self, frame_bgr: np.ndarray):
        if self.cam is not None:
            h, w = self.cam.height, self.cam.width
            if frame_bgr.shape[0] != h or frame_bgr.shape[1] != w:
                import cv2
                frame_bgr = cv2.resize(frame_bgr, (w, h))
            self.cam.send(frame_bgr)

    def stop(self):
        if self.cam is not None:
            self.cam.close()
            self.cam = None


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


class RtmpStreamer:
    """Đẩy hình (stdin) + tiếng (FIFO) tới máy chủ RTMP: YouTube, Facebook, TikTok…

    Pushes video (stdin) + audio (FIFO) to an RTMP server.
    """

    def __init__(self):
        self.proc = None
        self.fifo = None
        self.log = None
        self.log_path = None
        self.size = (0, 0)

    def start(self, url: str, width: int, height: int, fps: int = 30,
              audio_sr: int = 48000, bitrate_k: int = 3000):
        d = tempfile.mkdtemp(prefix="fvs")
        self.fifo = os.path.join(d, "audio.pcm")
        os.mkfifo(self.fifo)
        cmd = [ffmpeg_exe(), "-loglevel", "warning", "-y",
               "-thread_queue_size", "512", "-use_wallclock_as_timestamps", "1",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-i", "-",
               "-thread_queue_size", "512",  # tiếng tính giờ theo số mẫu / audio clocked by sample count
               "-f", "f32le", "-ar", str(audio_sr), "-ac", "1", "-i", self.fifo,
               "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
               "-pix_fmt", "yuv420p", "-r", str(fps), "-g", str(fps * 2),
               "-b:v", f"{bitrate_k}k", "-maxrate", f"{bitrate_k}k", "-bufsize", f"{bitrate_k * 2}k",
               "-af", "aresample=async=1000", "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
               "-fps_mode", "cfr", "-f", "flv", url]
        self.size = (width, height)
        # stderr ra file (ống không ai đọc sẽ đầy và làm ffmpeg treo)
        # stderr to a file: an unread pipe would fill up and stall ffmpeg
        self.log_path = os.path.join(d, "ffmpeg.log")
        self.log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.log)
        # hàng đợi riêng: luồng camera/âm thanh không bao giờ bị ffmpeg chặn
        # separate queues: camera/audio threads are never blocked by ffmpeg
        self.vq, self.aq = queue.Queue(maxsize=8), queue.Queue(maxsize=50)
        threading.Thread(target=self._video_writer, daemon=True).start()
        threading.Thread(target=self._audio_writer, daemon=True).start()

    def _video_writer(self):
        proc = self.proc
        while True:
            frame = self.vq.get()
            if frame is None or proc.poll() is not None:
                return
            try:
                proc.stdin.write(frame)
            except (BrokenPipeError, ValueError, OSError):
                return

    def _audio_writer(self):
        proc = self.proc
        try:
            fd = open(self.fifo, "wb", buffering=0)  # chờ ffmpeg mở FIFO / waits for ffmpeg
        except OSError:
            return
        while True:
            data = self.aq.get()
            if data is None or proc.poll() is not None:
                break
            try:
                fd.write(data)
            except (BrokenPipeError, ValueError, OSError):
                break
        try:
            fd.close()
        except OSError:
            pass

    @staticmethod
    def _put(q, item):
        try:
            q.put_nowait(item)
        except queue.Full:  # bỏ gói cũ nhất / drop the oldest
            try:
                q.get_nowait()
                q.put_nowait(item)
            except (queue.Empty, queue.Full):
                pass

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def send_video(self, frame_bgr: np.ndarray):
        if not self.alive:
            return
        if (frame_bgr.shape[1], frame_bgr.shape[0]) != self.size:
            import cv2
            frame_bgr = cv2.resize(frame_bgr, self.size)
        self._put(self.vq, frame_bgr.tobytes())

    def send_audio(self, mono_f32: np.ndarray):
        if self.alive:
            self._put(self.aq, np.asarray(mono_f32, np.float32).tobytes())

    def error_text(self) -> str:
        if self.proc is not None and self.proc.poll() not in (None, 0) and self.log_path:
            with open(self.log_path, "rb") as f:
                return f.read().decode(errors="ignore")[-600:]
        return ""

    def stop(self):
        if self.proc is None:
            return
        for q in (self.vq, self.aq):
            self._put(q, None)
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        # mở FIFO để giải phóng luồng ghi nếu ffmpeg chưa từng mở nó
        # open the FIFO once so a writer still waiting on it is released
        try:
            os.close(os.open(self.fifo, os.O_RDONLY | os.O_NONBLOCK))
        except OSError:
            pass
        try:
            self.log.close()
        except OSError:
            pass
        shutil.rmtree(os.path.dirname(self.fifo), ignore_errors=True)
        self.proc = self.fifo = None
