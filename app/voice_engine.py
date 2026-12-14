"""Đổi giọng thời gian thực / Real-time voice conversion (OpenVoice v2 tone colour converter).

Không cần huấn luyện: hồ sơ giọng = vector đặc trưng trung bình trích từ bộ mẫu giọng.
No training: a voice profile is the mean speaker embedding of the sample recordings.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

from . import paths

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def load_audio(path: str | Path, sr: int) -> np.ndarray:
    import soundfile as sf
    import librosa
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if file_sr != sr:
        mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
    return mono.astype(np.float32)


class VoiceEngine:
    def __init__(self, device: str = "auto"):
        self.device_pref = device
        self.model = None
        self.hps = None
        self.device = "cpu"
        self.src_se = None   # giọng của bạn / your voice
        self.tgt_se = None   # giọng mục tiêu / target voice
        self.tau = 0.3
        self.lock = threading.Lock()

    @property
    def sr(self) -> int:
        return int(self.hps.data.sampling_rate) if self.hps else 22050

    def load(self, progress=None):
        if self.model is not None:
            return
        import torch
        from .ov import utils
        from .ov.models import SynthesizerTrn

        cfg = paths.ensure_model("openvoice_v2/config.json", progress)
        ckpt = paths.ensure_model("openvoice_v2/checkpoint.pth", progress)
        hps = utils.get_hparams_from_file(str(cfg))
        dev = "cpu"
        if self.device_pref in ("auto", "mps") and torch.backends.mps.is_available():
            dev = "mps"
        model = SynthesizerTrn(len(getattr(hps, "symbols", [])), hps.data.filter_length // 2 + 1,
                               n_speakers=hps.data.n_speakers, **hps.model).to(dev)
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)  # tệp chính thức của OpenVoice
        model.load_state_dict(state["model"], strict=False)
        model.eval()
        self.model, self.hps, self.device = model, hps, dev

    # --- đặc trưng giọng / speaker embedding ---
    def _spec(self, audio: np.ndarray):
        import torch
        from .ov.mel_processing import spectrogram_torch
        h = self.hps.data
        y = torch.from_numpy(np.clip(audio, -1, 1)).float().unsqueeze(0).to(self.device)
        return spectrogram_torch(y, h.filter_length, h.sampling_rate, h.hop_length, h.win_length, center=False)

    def embedding_from_audio(self, clips: list[np.ndarray]):
        import torch
        gs = []
        with torch.no_grad():
            for a in clips:
                if len(a) < self.sr:  # bỏ đoạn < 1 giây
                    continue
                spec = self._spec(a)
                gs.append(self.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1))
        if not gs:
            raise ValueError("Mẫu giọng quá ngắn / Samples are too short")
        return torch.stack(gs).mean(0).cpu()

    def embedding_from_files(self, files: list[str | Path], progress=None):
        clips = []
        for i, f in enumerate(files):
            a = load_audio(f, self.sr)
            # cắt đoạn dài thành các đoạn 10 s / split long files into 10 s windows
            step = self.sr * 10
            clips += [a[j:j + step] for j in range(0, len(a), step)]
            if progress:
                progress(i + 1, len(files))
        return self.embedding_from_audio(clips)

    def set_source(self, se):
        with self.lock:
            self.src_se = se

    def set_target(self, se):
        with self.lock:
            self.tgt_se = se

    @property
    def ready(self) -> bool:
        return self.model is not None and self.src_se is not None and self.tgt_se is not None

    def convert(self, audio: np.ndarray) -> np.ndarray:
        """Chuyển một đoạn âm thanh (float32, mono, self.sr)."""
        import torch
        with self.lock:
            src, tgt = self.src_se, self.tgt_se
        if not self.ready:
            return audio
        with torch.no_grad():
            spec = self._spec(audio)
            lengths = torch.LongTensor([spec.size(-1)]).to(self.device)
            out = self.model.voice_conversion(spec, lengths, sid_src=src.to(self.device),
                                              sid_tgt=tgt.to(self.device), tau=self.tau)[0][0, 0]
        out = out.float().cpu().numpy()
        n = len(audio)
        return out[:n] if len(out) >= n else np.pad(out, (0, n - len(out)))


class StreamConverter:
    """Chia luồng micro thành khối, có ngữ cảnh và crossfade để không bị rè.

    Splits the microphone stream into blocks with left context and crossfade.
    """

    def __init__(self, convert, sr: int, block_s=0.5, context_s=0.4, fade_s=0.04, gate_db=-45.0):
        self.convert = convert
        self.sr = sr
        self.block = int(block_s * sr)
        self.ctx = int(context_s * sr)
        self.fade = int(fade_s * sr)
        self.gate = 10 ** (gate_db / 20)
        self.history = np.zeros(self.ctx + self.fade, np.float32)
        self.prev_tail = np.zeros(self.fade, np.float32)
        self.pending = np.zeros(0, np.float32)
        self.win_in = np.linspace(0, 1, self.fade, dtype=np.float32)

    def push(self, samples: np.ndarray) -> list[np.ndarray]:
        """Nhận mẫu micro, trả về các khối đã chuyển (mỗi khối = self.block mẫu)."""
        self.pending = np.concatenate([self.pending, samples.astype(np.float32)])
        outs = []
        while len(self.pending) >= self.block:
            blk, self.pending = self.pending[:self.block], self.pending[self.block:]
            outs.append(self._process(blk))
        return outs

    def _process(self, blk: np.ndarray) -> np.ndarray:
        x = np.concatenate([self.history, blk])
        self.history = x[-(self.ctx + self.fade):]
        if np.sqrt(np.mean(blk ** 2)) < self.gate:
            y = np.zeros_like(x)
        else:
            y = self.convert(x)
        # vùng [-(block+fade) : -fade] là phần phát ra; fade cuối được giữ để hoà vào khối sau
        seg = y[-(self.block + self.fade):]
        out = seg[:self.block].copy()
        out[:self.fade] = out[:self.fade] * self.win_in + self.prev_tail * (1 - self.win_in)
        self.prev_tail = seg[self.block:].copy()
        return out
