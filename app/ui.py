"""Cửa sổ chính song ngữ / Bilingual main window."""
from __future__ import annotations

import shutil
import traceback
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QThread, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPushButton, QSizePolicy, QSlider, QSpinBox, QSplitter, QTabWidget, QTextBrowser,
    QVBoxLayout, QWidget,
)

from . import paths
from .face_engine import FaceEngine
from .i18n import lang, set_lang, tr
from .voice_engine import VoiceEngine

IMG_EXT = "*.png *.jpg *.jpeg *.webp *.bmp"
AUDIO_EXT = "*.wav *.mp3 *.flac *.ogg *.m4a *.aiff"
RESOLUTIONS = [(1280, 720), (1920, 1080), (960, 540), (640, 480)]


class Task(QThread):
    """Chạy hàm nặng ở nền / run heavy work off the UI thread."""
    done = Signal(object)
    error = Signal(str)
    progress = Signal(str)

    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args

    def run(self):
        try:
            self.done.emit(self.fn(*self.args))
        except Exception as e:
            traceback.print_exc()
            self.error.emit(str(e))


def audio_devices():
    try:
        import sounddevice as sd
        devs = sd.query_devices()
    except Exception:
        return [], []
    ins = [(i, d["name"]) for i, d in enumerate(devs) if d["max_input_channels"] > 0]
    outs = [(i, d["name"]) for i, d in enumerate(devs) if d["max_output_channels"] > 0]
    return ins, outs


class MainWindow(QMainWindow):
    voice_stats = Signal(int, float)
    status_msg = Signal(str)

    def __init__(self):
        super().__init__()
        self.settings = QSettings("FaceVoiceStudio", "FaceVoiceStudio")
        set_lang(self.settings.value("lang", "vi"))
        self.face = FaceEngine()
        self.voice = VoiceEngine()
        self.video = None
        self.audio = None
        self.vcam = None
        self.rtmp = None
        self.live = False
        self.tasks = []
        self.face_ready = self.voice_ready = False
        self.cameras = [0]
        self._build()
        self.retranslate()
        self.refresh_characters()
        self.refresh_voices()
        self.refresh_devices()
        self.voice_stats.connect(self._on_voice_stats)
        self.status_msg.connect(self.status.setText)
        self._load_models()

    # ---------- dựng giao diện / build ----------
    def _build(self):
        self.resize(1320, 820)
        root = QWidget()
        self.setCentralWidget(root)
        v = QVBoxLayout(root)

        top = QHBoxLayout()
        self.title = QLabel()
        self.title.setStyleSheet("font-size:22px;font-weight:800")
        self.live_badge = QLabel()
        self.live_badge.setStyleSheet("background:#e4002b;color:white;font-weight:800;padding:4px 10px")
        self.live_badge.hide()
        self.lang_lbl = QLabel()
        self.lang_box = QComboBox()
        self.lang_box.addItem("Tiếng Việt", "vi")
        self.lang_box.addItem("English", "en")
        self.lang_box.setCurrentIndex(1 if lang() == "en" else 0)
        self.lang_box.currentIndexChanged.connect(self._lang_changed)
        top.addWidget(self.title)
        top.addWidget(self.live_badge)
        top.addStretch()
        top.addWidget(self.lang_lbl)
        top.addWidget(self.lang_box)
        v.addLayout(top)

        split = QSplitter()
        v.addWidget(split, 1)

        left = QWidget()
        lv = QVBoxLayout(left)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(640, 360)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.preview.setStyleSheet("background:#111;color:#888")
        self.fps_lbl = QLabel()
        self.voice_lbl = QLabel()
        lv.addWidget(self.preview, 1)
        lv.addWidget(self.fps_lbl)
        lv.addWidget(self.voice_lbl)
        split.addWidget(left)

        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(430)
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        self.tabs.addTab(self._face_tab(), "")
        self.tabs.addTab(self._voice_tab(), "")
        self.tabs.addTab(self._live_tab(), "")
        self.help = QTextBrowser()
        self.help.setOpenExternalLinks(True)
        self.tabs.addTab(self.help, "")

        self.status = QLabel()
        self.statusBar().addWidget(self.status, 1)
        try:
            from ._build import BUILD
        except ImportError:
            BUILD = "dev"
        from . import __version__
        self.build_lbl = QLabel(f"v{__version__} · build {BUILD}")
        self.build_lbl.setStyleSheet("color:#888")
        self.statusBar().addPermanentWidget(self.build_lbl)
        print("FaceVoice Studio build", BUILD, flush=True)

    def _face_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.cam_box_g = QGroupBox()
        f = QFormLayout(self.cam_box_g)
        self.cam_box = QComboBox()
        self.res_box = QComboBox()
        for r in RESOLUTIONS:
            self.res_box.addItem(f"{r[0]}×{r[1]}", r)
        self.mirror = QCheckBox()
        self.mirror.setChecked(True)
        self.mirror.toggled.connect(lambda b: self.video and setattr(self.video, "mirror", b))
        self.cam_btn = QPushButton()
        self.cam_btn.clicked.connect(self.toggle_camera)
        self.cam_lbl, self.res_lbl = QLabel(), QLabel()
        f.addRow(self.cam_lbl, self.cam_box)
        f.addRow(self.res_lbl, self.res_box)
        f.addRow(self.mirror)
        f.addRow(self.cam_btn)
        v.addWidget(self.cam_box_g)

        self.char_g = QGroupBox()
        cv = QVBoxLayout(self.char_g)
        self.char_list = QListWidget()
        self.char_list.setViewMode(QListWidget.IconMode)
        self.char_list.setIconSize(QPixmap(96, 96).size())
        self.char_list.setResizeMode(QListWidget.Adjust)
        self.char_list.setMinimumHeight(180)
        self.char_list.currentItemChanged.connect(lambda *_: self.select_face(self.current_face()))
        hb = QHBoxLayout()
        self.add_face_btn = QPushButton()
        self.add_face_btn.clicked.connect(self.add_face)
        self.del_face_btn = QPushButton()
        self.del_face_btn.clicked.connect(self.remove_face)
        hb.addWidget(self.add_face_btn)
        hb.addWidget(self.del_face_btn)
        cv.addWidget(self.char_list)
        cv.addLayout(hb)
        v.addWidget(self.char_g)

        self.swap_on = QCheckBox()
        self.swap_on.setChecked(True)
        self.swap_on.toggled.connect(lambda b: self.video and setattr(self.video, "swap", b))
        self.all_faces = QCheckBox()
        self.all_faces.toggled.connect(lambda b: setattr(self.face, "all_faces", b))
        self.keep_mouth = QCheckBox()
        self.keep_mouth.toggled.connect(lambda b: setattr(self.face, "mouth_keep", b))
        self.blend = QSlider(Qt.Horizontal)
        self.blend.setRange(30, 100)
        self.blend.setValue(100)
        self.blend.valueChanged.connect(lambda x: setattr(self.face, "blend", x / 100))
        self.blend_lbl = QLabel()
        for wdg in (self.swap_on, self.all_faces, self.keep_mouth, self.blend_lbl, self.blend):
            v.addWidget(wdg)
        v.addStretch()
        return w

    def _voice_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.voice_g = QGroupBox()
        vv = QVBoxLayout(self.voice_g)
        self.voice_list = QListWidget()
        self.voice_list.currentItemChanged.connect(lambda *_: self.select_voice(self.current_voice()))
        hb = QHBoxLayout()
        self.new_voice_btn = QPushButton()
        self.new_voice_btn.clicked.connect(self.create_voice)
        self.del_voice_btn = QPushButton()
        self.del_voice_btn.clicked.connect(self.remove_voice)
        hb.addWidget(self.new_voice_btn)
        hb.addWidget(self.del_voice_btn)
        vv.addWidget(self.voice_list)
        vv.addLayout(hb)
        v.addWidget(self.voice_g)

        self.my_g = QGroupBox()
        mv = QVBoxLayout(self.my_g)
        self.calib_state = QLabel()
        self.calib_btn = QPushButton()
        self.calib_btn.clicked.connect(self.calibrate)
        mv.addWidget(self.calib_state)
        mv.addWidget(self.calib_btn)
        v.addWidget(self.my_g)

        f = QFormLayout()
        self.in_box, self.out_box, self.mon_box = QComboBox(), QComboBox(), QComboBox()
        self.mic_lbl, self.out_lbl, self.mon_lbl = QLabel(), QLabel(), QLabel()
        self.lat = QSpinBox()
        self.lat.setRange(200, 1500)
        self.lat.setSingleStep(50)
        self.lat.setValue(int(self.settings.value("block_ms", 500)))
        self.sim = QSlider(Qt.Horizontal)
        self.sim.setRange(0, 100)
        self.sim.setValue(70)
        self.sim.valueChanged.connect(lambda x: setattr(self.voice, "tau", round(1 - x / 100, 2)))
        self.voice.tau = 0.3
        self.gate = QSpinBox()
        self.gate.setRange(-80, -10)
        self.gate.setValue(-45)
        self.lat_lbl, self.sim_lbl, self.gate_lbl = QLabel(), QLabel(), QLabel()
        f.addRow(self.mic_lbl, self.in_box)
        f.addRow(self.out_lbl, self.out_box)
        f.addRow(self.mon_lbl, self.mon_box)
        f.addRow(self.lat_lbl, self.lat)
        f.addRow(self.sim_lbl, self.sim)
        f.addRow(self.gate_lbl, self.gate)
        v.addLayout(f)
        self.voice_on = QCheckBox()
        self.voice_on.setChecked(True)
        self.voice_on.toggled.connect(lambda b: self.audio and setattr(self.audio, "enabled", b))
        self.voice_btn = QPushButton()
        self.voice_btn.clicked.connect(self.toggle_voice)
        self.consent = QLabel()
        self.consent.setWordWrap(True)
        self.consent.setStyleSheet("color:#888;font-size:12px")
        v.addWidget(self.voice_on)
        v.addWidget(self.voice_btn)
        v.addWidget(self.consent)
        v.addStretch()
        return w

    def _live_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.live_g = QGroupBox()
        f = QFormLayout(self.live_g)
        self.live_face, self.live_voice = QComboBox(), QComboBox()
        self.lf_lbl, self.lv_lbl = QLabel(), QLabel()
        f.addRow(self.lf_lbl, self.live_face)
        f.addRow(self.lv_lbl, self.live_voice)
        v.addWidget(self.live_g)

        self.out_g = QGroupBox()
        o = QVBoxLayout(self.out_g)
        self.vcam_on = QCheckBox()
        self.vcam_on.setChecked(True)
        self.vmic_lbl = QLabel()
        self.vmic_lbl.setWordWrap(True)
        self.rtmp_on = QCheckBox()
        o.addWidget(self.vcam_on)
        o.addWidget(self.vmic_lbl)
        o.addWidget(self.rtmp_on)
        rf = QFormLayout()
        self.rtmp_url = QLineEdit(self.settings.value("rtmp_url", "rtmp://a.rtmp.youtube.com/live2"))
        self.rtmp_key = QLineEdit()
        self.rtmp_key.setEchoMode(QLineEdit.Password)
        self.bitrate = QSpinBox()
        self.bitrate.setRange(800, 9000)
        self.bitrate.setSingleStep(500)
        self.bitrate.setValue(3500)
        self.url_lbl, self.key_lbl, self.br_lbl = QLabel(), QLabel(), QLabel()
        rf.addRow(self.url_lbl, self.rtmp_url)
        rf.addRow(self.key_lbl, self.rtmp_key)
        rf.addRow(self.br_lbl, self.bitrate)
        o.addLayout(rf)
        v.addWidget(self.out_g)

        self.live_btn = QPushButton()
        self.live_btn.setMinimumHeight(56)
        self.live_btn.setStyleSheet("QPushButton{background:#e4002b;color:white;font-size:18px;font-weight:800}")
        self.live_btn.clicked.connect(self.toggle_live)
        v.addWidget(self.live_btn)
        v.addStretch()
        return w

    # ---------- ngôn ngữ / language ----------
    def _lang_changed(self):
        code = self.lang_box.currentData()
        set_lang(code)
        self.settings.setValue("lang", code)
        self.retranslate()

    def retranslate(self):
        self.setWindowTitle(tr("app"))
        self.title.setText(tr("app"))
        self.live_badge.setText(tr("live_on"))
        self.lang_lbl.setText(tr("lang"))
        for i, k in enumerate(("tab_face", "tab_voice", "tab_live", "tab_help")):
            self.tabs.setTabText(i, tr(k))
        self.preview.setText(tr("preview")) if self.video is None else None
        self.cam_box_g.setTitle(tr("camera"))
        self.cam_lbl.setText(tr("camera"))
        self.res_lbl.setText(tr("resolution"))
        self.mirror.setText(tr("mirror"))
        self.cam_btn.setText(tr("stop_cam") if self.video else tr("start_cam"))
        self.char_g.setTitle(tr("characters"))
        self.add_face_btn.setText(tr("add_face"))
        self.del_face_btn.setText(tr("remove"))
        self.swap_on.setText(tr("swap_on"))
        self.all_faces.setText(tr("all_faces"))
        self.keep_mouth.setText(tr("keep_mouth"))
        self.blend_lbl.setText(tr("blend"))
        self.voice_g.setTitle(tr("voices"))
        self.new_voice_btn.setText(tr("new_voice"))
        self.del_voice_btn.setText(tr("remove"))
        self.my_g.setTitle(tr("my_voice"))
        self.calib_btn.setText(tr("calibrate"))
        self._update_calib_state()
        self.mic_lbl.setText(tr("mic"))
        self.out_lbl.setText(tr("out"))
        self.mon_lbl.setText(tr("monitor_dev"))
        self.lat_lbl.setText(tr("latency"))
        self.sim_lbl.setText(tr("similarity"))
        self.gate_lbl.setText(tr("gate"))
        self.voice_on.setText(tr("voice_on"))
        self.voice_btn.setText(tr("stop_voice") if self.audio else tr("start_voice"))
        self.consent.setText(tr("consent"))
        self.live_g.setTitle(tr("live_char"))
        self.lf_lbl.setText(tr("face"))
        self.lv_lbl.setText(tr("voice"))
        self.out_g.setTitle(tr("outputs"))
        self.vcam_on.setText(tr("vcam"))
        self.vmic_lbl.setText(tr("vmic"))
        self.rtmp_on.setText(tr("rtmp"))
        self.url_lbl.setText(tr("rtmp_url"))
        self.key_lbl.setText(tr("rtmp_key"))
        self.br_lbl.setText(tr("bitrate"))
        self.live_btn.setText(tr("stop_live") if self.live else tr("go_live"))
        self.help.setHtml(tr("help"))
        self._update_status()

    # ---------- mô hình / models ----------
    def _run(self, fn, *args, done=None, error=None):
        t = Task(fn, *args)
        t.done.connect(done or (lambda _: None))
        t.error.connect(error or (lambda m: self.show_error(m)))
        t.finished.connect(lambda: self.tasks.remove(t) if t in self.tasks else None)
        self.tasks.append(t)
        t.start()
        return t

    def _dl_progress(self, done, total, name):
        pct = int(done * 100 / total) if total else 0
        # gọi từ luồng nền → gửi qua signal / called from a worker thread → go through a signal
        self.status_msg.emit(tr("download", name=Path(name).name, pct=pct))

    def _load_models(self):
        self._update_status()

        def face_done(_):
            self.face_ready = True
            self.select_face(self.current_face())
            self._update_status()

        def voice_done(_):
            self.voice_ready = True
            self._load_my_voice()
            self.select_voice(self.current_voice())
            self._update_status()

        self._run(self.face.load, self._dl_progress, done=face_done)
        self._run(self.voice.load, self._dl_progress, done=voice_done)

    def _update_status(self):
        if self.face_ready and self.voice_ready:
            dev = "CPU"
            try:
                if "CoreMLExecutionProvider" in self.face.swapper.session.get_providers():
                    dev = "CoreML"
            except Exception:
                pass
            self.status.setText(f"{tr('ready')} · face: {dev} · voice: {self.voice.device}")
        else:
            self.status.setText(tr("loading"))

    def show_error(self, msg):
        QMessageBox.warning(self, tr("err"), str(msg))

    # ---------- nhân vật / characters ----------
    def refresh_characters(self, select: str | None = None):
        self.char_list.blockSignals(True)
        self.char_list.clear()
        self.live_face.clear()
        files = sorted(p for p in paths.CHARACTERS().iterdir()
                       if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"))
        for p in files:
            it = QListWidgetItem(QPixmap(str(p)).scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation), p.stem)
            it.setData(Qt.UserRole, str(p))
            self.char_list.addItem(it)
            self.live_face.addItem(p.stem, str(p))
        self.char_list.blockSignals(False)
        want = select or self.settings.value("face")
        for i in range(self.char_list.count()):
            if self.char_list.item(i).data(Qt.UserRole) == want:
                self.char_list.setCurrentRow(i)
                self.live_face.setCurrentIndex(i)
                break

    def current_face(self):
        it = self.char_list.currentItem()
        return it.data(Qt.UserRole) if it else None

    def add_face(self):
        f, _ = QFileDialog.getOpenFileName(self, tr("add_face"), "", f"Images ({IMG_EXT})")
        if not f:
            return
        src = Path(f)
        dest = paths.CHARACTERS() / (paths.safe_name(src.stem) + src.suffix.lower())
        n = 2
        while dest.exists():
            dest = paths.CHARACTERS() / f"{paths.safe_name(src.stem)}-{n}{src.suffix.lower()}"
            n += 1
        shutil.copy2(src, dest)
        self.refresh_characters(select=str(dest))

    def remove_face(self):
        f = self.current_face()
        if f:
            Path(f).unlink(missing_ok=True)
            self.face.clear_source()
            self.refresh_characters()

    def select_face(self, f):
        if not f:
            return
        self.settings.setValue("face", f)
        idx = self.live_face.findData(f)
        if idx >= 0:
            self.live_face.setCurrentIndex(idx)
        if not self.face_ready:
            return

        def done(ok):
            if not ok:
                self.show_error(tr("no_face_src"))
        self._run(self.face.set_source_image, f, done=done)

    # ---------- giọng / voices ----------
    def refresh_voices(self, select: str | None = None):
        self.voice_list.blockSignals(True)
        self.voice_list.clear()
        self.live_voice.clear()
        for p in sorted(paths.VOICES().glob("*.pt")):
            it = QListWidgetItem(p.stem)
            it.setData(Qt.UserRole, str(p))
            self.voice_list.addItem(it)
            self.live_voice.addItem(p.stem, str(p))
        self.voice_list.blockSignals(False)
        want = select or self.settings.value("voice")
        for i in range(self.voice_list.count()):
            if self.voice_list.item(i).data(Qt.UserRole) == want:
                self.voice_list.setCurrentRow(i)
                self.live_voice.setCurrentIndex(i)

    def current_voice(self):
        it = self.voice_list.currentItem()
        return it.data(Qt.UserRole) if it else None

    def create_voice(self):
        if not self.voice_ready:
            return self.show_error(tr("loading"))
        files, _ = QFileDialog.getOpenFileNames(self, tr("new_voice"), "", f"Audio ({AUDIO_EXT})")
        if not files:
            return
        name, ok = QInputDialog.getText(self, tr("new_voice"), tr("voice_name"), text=Path(files[0]).parent.name)
        if not ok or not name.strip():
            return
        dest = paths.VOICES() / (paths.safe_name(name) + ".pt")
        self.status.setText(tr("creating"))

        def work():
            import torch
            se = self.voice.embedding_from_files(files)
            torch.save(se, dest)
            return str(dest)
        self._run(work, done=lambda d: (self.refresh_voices(select=d), self._update_status()))

    def remove_voice(self):
        f = self.current_voice()
        if f:
            Path(f).unlink(missing_ok=True)
            self.refresh_voices()

    def select_voice(self, f):
        if not f:
            return
        self.settings.setValue("voice", f)
        idx = self.live_voice.findData(f)
        if idx >= 0:
            self.live_voice.setCurrentIndex(idx)
        if self.voice_ready:
            import torch
            self.voice.set_target(torch.load(f, map_location="cpu"))

    def _my_voice_path(self):
        return paths.data_dir() / "my_voice.pt"

    def _load_my_voice(self):
        p = self._my_voice_path()
        if p.exists():
            import torch
            self.voice.set_source(torch.load(p, map_location="cpu"))
        self._update_calib_state()

    def _update_calib_state(self):
        self.calib_state.setText(tr("calib_have") if self._my_voice_path().exists() else tr("calib_none"))

    def calibrate(self):
        if not self.voice_ready:
            return self.show_error(tr("loading"))
        self.calib_btn.setEnabled(False)
        self.calib_state.setText(tr("calib_tip"))
        dev = self.in_box.currentData()

        def work():
            import soxr
            import torch
            from .workers import record_seconds
            audio = record_seconds(12, dev)
            audio = soxr.resample(audio, 48000, self.voice.sr)
            se = self.voice.embedding_from_audio([audio[i:i + self.voice.sr * 6]
                                                  for i in range(0, len(audio), self.voice.sr * 6)])
            torch.save(se, self._my_voice_path())
            self.voice.set_source(se)
            return True

        def fin(_=None):
            self.calib_btn.setEnabled(True)
            self._update_calib_state()
        self._run(work, done=lambda _: (fin(), self.status.setText(tr("calib_ok"))),
                  error=lambda m: (fin(), self.show_error(m)))

    def refresh_devices(self):
        ins, outs = audio_devices()
        self.in_box.clear()
        self.out_box.clear()
        self.mon_box.clear()
        self.in_box.addItem("Default", None)
        self.out_box.addItem("Default", None)
        self.mon_box.addItem(tr("none"), -1)
        for i, n in ins:
            self.in_box.addItem(n, i)
        for i, n in outs:
            self.out_box.addItem(n, i)
            self.mon_box.addItem(n, i)
        # ưu tiên BlackHole làm đầu ra / prefer BlackHole as output
        for i in range(self.out_box.count()):
            if "blackhole" in self.out_box.itemText(i).lower():
                self.out_box.setCurrentIndex(i)
                break
        from .workers import list_cameras
        try:
            self.cameras = list_cameras()
        except Exception:
            self.cameras = [0]
        self.cam_box.clear()
        for c in self.cameras:
            self.cam_box.addItem(f"{tr('camera')} {c}", c)

    # ---------- camera ----------
    def toggle_camera(self):
        if self.video:
            return self.stop_camera()
        self.start_camera()

    def start_camera(self):
        from .workers import VideoWorker
        if self.video:
            return
        self.video = VideoWorker(self.face, self.cam_box.currentData() or 0,
                                 self.res_box.currentData(), self.mirror.isChecked())
        self.video.swap = self.swap_on.isChecked()
        self.video.frame.connect(self._show_frame)
        self.video.stats.connect(lambda fps, n: self.fps_lbl.setText(tr("fps", fps=fps, faces=n)))
        self.video.failed.connect(lambda _: (self.show_error("Camera ✗ — System Settings › Privacy & Security › Camera"),
                                             self.stop_camera()))
        self.video.start()
        self.cam_btn.setText(tr("stop_cam"))

    def stop_camera(self):
        if self.video:
            self.video.stop()
            self.video = None
        self.cam_btn.setText(tr("start_cam"))
        self.preview.clear()
        self.preview.setText(tr("preview"))

    def _show_frame(self, img):
        self.preview.setPixmap(QPixmap.fromImage(img).scaled(self.preview.size(), Qt.KeepAspectRatio,
                                                             Qt.SmoothTransformation))

    # ---------- giọng thời gian thực / live voice ----------
    def toggle_voice(self):
        if self.audio:
            return self.stop_voice()
        self.start_voice()

    def start_voice(self):
        from .workers import AudioPipeline
        if self.audio:
            return True
        if not self.voice.ready:
            self.show_error(tr("need_voice"))
            return False
        self.settings.setValue("block_ms", self.lat.value())
        self.audio = AudioPipeline(self.voice, self.in_box.currentData(), self.out_box.currentData(),
                                   self.mon_box.currentData(), self.lat.value(), self.gate.value(),
                                   on_stats=lambda ms, rt: self.voice_stats.emit(ms, rt))
        self.audio.enabled = self.voice_on.isChecked()
        try:
            self.audio.start()
        except Exception as e:
            self.audio = None
            self.show_error(e)
            return False
        self.voice_btn.setText(tr("stop_voice"))
        return True

    def stop_voice(self):
        if self.audio:
            self.audio.stop()
            self.audio = None
        self.voice_btn.setText(tr("start_voice"))
        self.voice_lbl.clear()

    def _on_voice_stats(self, ms, rt):
        self.voice_lbl.setText(tr("voice_stat", ms=ms, rt=rt))

    # ---------- live ----------
    def toggle_live(self):
        if self.live:
            return self.stop_live()
        self.start_live()

    def start_live(self):
        from .streamer import RtmpStreamer, VirtualCam
        face = self.live_face.currentData()
        voice = self.live_voice.currentData()
        if not face:
            return self.show_error(tr("need_face"))
        if voice:
            self.select_voice(voice)
            self.voice_list.setCurrentRow(self.live_voice.currentIndex())
        self.char_list.setCurrentRow(self.live_face.currentIndex())
        self.start_camera()
        if not self.start_voice():
            return
        w, h = self.res_box.currentData()
        try:
            if self.vcam_on.isChecked():
                self.vcam = VirtualCam()
                self.vcam.start(w, h)
                self.video.add_sink(self.vcam.send)
            if self.rtmp_on.isChecked():
                url = self.rtmp_url.text().strip().rstrip("/")
                key = self.rtmp_key.text().strip()
                self.settings.setValue("rtmp_url", url)
                self.rtmp = RtmpStreamer()
                self.rtmp.start(f"{url}/{key}" if key else url, w, h, 30, 48000, self.bitrate.value())
                self.video.add_sink(self.rtmp.send_video)
                self.audio.sinks.append(self.rtmp.send_audio)
        except Exception as e:
            self.stop_live()
            return self.show_error(e)
        self.live = True
        self.live_btn.setText(tr("stop_live"))
        self.live_badge.show()

    def stop_live(self):
        if self.vcam:
            self.video and self.video.remove_sink(self.vcam.send)
            self.vcam.stop()
            self.vcam = None
        if self.rtmp:
            self.video and self.video.remove_sink(self.rtmp.send_video)
            if self.audio and self.rtmp.send_audio in self.audio.sinks:
                self.audio.sinks.remove(self.rtmp.send_audio)
            err = self.rtmp.error_text()
            self.rtmp.stop()
            self.rtmp = None
            if err:
                self.show_error(err)
        self.live = False
        self.live_btn.setText(tr("go_live"))
        self.live_badge.hide()

    def closeEvent(self, e):
        self.stop_live()
        self.stop_voice()
        self.stop_camera()
        for t in list(self.tasks):
            t.wait(2000)
        super().closeEvent(e)


def run():
    import sys
    app = QApplication(sys.argv)
    app.setApplicationName("FaceVoice Studio")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
