# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec — tạo FaceVoiceStudio.app / builds FaceVoiceStudio.app
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
VERSION = os.environ.get("APP_VERSION", "1.0.0")

datas = []
for pkg in ("insightface", "librosa", "imageio_ffmpeg", "pyvirtualcam", "onnxruntime"):
    datas += collect_data_files(pkg, include_py_files=False)
datas += [(os.path.join(ROOT, "app", "ov", "LICENSE-OpenVoice"), "app/ov")]

hidden = (collect_submodules("insightface") + collect_submodules("app") + collect_submodules("onnx2torch")
          + ["sounddevice", "soundfile", "soxr", "scipy.signal", "sklearn.utils._typedefs"])

a = Analysis(
    [os.path.join(ROOT, "main.py")],
    pathex=[ROOT],
    datas=datas,
    hiddenimports=hidden,
    excludes=["tkinter", "matplotlib.tests", "torch.utils.tensorboard", "IPython", "jupyter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="FaceVoiceStudio",
          console=False, argv_emulation=False, target_arch=None,
          codesign_identity=None, entitlements_file=os.path.join(SPECPATH, "entitlements.plist"))
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="FaceVoiceStudio")
app = BUNDLE(
    coll,
    name="FaceVoice Studio.app",
    icon=os.path.join(SPECPATH, "icon.icns") if os.path.exists(os.path.join(SPECPATH, "icon.icns")) else None,
    bundle_identifier="app.facevoicestudio",
    version=VERSION,
    info_plist={
        "CFBundleDisplayName": "FaceVoice Studio",
        "CFBundleShortVersionString": VERSION,
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
        # bắt buộc để macOS cho phép camera / micro
        "NSCameraUsageDescription": "FaceVoice Studio dùng camera để đổi khuôn mặt của bạn sang nhân vật. / Uses the camera to swap your face with the character.",
        "NSMicrophoneUsageDescription": "FaceVoice Studio dùng micro để đổi giọng của bạn. / Uses the microphone to convert your voice.",
    },
)
