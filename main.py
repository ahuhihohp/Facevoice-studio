"""FaceVoice Studio — điểm khởi chạy / entry point."""
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    # ứng dụng đóng gói: ghi log ra ~/Library/Logs để dễ hỗ trợ / bundled app logs
    if getattr(sys, "frozen", False):
        log_dir = os.path.expanduser("~/Library/Logs/FaceVoiceStudio")
        os.makedirs(log_dir, exist_ok=True)
        sys.stdout = sys.stderr = open(os.path.join(log_dir, "app.log"), "a", buffering=1)
    from app.ui import run
    run()
