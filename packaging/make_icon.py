"""Vẽ biểu tượng ứng dụng (1024px) rồi tạo icon.icns bằng iconutil (chỉ trên macOS)."""
import os, subprocess, sys
from PIL import Image, ImageDraw

here = os.path.dirname(os.path.abspath(__file__))
S = 1024
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle([40, 40, S - 40, S - 40], radius=220, fill=(17, 17, 17, 255))
d.ellipse([250, 190, 680, 700], fill=(245, 245, 245, 255))          # khuôn mặt / face
d.ellipse([360, 380, 420, 440], fill=(17, 17, 17, 255))
d.ellipse([510, 380, 570, 440], fill=(17, 17, 17, 255))
d.arc([380, 470, 550, 600], 20, 160, fill=(228, 0, 43, 255), width=22)
for i, h in enumerate([120, 220, 320, 220, 120]):                    # sóng âm / sound wave
    x = 700 + i * 48
    d.rounded_rectangle([x, 520 - h // 2, x + 26, 520 + h // 2], radius=13, fill=(228, 0, 43, 255))
d.rounded_rectangle([250, 780, 774, 860], radius=40, fill=(228, 0, 43, 255))
iconset = os.path.join(here, "icon.iconset")
os.makedirs(iconset, exist_ok=True)
for s in (16, 32, 128, 256, 512):
    img.resize((s, s), Image.LANCZOS).save(f"{iconset}/icon_{s}x{s}.png")
    img.resize((s * 2, s * 2), Image.LANCZOS).save(f"{iconset}/icon_{s}x{s}@2x.png")
img.save(os.path.join(here, "icon.png"))
if sys.platform == "darwin":
    subprocess.check_call(["iconutil", "-c", "icns", iconset, "-o", os.path.join(here, "icon.icns")])
