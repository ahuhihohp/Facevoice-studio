# FaceVoice Studio

Ứng dụng macOS song ngữ Việt/Anh: đổi **khuôn mặt** (camera → nhân vật AI) và **giọng nói** (bạn → giọng người đọc mẫu), kết hợp để **live stream**.
A bilingual (Vietnamese/English) macOS app: swap your **face** (camera → AI character) and **voice** (you → a hired speaker's voice), combined for **live streaming**.

## Tải & cài đặt / Download & install

1. Vào tab **Releases** của repo này, tải `FaceVoiceStudio-…-macOS-AppleSilicon.dmg`.
2. Mở file .dmg, kéo **FaceVoice Studio** vào **Applications**.
3. Lần đầu: chuột phải > **Open**. Cho phép Camera và Micro.
4. Lần chạy đầu tự tải mô hình AI (~700 MB).

Yêu cầu: macOS 12+, Mac chip Apple (M1 trở lên), 8 GB RAM (khuyến nghị 16 GB).
Requires macOS 12+, Apple Silicon (M1 or later), 8 GB RAM (16 GB recommended).

## Tính năng / Features

| | |
|---|---|
| Khuôn mặt / Face | InsightFace + inswapper, chạy CoreML. Tải ảnh nhân vật, chọn thay 1 hay mọi khuôn mặt, giữ khẩu hình miệng, mức hoà trộn. |
| Giọng / Voice | OpenVoice v2 tone-colour converter: **không cần huấn luyện** — tạo hồ sơ giọng từ các file mẫu (1–5 phút), ghi 12 giây giọng của bạn, đổi giọng thời gian thực (~0,5 s trễ, chỉnh được). |
| Live | Camera ảo (OBS Virtual Camera) + micro ảo (BlackHole 2ch) cho OBS / TikTok Live Studio / Zoom; hoặc phát thẳng RTMP (YouTube, Facebook, TikTok). |
| Song ngữ | Đổi Việt ↔ Anh tức thì, nhớ lựa chọn. |

## Build

Tự động: mỗi lần push lên `main` (hoặc tag `v*`), GitHub Actions build `.dmg` trên máy macOS và đăng vào Releases — xem `.github/workflows/build-macos.yml`.

Thủ công trên Mac (một lệnh, tự cài Python) — dán vào Terminal / one command in Terminal:

```bash
cd ~/Downloads && curl -L https://github.com/ahuhihohp/Facevoice-studio/archive/refs/heads/main.zip -o fvs.zip && unzip -oq fvs.zip && cd Facevoice-studio-main && bash packaging/build_local_mac.sh
```

Chạy từ mã nguồn: `pip install -r requirements.txt && python main.py`.

## Cấu trúc / Layout

```
main.py                 điểm khởi chạy
app/ui.py               cửa sổ chính (PySide6)
app/i18n.py             chuỗi Việt/Anh
app/face_engine.py      đổi khuôn mặt
app/voice_engine.py     đổi giọng + chia khối thời gian thực
app/workers.py          luồng camera & âm thanh
app/streamer.py         camera ảo + RTMP (ffmpeg)
app/ov/                 phần chuyển giọng của OpenVoice (MIT)
packaging/              PyInstaller spec, ký ad-hoc, tạo .dmg
```

Dữ liệu người dùng / user data: `~/Library/Application Support/FaceVoiceStudio/` · Log: `~/Library/Logs/FaceVoiceStudio/app.log`

## Giấy phép & sử dụng có trách nhiệm / Licences & responsible use

- OpenVoice: MIT (© MyShell.ai) — `app/ov/LICENSE-OpenVoice`.
- Mô hình `inswapper_128` của InsightFace chỉ được phép dùng **phi thương mại**. Nếu kênh live có kiếm tiền, cần thay mô hình khác có giấy phép thương mại.
  The InsightFace `inswapper_128` model is licensed for **non-commercial** use only; swap it for a commercially licensed model before monetised streaming.
- Chỉ dùng giọng của người đã đồng ý bằng văn bản (hợp đồng thuê đọc nên ghi rõ quyền dùng giọng cho AI và live stream). Nên thông báo với khán giả rằng nhân vật là AI; nhiều nền tảng (TikTok, YouTube) yêu cầu gắn nhãn nội dung AI.
- Use only voices of people who consented in writing; label the stream as AI-generated as platforms require.
