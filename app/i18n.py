"""Chuỗi giao diện song ngữ / Bilingual UI strings."""

S = {
    "app": ("FaceVoice Studio", "FaceVoice Studio"),
    "lang": ("Ngôn ngữ", "Language"),
    "tab_face": ("Khuôn mặt", "Face"),
    "tab_voice": ("Giọng nói", "Voice"),
    "tab_live": ("Live stream", "Live stream"),
    "tab_help": ("Hướng dẫn", "Guide"),
    "preview": ("Xem trước", "Preview"),
    "camera": ("Camera", "Camera"),
    "resolution": ("Độ phân giải", "Resolution"),
    "mirror": ("Lật gương", "Mirror"),
    "start_cam": ("Bật camera", "Start camera"),
    "stop_cam": ("Tắt camera", "Stop camera"),
    "characters": ("Nhân vật (ảnh khuôn mặt)", "Characters (face images)"),
    "add_face": ("Tải ảnh nhân vật…", "Upload character image…"),
    "remove": ("Xoá", "Remove"),
    "swap_on": ("Bật đổi khuôn mặt", "Enable face swap"),
    "all_faces": ("Thay mọi khuôn mặt trong khung", "Swap every face in frame"),
    "keep_mouth": ("Giữ khẩu hình miệng thật", "Keep real mouth movement"),
    "blend": ("Mức hoà trộn", "Blend"),
    "no_face_src": ("Không tìm thấy khuôn mặt trong ảnh này.", "No face found in this image."),
    "voices": ("Hồ sơ giọng (người đọc mẫu)", "Voice profiles (hired speaker)"),
    "new_voice": ("Tạo hồ sơ từ bộ mẫu giọng…", "Create profile from voice samples…"),
    "voice_name": ("Tên hồ sơ giọng:", "Voice profile name:"),
    "my_voice": ("Giọng của bạn", "Your voice"),
    "calibrate": ("Ghi âm giọng tôi (12 giây)", "Record my voice (12 s)"),
    "calib_tip": ("Đọc tự nhiên một đoạn văn bất kỳ trong 12 giây…", "Read any text naturally for 12 seconds…"),
    "calib_ok": ("Đã lưu giọng của bạn.", "Your voice is saved."),
    "calib_none": ("Chưa ghi âm giọng của bạn", "Your voice not recorded yet"),
    "calib_have": ("Đã có mẫu giọng của bạn", "Your voice sample is ready"),
    "mic": ("Micro (đầu vào)", "Microphone (input)"),
    "out": ("Đầu ra âm thanh", "Audio output"),
    "monitor": ("Nghe lại trên loa/tai nghe", "Monitor on speakers/headphones"),
    "monitor_dev": ("Thiết bị nghe lại", "Monitor device"),
    "latency": ("Độ trễ khối (ms)", "Block latency (ms)"),
    "similarity": ("Độ giống giọng mẫu", "Similarity to target"),
    "gate": ("Ngưỡng lọc ồn (dB)", "Noise gate (dB)"),
    "voice_on": ("Bật đổi giọng", "Enable voice conversion"),
    "start_voice": ("Bật xử lý giọng", "Start voice"),
    "stop_voice": ("Tắt xử lý giọng", "Stop voice"),
    "live_char": ("Nhân vật phát sóng", "Streaming character"),
    "face": ("Khuôn mặt", "Face"),
    "voice": ("Giọng", "Voice"),
    "outputs": ("Đầu ra", "Outputs"),
    "vcam": ("Camera ảo (OBS Virtual Camera)", "Virtual camera (OBS Virtual Camera)"),
    "vmic": ("Micro ảo: chọn BlackHole 2ch làm đầu ra âm thanh", "Virtual mic: choose BlackHole 2ch as audio output"),
    "rtmp": ("Phát thẳng RTMP", "Direct RTMP stream"),
    "rtmp_url": ("Máy chủ RTMP", "RTMP server"),
    "rtmp_key": ("Khoá luồng (stream key)", "Stream key"),
    "bitrate": ("Bitrate video (kbps)", "Video bitrate (kbps)"),
    "go_live": ("BẮT ĐẦU LIVE", "GO LIVE"),
    "stop_live": ("DỪNG LIVE", "STOP LIVE"),
    "loading": ("Đang tải mô hình…", "Loading models…"),
    "download": ("Đang tải {name}: {pct}%", "Downloading {name}: {pct}%"),
    "ready": ("Sẵn sàng", "Ready"),
    "fps": ("{fps:.0f} khung/giây · {faces} mặt", "{fps:.0f} fps · {faces} face(s)"),
    "voice_stat": ("Giọng: trễ ~{ms} ms · xử lý {rt:.2f}× thời gian thực", "Voice: ~{ms} ms delay · {rt:.2f}× real-time"),
    "err": ("Lỗi", "Error"),
    "need_voice": ("Hãy chọn hồ sơ giọng và ghi âm giọng của bạn trước.", "Choose a voice profile and record your voice first."),
    "need_face": ("Hãy tải ảnh nhân vật trước.", "Upload a character image first."),
    "live_on": ("ĐANG LIVE", "LIVE"),
    "creating": ("Đang tạo hồ sơ giọng…", "Creating voice profile…"),
    "none": ("(không)", "(none)"),
    "consent": ("Chỉ dùng giọng nói của người đã đồng ý cho bạn sử dụng. Nên ghi rõ với khán giả rằng nhân vật được tạo bằng AI.",
                "Only use voices of people who agreed to it. Tell your audience the character is AI-generated."),
    "help": ("""<h3>Bắt đầu nhanh</h3>
<ol>
<li><b>Khuôn mặt:</b> bấm <i>Tải ảnh nhân vật</i>, chọn ảnh chân dung rõ mặt (nhìn thẳng). Bấm <i>Bật camera</i>.</li>
<li><b>Giọng nói:</b> bấm <i>Tạo hồ sơ từ bộ mẫu giọng</i>, chọn các file ghi âm của người đọc (WAV/MP3/FLAC, tổng 1–5 phút, ít tiếng ồn). Sau đó bấm <i>Ghi âm giọng tôi</i> và đọc 12 giây.</li>
<li><b>Live stream:</b> chọn Khuôn mặt + Giọng, chọn đầu ra, bấm <i>BẮT ĐẦU LIVE</i>.</li>
</ol>
<h3>Đưa vào OBS / TikTok Live Studio / Zoom</h3>
<ul>
<li><b>Hình:</b> cài OBS Studio (obsproject.com), mở OBS một lần và bấm <i>Start Virtual Camera</i> rồi tắt. Sau đó chọn nguồn camera <i>OBS Virtual Camera</i> trong ứng dụng live.</li>
<li><b>Tiếng:</b> cài BlackHole 2ch (existential.audio/blackhole). Trong tab Giọng nói chọn đầu ra <i>BlackHole 2ch</i>; trong ứng dụng live chọn micro <i>BlackHole 2ch</i>.</li>
<li><b>Phát thẳng:</b> dán địa chỉ RTMP và stream key của YouTube/Facebook/TikTok vào tab Live stream.</li>
</ul>
<h3>Mẹo</h3>
<ul><li>Dùng tai nghe để tránh tiếng vọng.</li><li>Ánh sáng đều trên mặt giúp đổi mặt ổn định hơn.</li>
<li>Tăng <i>Độ trễ khối</i> nếu giọng bị rè; giảm để phản hồi nhanh hơn.</li></ul>""",
             """<h3>Quick start</h3>
<ol>
<li><b>Face:</b> click <i>Upload character image</i>, choose a clear front-facing portrait. Click <i>Start camera</i>.</li>
<li><b>Voice:</b> click <i>Create profile from voice samples</i> and select the speaker's recordings (WAV/MP3/FLAC, 1–5 min total, low noise). Then click <i>Record my voice</i> and read for 12 seconds.</li>
<li><b>Live stream:</b> pick Face + Voice, choose outputs, click <i>GO LIVE</i>.</li>
</ol>
<h3>Use in OBS / TikTok Live Studio / Zoom</h3>
<ul>
<li><b>Video:</b> install OBS Studio (obsproject.com), open it once, click <i>Start Virtual Camera</i>, then stop. Then pick the <i>OBS Virtual Camera</i> source in your streaming app.</li>
<li><b>Audio:</b> install BlackHole 2ch (existential.audio/blackhole). In the Voice tab choose output <i>BlackHole 2ch</i>; in your streaming app choose microphone <i>BlackHole 2ch</i>.</li>
<li><b>Direct:</b> paste the RTMP server and stream key from YouTube/Facebook/TikTok into the Live stream tab.</li>
</ul>
<h3>Tips</h3>
<ul><li>Use headphones to avoid echo.</li><li>Even lighting on your face keeps the swap stable.</li>
<li>Raise <i>Block latency</i> if the voice crackles; lower it for faster response.</li></ul>"""),
}

_lang = 0


def set_lang(code: str):
    global _lang
    _lang = 1 if code == "en" else 0


def lang() -> str:
    return "en" if _lang else "vi"


def tr(key: str, **kw) -> str:
    v = S.get(key, (key, key))[_lang]
    return v.format(**kw) if kw else v
