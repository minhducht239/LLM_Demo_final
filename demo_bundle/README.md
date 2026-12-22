# Demo Bundle — Đánh giá phát âm tiếng Anh (Pipeline 6 tầng Local)

Thư mục này gom trọn bộ **3 bản thu nói tự do mẫu**, **script chạy demo CLI**, **hướng dẫn chạy giao diện Streamlit**, và **kết quả đầu ra thực tế**.

---

## 1. Cấu trúc thư mục

```text
demo_bundle/
├── audio/
│   ├── suitcase_hqtv.wav    # Người Việt (Nam, 27.6s) — L2-ARCTIC Suitcase (nói tự do)
│   ├── suitcase_pnv.wav     # Người Việt (Nữ, 71.2s) — L2-ARCTIC Suitcase (nói tự do)
│   └── suitcase_hjk.wav     # Người Hàn  (Nữ, 68.7s) — L2-ARCTIC Suitcase (nói tự do)
├── outputs/
│   ├── demo_results.json    # Kết quả cấu trúc đầy đủ (OpenPA + KoelLabs IPA + Praat + Feedback)
│   └── demo_results.txt     # Báo cáo đọc trực tiếp cho 3 bản thu
├── run_demo.py              # Script chạy lại toàn bộ 6 tầng trên các file trong audio/
└── README.md                # File hướng dẫn này
```

---

## 2. Yêu cầu trước khi chạy

- Python `.venv` đã cài gói từ `requirements.txt` ở thư mục gốc dự án.
- `ffmpeg` có trong `PATH` (để chuẩn hóa âm thanh về 16 kHz mono và cắt đoạn nghe lại từng từ).
- Đã đăng nhập Hugging Face (`hf auth login` hoặc `HF_TOKEN`) với tài khoản đã được cấp quyền truy cập `KoelLabs/xlsr-english-01` (nếu chưa có trong cache máy).
- *(Tùy chọn)* Bật **Ollama** local với mô hình `qwen2.5:7b-instruct` để sinh câu hướng dẫn qua LLM có ràng buộc JSON Schema:
  ```powershell
  ollama pull qwen2.5:7b-instruct
  ollama serve
  ```
  Nếu không bật Ollama, hệ thống vẫn chạy bình thường và tự dùng bộ mẫu hướng dẫn xác định (không báo lỗi).

---

## 3. Cách chạy Demo

### Cách A — Chạy giao diện Web (Streamlit) để nghe & test trực tiếp (khuyến nghị)
Từ thư mục gốc dự án (`d:\LLM_Demo_final`):
```powershell
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```
Sau khi mở trình duyệt:
1. Chọn chế độ **Đánh giá bản thu** ở thanh bên trái.
2. Chọn **Tệp âm thanh** → tải 1 trong 3 file trong `demo_bundle/audio/` (hoặc chọn **Micrô** để thu giọng thật).
3. Bấm **Đánh giá phát âm** để xem:
   - **4 điểm đa khía cạnh OpenPA (`0–10`)**: Tổng thể, Độ chính xác, Độ trôi chảy, Ngữ điệu + mức tham chiếu CEFR.
   - **Lỗi phát âm nghi ngờ / Từ nên nghe lại** kèm mốc thời gian, phiên âm IPA và nút **Nghe lại từng từ**.
   - **Phân tích ngữ điệu & nhịp điệu (Praat)**: biểu đồ cao độ $F_0$, tốc độ nói (WPM), số khoảng dừng.
   - **Gợi ý luyện phát âm tiếng Việt** tổng hợp từ cả 3 nguồn bằng chứng.

### Cách B — Chạy hàng loạt qua dòng lệnh (CLI)
Từ thư mục gốc dự án (`d:\LLM_Demo_final`):
```powershell
.\.venv\Scripts\python.exe demo_bundle/run_demo.py
```
Kết quả sẽ tự động được ghi đè vào:
- `demo_bundle/outputs/demo_results.json`
- `demo_bundle/outputs/demo_results.txt`

*(Muốn test thêm audio riêng, chỉ cần chép file `.wav/.mp3/.m4a/.flac` vào `demo_bundle/audio/` rồi chạy lại lệnh trên.)*

---

## 4. Tóm tắt kết quả mẫu (từ `outputs/demo_results.json`)

| Bản thu | Thời lượng | Thời gian chạy (RTX 4060) | OpenPA (`Acc / Flu / Pro / Total`) | CEFR tham chiếu | Praat nổi bật | Lỗi mức từ (Tầng 3) |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `suitcase_hjk.wav` (Hàn, Nữ) | `68.7s` | `46.6s` *(cold load)* | `7.81 / 7.14 / 7.09 / 7.04` | **B2** | `128 WPM`, `nPVI = 64.4`, `12` khoảng dừng (`0.52s`) | `2` lỗi: `morning` (`/ŋ/`), `flight` (`/t/`) |
| `suitcase_hqtv.wav` (Việt, Nam) | `27.6s` | **`4.1s`** *(warm)* | `7.45 / 6.69 / 6.63 / 6.63` | **B1** | `100 WPM`, `7` khoảng dừng (`0.92s`) | `0` lỗi cứng (`3` từ nên nghe lại) |
| `suitcase_pnv.wav` (Việt, Nữ) | `71.2s` | **`7.3s`** *(warm)* | `7.78 / 7.17 / 7.04 / 6.93` | **B1** | `78 WPM`, `15` khoảng dừng (`0.90s`) | `1` lỗi: `dress` (`/s/`) |

> **Lưu ý khoa học:** Mức CEFR (`A2–C1`) trong demo là mức tham chiếu thử nghiệm quy đổi từ điểm tổng thể `OpenPA (0–10)`, chưa hiệu chỉnh trên nhãn người chấm nói tự do (`Speak & Improve`).
