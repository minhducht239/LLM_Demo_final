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

> **Lưu ý:** Thư mục `audio/` và `outputs/` không được đưa lên git (đã nằm trong `.gitignore`), nên cần tự chuẩn bị các file này cục bộ trước khi chạy CLI. Giao diện demo offline của app dùng `data/demo/demo_results.json` thay thế và không cần hai thư mục này.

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
   - **4 điểm đa khía cạnh OpenPA (`0–10`)**: Tổng thể, Độ chính xác, Độ trôi chảy, Ngữ điệu + Band IELTS tham chiếu (chưa hiệu chỉnh).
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

| Bản thu | Thời lượng | Thời gian chạy (RTX 4060) | OpenPA (`Acc / Flu / Pro / Total`) | Band IELTS tham chiếu (chưa hiệu chỉnh) | Praat nổi bật | Lỗi Tầng 3+5 (cân đối P/R) & Từ nên nghe lại |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `suitcase_hjk.wav` (Hàn, Nữ) | `68.7s` | `34.3s` *(cold load)* | `7.91 / 7.19 / 7.10 / 7.14` | **6.0–7.0** | `132 WPM`, `nPVI = 60.0`, `9` khoảng dừng (`0.58s`) | `6` lỗi: `rush` (`/ʌ/→/ɑ/`), `rushed`, `suitcase` (`67.66s`, `/u/→/ʊ/`), `suitcase` (`40.08s`, vấp `sc`), `wrong`, `woman` |
| `suitcase_hqtv.wav` (Việt, Nam) | `27.6s` | **`4.2s`** *(warm)* | `7.45 / 6.69 / 6.63 / 6.63` | **5.5–6.5** | `102 WPM`, `3` khoảng dừng (`0.96s`) | `2` lỗi (100% khớp GT): `recognize` (`8.1/10`), `that's` (`7.9/10`); Nghe lại: `about`, `male` |
| `suitcase_pnv.wav` (Việt, Nữ) | `71.2s` | **`9.8s`** *(warm)* | `7.76 / 7.15 / 7.04 / 6.92` | **5.5–6.5** | `78 WPM`, `12` khoảng dừng (`0.99s`) | `6` lỗi: `suitcase` (`46.13s` khớp GT `/u/→/ʊ/`), `ways`, `women`, `actually`, `suitcase` (`55.3s`, `68.7s`); Nghe lại: `crossing`, `similarly`, `suitcases` |

> **Lưu ý khoa học:** Khoảng Band IELTS trong demo là mức tham chiếu thử nghiệm quy đổi từ điểm tổng thể `OpenPA (0–10)`, chưa hiệu chỉnh trên nhãn giám khảo cho nói tự do.
