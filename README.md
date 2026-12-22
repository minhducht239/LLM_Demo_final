# Project 2: Audio-Aware LLM Examiner for IELTS Speaking (Pronunciation)

Demo Streamlit phân tích một clip nói tự do tiếng Anh và trả về **khoảng Band IELTS Pronunciation tham chiếu (chưa hiệu chỉnh)**, nhận xét tiếng Việt và lỗi nghi ngờ kèm mốc nghe lại. Wav2Vec2 và Whisper xử lý audio tại máy. Luồng xử lý: audio đi qua OpenPA cùng bằng chứng phát âm và ngữ điệu (phoneme/prosody), rồi được lọc thành một Evidence Card. **IELTS Pronunciation examiner** đọc Evidence Card và trả về khoảng band kèm nhận xét, mặc định bằng luật tất định chạy local, còn Groq, Ollama hoặc HF là tùy chọn. Bước post-check kiểm tra đầu ra trước khi hiển thị.

Bản đầu dùng mức chênh lệch giữa chuỗi âm vị quan sát và cách đọc trong từ điển để ước lượng thô khoảng Band IELTS Pronunciation. Demo chỉ hiển thị từng lỗi khi có thêm bằng chứng âm học. Các ngưỡng trong `configs/config.yaml` dùng cho thử nghiệm và chưa được hiệu chỉnh với nhãn phát âm IELTS do giám khảo. [Quyết định dự án](docs/wiki/index.md)

Mục **Từ nên nghe lại** xuất hiện khi một số từ có chênh lệch âm học đáng kể và chưa đủ bằng chứng để xác định lỗi cụ thể. Người học có thể phát riêng đoạn ghi âm tương ứng.

## Chạy demo

```bash
python -m streamlit run app/streamlit_app.py
```

Lệnh trên mở giao diện Streamlit. Chọn chế độ **Demo offline** để dùng 3 clip mẫu, không cần API key. Chi tiết về examiner và các chế độ LLM xem tại [docs/llm-examiner-strategy.md](./docs/llm-examiner-strategy.md).

## Tài liệu Dự án

### Định hướng hiện hành (Local IELTS Band tham chiếu & Bằng chứng âm học)
- [docs/wiki/index.md](./docs/wiki/index.md) — Wiki tổng hợp quyết định kiến trúc ([ADR-0001](./docs/adr/0001-acoustic-evidence-for-pronunciation.md), [ADR-0002](./docs/adr/0002-local-pronunciation-evolution.md)) và nhật ký thực nghiệm demo
- [docs/research/pronunciation-research-report.md](./docs/research/pronunciation-research-report.md) — Báo cáo nghiên cứu đối chiếu, khung chỉ số đánh giá 7 tầng (Audio + LLM) và backlog cải tiến theo thứ tự ưu tiên
- [GLOSSARY.md](./GLOSSARY.md) — Thuật ngữ thống nhất của nhánh Pronunciation local
- [notebooks/README.md](./notebooks/README.md) — Hướng dẫn chạy benchmark PyTorch WavLM (`04_pytorch_wavlm_pronunciation.ipynb`) và các notebook GPU

### Tài liệu kế hoạch ban đầu (Tham khảo / Đối chứng mở rộng)
- [Project2_Pronunciation_Plan.md](./Project2_Pronunciation_Plan.md) — Thiết kế đề xuất ban đầu (Groq Cloud, IELTS Band 0–9, 10 công trình tham khảo 2021–2026)
- [Project2_Team_Plan_4Members.md](./Project2_Team_Plan_4Members.md) — Kế hoạch Sprint 14 ngày chia việc nhóm 4 người
- [Project2_Evaluation_Metrics.md](./Project2_Evaluation_Metrics.md) — Tổng quan 5 nhóm chỉ số đánh giá nền tảng (được mở rộng thành khung 7 tầng trong báo cáo nghiên cứu)

## Phân vai 4 Thành viên & Nhánh Git

| Thành viên | Nhánh Git | Thư mục sở hữu | Trách nhiệm chính |
| :---: | :--- | :--- | :--- |
| **TV1** | `feat/acoustic` | `src/asr/`, `src/acoustic/` | Groq Whisper + Wav2Vec2-IPA + GOP + S/D/I + Praat Prosody + MDD trên `L2-ARCTIC` |
| **TV2** | `feat/llm-rag` | `data/rag_kb/`, `src/rag/`, `src/llm/` | RAG Rubric (L1-agnostic) + Groq Examiner (`B0`, `B1`, `P1`, `P2`, `P3`, `P5`) + Faithfulness/Consistency |
| **TV3** | `feat/lora-eval` | `src/lora_scorer/`, `src/eval/`, `data/` | Dataset (`speechocean762`, `L2-ARCTIC`) + `WavLM-LoRA` (RTX 4060) + Ablation Study & Metrics |
| **TV4** | `feat/demo-ui` | `app/`, `configs/`, `src/schemas.py`, `tests/` | Shared JSON Contracts + Streamlit Demo 4 Tab + Tích hợp End-to-End |

## Cài đặt demo local

Cần Python 3.11, FFmpeg trong PATH và Ollama nếu muốn dùng hướng dẫn do LLM chọn.

```powershell
# 1. Tạo môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Lần đầu chạy có thể cần tải checkpoint công khai của Whisper và Wav2Vec2. Sau đó ASR, phân tích phát âm và Ollama xử lý clip trên máy. Thu âm hoặc tải một clip tiếng Anh, rồi bấm **Đánh giá phát âm**. Nếu đoạn thu thiếu bằng chứng, ứng dụng giải thích vì sao chưa thể gán mức.

## Baseline Speak & Improve

Script đọc ánh xạ dữ liệu ở `text_generate/config/si_paths.yaml` trong thư mục S&I đã chuẩn bị. Mô hình Ridge dùng đặc trưng âm học gộp theo bài nộp để dự đoán **điểm nói tổng hợp Part 1**. Kết quả là thực nghiệm riêng với mô hình dự đoán trung bình làm mốc so sánh. Báo cáo và trọng số được lưu local trong `outputs/si_baseline/`.

```powershell
python -m src.eval.si_baseline --data-root 'D:\hoctap\Project1_KySu'
python -m pytest -q tests
```
