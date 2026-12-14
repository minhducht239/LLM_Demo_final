# Project 2: Audio-Aware LLM Examiner for IELTS Speaking (Pronunciation)

Hệ thống **AI Examiner cho IELTS Speaking chuyên sâu nhánh Pronunciation** (xây mới hoàn toàn từ đầu), kết hợp **Acoustic–Phonetic Bridge (Wav2Vec2-IPA + GOP + Praat Prosody)**, **L1-Agnostic Rubric RAG**, **PEFT/LoRA Acoustic Scorer (RTX 4060)** và **Groq LLM API**, đóng gói kèm **Streamlit Demo 4 Tab**.

## Tài liệu Dự án
- [Project2_Pronunciation_Plan.md](./Project2_Pronunciation_Plan.md) — Kiến trúc tổng thể, câu hỏi nghiên cứu, thiết kế thực nghiệm & 10 công trình tham khảo (2021–2026)
- [Project2_Team_Plan_4Members.md](./Project2_Team_Plan_4Members.md) — Kế hoạch Sprint 14 ngày (09/12 → 23/12/2026) chia việc cho nhóm 4 người
- [Project2_Evaluation_Metrics.md](./Project2_Evaluation_Metrics.md) — Chi tiết 5 nhóm chỉ số đánh giá (APA, MDD, Multi-L1 Fairness, Faithfulness, Latency)
- [notebooks/README.md](./notebooks/README.md) — 3 Notebook chạy thực nghiệm quy mô lớn trên **Google Colab / Kaggle GPU** (Full 2,500 test `P4` LoRA + 500–1,000 test Ablation + Bonus `P6: Qwen2-Audio-7B` 4-bit)

## Phân vai 4 Thành viên & Nhánh Git

| Thành viên | Nhánh Git | Thư mục sở hữu | Trách nhiệm chính |
| :---: | :--- | :--- | :--- |
| **TV1** | `feat/acoustic` | `src/asr/`, `src/acoustic/` | Groq Whisper + Wav2Vec2-IPA + GOP + S/D/I + Praat Prosody + MDD trên `L2-ARCTIC` |
| **TV2** | `feat/llm-rag` | `data/rag_kb/`, `src/rag/`, `src/llm/` | RAG Rubric (L1-agnostic) + Groq Examiner (`B0, B1, P1, P2, P3, P5`) + Faithfulness/Consistency |
| **TV3** | `feat/lora-eval` | `src/lora_scorer/`, `src/eval/`, `data/` | Dataset (`speechocean762`, `L2-ARCTIC`) + `WavLM-LoRA` (RTX 4060) + Ablation Study & Metrics |
| **TV4** | `feat/demo-ui` | `app/`, `configs/`, `src/schemas.py`, `tests/` | Shared JSON Contracts + Streamlit Demo 4 Tab + Tích hợp End-to-End |

## Cài đặt nhanh (Windows / Python 3.10 + RTX 4060)

```powershell
# 1. Tạo môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài PyTorch CUDA (cho RTX 4060) và các gói phụ thuộc
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 3. Cấu hình API Key
Copy-Item .env.example .env
# Điền GROQ_API_KEY vào file .env
```

## Chạy Kiểm thử & Demo

```powershell
# Kiểm thử 3 Hợp đồng JSON và toàn bộ 5 nhóm Evaluation Metrics
pytest -v

# Chạy ứng dụng Demo Streamlit (hỗ trợ sẵn Mock Mode & Live Mode)
streamlit run app/streamlit_app.py
```
