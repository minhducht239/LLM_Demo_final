# Kế hoạch Sprint 14 Ngày — Nhóm 4 Người (09/12/2026 → 23/12/2026)

> **Thời gian thực hiện: Đúng 14 ngày (09/12 → 23/12/2026).**
> Để vừa **hoàn thành thực nghiệm chuẩn chỉnh (`B0 → P5` + LoRA RTX 4060 + Multi-L1)** vừa có **Demo Streamlit mượt để bảo vệ**, nhóm cần tuân thủ **3 nguyên tắc cắt gọn thông minh**:
> 1. **Dữ liệu gọn — tải nhanh:** Dùng **`speechocean762`** trực tiếp qua Hugging Face (`mispeech/speechocean762`, ~600 MB, tải 2 phút) + **6 speakers đại diện đủ 6 nhóm L1 của `L2-ARCTIC`** (~600–900 câu có nhãn lỗi thủ công) + **20–30 mẫu IELTS Speaking** *(bỏ qua việc tải 315 giờ `Speak & Improve` vì quá nặng cho 2 tuần)*.
> 2. **Đẩy quy mô thực nghiệm lên Google Colab / Kaggle GPU (`notebooks/`):**
>    - `01_train_eval_lora_speechocean762.ipynb`: Huấn luyện `P4` (`WavLM-base-plus + LoRA`) và đánh giá **full 2.500 câu test** `speechocean762` (~15–20 phút trên Kaggle P100/T4).
>    - `02_extract_acoustic_and_mdd_l2arctic.ipynb`: Trích xuất GPU batch `Wav2Vec2-IPA + Praat` cho **500–2.500 câu** `speechocean762` và đánh giá **6 nhóm L1 `L2-ARCTIC`**.
>    - `03_ablation_groq_and_speech_llm.ipynb`: Mở rộng quy mô test Groq (`B0, B1, P1, P2, P3, P5`) lên **500–1.000 câu stratified** (xoay vòng 4 key Groq + checkpoint `.jsonl`) và mở khóa thêm nhánh đối chứng **Bonus `P6`: Zero-shot Speech-LLM (`Qwen2-Audio-7B-Instruct` 4-bit)** trên GPU 16GB!
> 3. **Khóa 3 Hợp đồng JSON ngay Ngày 1–2** để cả 4 thành viên làm song song 100% không chờ nhau.
>
> Bộ công thức & ngưỡng đánh giá chi tiết xem tại: `Project2_Evaluation_Metrics.md`

---

## 1. Phân vai & Sở hữu Mã nguồn (4 Thành viên)

| TV | Vai trò | Thư mục sở hữu | Nhiệm vụ trọng tâm trong 14 ngày |
| :---: | :--- | :--- | :--- |
| **TV1** | **Speech & Acoustic Engineer** | `src/asr/`, `src/acoustic/` | `Groq Whisper` word timestamps + `Wav2Vec2-IPA` + G2P + GOP + S/D/I + `Praat` Prosody ($F_0$, stress, `nPVI`, pauses) + đánh giá **MDD (F1/FAR/FRR/DER/PER)** trên 6 L1 `L2-ARCTIC` |
| **TV2** | **LLM, RAG & Prompt Engineer** | `data/rag_kb/`, `src/rag/`, `src/llm/` | RAG KB L1-agnostic (IELTS Band 4–9, Functional Load, Anchor Bank) + `FAISS/ChromaDB` + Groq Examiner (`B0, B1, P1, P2, P3, P5`, JSON mode) + đo **Evidence Grounding & Consistency** |
| **TV3** | **LoRA & Evaluation Lead** | `src/lora_scorer/`, `src/eval/`, `data/` | Tải dataset + cài toàn bộ **`src/eval/metrics.py`** (5 nhóm metric) + huấn luyện **`P4` (`WavLM-base-plus + LoRA`)** trên RTX 4060 + hiệu chuẩn IELTS Band + chủ trì chạy Ablation `B0 → P5` & vẽ biểu đồ |
| **TV4** | **Streamlit Demo & Integration Lead** | `app/`, `configs/`, `src/schemas.py`, `tests/mocks/` | Dựng repo + khóa `src/schemas.py` & 3 mock JSONs + **Streamlit App 4 Tab** (Live Mic + IPA Heatmap + Audio/TTS Replay + Plotly $F_0$ + So sánh `B0` vs. `P5` + Benchmark Dashboard) + ghép báo cáo/video |

---

## 2. Sơ đồ Phối hợp Song song

```mermaid
flowchart LR
    M0["Ngày 1 (09/12): TV4 khóa src/schemas.py + 3 Mock JSON"] --> TV1["TV1: Audio -> AcousticEvidenceReport"]
    M0 --> TV3["TV3: Audio -> LoRAScoreResult (RTX 4060)"]
    M0 --> TV2["TV2: Evidence + LoRA + RAG -> ExaminerOutput (Groq)"]

    TV1 -->|"Contract 1"| TV2
    TV1 -->|"Contract 1"| TV3
    TV3 -->|"Contract 2"| TV2
    TV2 -->|"Contract 3"| TV3
    TV2 -->|"Contract 3"| TV4["TV4: Streamlit Demo 4 Tab"]
    TV1 -->|"F0 & Word Timestamps"| TV4
    TV3 -->|"Metrics CSV & Plots"| TV4
```

---

## 3. Lịch trình Chi tiết Từng Ngày (09/12 → 23/12/2026)

### Giai đoạn 1: Khởi tạo & Khóa Hợp đồng (Ngày 1–3: 09/12 – 11/12)

| Ngày | TV1 (Acoustic) | TV2 (LLM & RAG) | TV3 (LoRA & Eval) | TV4 (Demo & Integration) |
| :--- | :--- | :--- | :--- | :--- |
| **09/12 (T4)** | Test `Groq Whisper` (`whisper-large-v3-turbo`) lấy word timestamps trên 5 audio mẫu | Soạn nội dung IELTS Band 4–9 + bảng *Functional Load* (L1-agnostic) | Tải `speechocean762` (HF) & 6-L1 subset `L2-ARCTIC`; tạo stratified 250-sample test split | Khởi tạo repo Git, `requirements.txt`, cài CUDA RTX 4060, viết `src/schemas.py` + **3 mock JSONs** |
| **10/12 (T5)** | Code `segmental.py`: load `Wav2Vec2-IPA` + G2P (`g2p_en`/`phonemizer`) | Dựng `data/rag_kb/` + `retriever.py` (FAISS/ChromaDB) & dựng **Baseline `B0`** | Viết trọn bộ `src/eval/metrics.py` (PCC, SRCC, MAE, RMSE, QWK, ICC, Bias, MDD F1/FAR/FRR/DER) | Dựng khung **Streamlit App** + **Tab 1** (ghi âm `st.audio_input`, upload `.wav`, Word IPA Heatmap dùng mock JSON) |
| **11/12 (T6)** | Hoàn thiện tính **GOP** + so khớp S/D/I trong `segmental.py` | Test ổn định `B0` JSON mode trên Groq; viết prompt cho **`P1`, `P2`, `P3`** | Chạy benchmark **`B0`** (250 câu) lấy mốc đối chứng đầu tiên; viết `dataset.py` cho LoRA | Hoàn thiện click từ xem `Canonical vs. Spoken IPA` + cắt đoạn audio nghe lại từng từ |

> **Checkpoint M1 (Tối 11/12 — 21:00):** Hợp đồng `schemas.py` ổn định; `metrics.py` chạy pass unit test; có điểm baseline `B0` đầu tiên; giao diện Tab 1 hiển thị đẹp với mock JSON.

---

### Giai đoạn 2: Hoàn thiện Engine, Huấn luyện LoRA & Tích hợp Live (Ngày 4–7: 12/12 – 15/12)

| Ngày | TV1 (Acoustic) | TV2 (LLM & RAG) | TV3 (LoRA & Eval) | TV4 (Demo & Integration) |
| :--- | :--- | :--- | :--- | :--- |
| **12/12 (T7)** | Code `prosody.py` (`Praat-Parselmouth` + `librosa`: $F_0$, stress, `nPVI`, pauses) + `evidence_builder.py` | Xây dựng **Multi-L1 Anchor Bank** trong RAG; test `P1, P2, P3` trên 10 file mock/thật | Huấn luyện **`P4` (`WavLM-base-plus + PEFT LoRA`)** trên RTX 4060 (2.500 câu train `speechocean762`) | Dựng **Tab 2** (biểu đồ Plotly đường cong $F_0$ Pitch Contour + Pause Timeline + nút nghe mẫu TTS) |
| **13/12 (CN)** | Tích hợp thật `Audio → TV1 → TV2 → TV4`; sửa lỗi alignment/edge cases | Kết nối thật RAG + Groq `P3` với JSON thật từ TV1 | Đánh giá `P4` trên full 2.500 câu test `speechocean762`; viết `infer_lora.py` + hàm hiệu chuẩn 0–10 → IELTS 0–9 | **Tích hợp lần 1 (M2):** Nối thật backend vào Tab 1 & Tab 2, chạy thử live trên micro |
| **14/12 (T2)** | Chạy đánh giá **MDD (`F1, FAR, FRR, PER, DER`)** tách riêng **6 nhóm L1** trên `L2-ARCTIC` | Tích hợp tín hiệu `LoRAScoreResult` của TV3 vào prompt tạo cấu hình đề xuất **`P5`** | Thu thập & chuẩn hóa 20–30 mẫu **IELTS Mini-Validation Set**; viết `run_experiments.py` (checkpoint `.jsonl`) | Xây dựng **Tab 3 (So sánh trực tiếp `B0` vs. `P5`)** trên cùng 1 audio + tối ưu caching (< 4–5s) |
| **15/12 (T3)** | Chạy trích xuất & lưu cache toàn bộ `AcousticEvidenceReport` cho 250 câu test + 25 mẫu IELTS | Kiểm thử `B1` (`llama-3.1-8b-instant`) & `P5` trên 20 mẫu, tinh chỉnh prompt giảm lỗi JSON | Chạy dry-run pipeline `run_experiments.py` trên 20 mẫu, kiểm tra đầy đủ 5 nhóm metric | Xây dựng **Tab 4 (Benchmark & Multi-L1 Dashboard)** sẵn sàng đọc CSV/PNG kết quả từ TV3 |

> **Checkpoint M2 (Tối 13/12 — 21:00):** Demo Streamlit chạy được luồng thật từ micro → IPA/Prosody → Groq Examiner.
> **Checkpoint M2.5 (Tối 15/12 — 21:00):** Toàn bộ feature cache đã xong, sẵn sàng chạy batch thực nghiệm toàn phần ngày 16/12.

---

### Giai đoạn 3: Chạy Thực nghiệm Toàn phần & Đóng băng Code (Ngày 8–11: 16/12 – 19/12)

| Ngày | TV1 (Acoustic) | TV2 (LLM & RAG) | TV3 (LoRA & Eval) | TV4 (Demo & Integration) |
| :--- | :--- | :--- | :--- | :--- |
| **16/12 (T4)** | Hỗ trợ chạy batch Groq key riêng; phân tích lỗi âm học (Error Analysis: ồn, nối âm, Whisper sửa sai) | Hỗ trợ chạy batch **`P1, P2, P3, P5`** (dùng 4 API keys song song để vượt rate-limit) | Điều phối chạy xong toàn bộ **Ablation Matrix (`B0, B1, P1, P2, P3, P4, P5`)** trên `speechocean762` & IELTS set | Tối ưu UI/UX Streamlit (loading states, giải thích thuật ngữ dễ hiểu, chọn 3 audio mẫu test nhanh) |
| **17/12 (T5)** | Xuất bảng & biểu đồ **Multi-L1 Fairness** ($\sigma_{\text{L1}}, \Delta_{\text{L1}}$ trên 6 L1 `L2-ARCTIC`) | Chạy **Consistency (3x variance, Krippendorff's $\alpha$)** & **Evidence Grounding / Hallucination Rate** (`B0` vs. `P5`) + Audit 25 mẫu feedback | Tổng hợp toàn bộ bảng kết quả (`PCC, SRCC, MAE, RMSE, QWK, ICC, Bias, Adjacent%`), vẽ scatter & confusion plots | Nạp toàn bộ CSV/PNG thật vào **Tab 4 Streamlit**; đo **End-to-End Latency (`p50, p95`)** & JSON Validity Rate |
| **18/12 (T6)** | Fix các lỗi nhỏ cuối cùng ở module âm học & viết README cho `src/acoustic/` | Fix các lỗi nhỏ ở prompt/RAG & viết README cho `src/llm/` | Kiểm tra chéo 100% số liệu (reproducibility check) | **Kiểm thử End-to-End toàn diện** trên nhiều giọng & độ dài audio (10s–90s), fix mọi bug UI |
| **19/12 (T7)** | Merge PR cuối vào `main` | Merge PR cuối vào `main` | Merge PR cuối vào `main` | **Checkpoint M3 (Code Freeze — Tối 19/12):** Đóng băng `main`, quay video Demo chuẩn kịch bản `B0` vs. `P5` |

---

### Giai đoạn 4: Viết Báo cáo, Slide & Tổng duyệt Bảo vệ (Ngày 12–14: 20/12 – 23/12)

| Ngày | TV1 | TV2 | TV3 | TV4 |
| :--- | :--- | :--- | :--- | :--- |
| **20/12 (CN)** | Viết Báo cáo phần *Acoustic–Phonetic Pipeline & Kết quả MDD đa L1* | Viết Báo cáo phần *IELTS Rubric RAG, Functional Load & Hallucination Analysis* | Viết Báo cáo phần *PEFT/LoRA, Evaluation Metrics & Ablation Study (`B0 → P5`)* | Viết Báo cáo phần *Kiến trúc Hệ thống, Latency & Streamlit Demo* |
| **21/12 (T2)** | Ghép báo cáo chung & rà soát trích dẫn bài báo (2021–2026) | Chỉnh sửa nhất quán thuật ngữ & chuẩn bị ví dụ minh họa feedback `B0` vs. `P5` | Kiểm tra lại toàn bộ bảng biểu, số liệu, công thức metric trong báo cáo | Thiết kế **Slide bảo vệ** gắn biểu đồ thật & ảnh/GIF từ Demo |
| **22/12 (T3)** | **Tổng duyệt (Dry-run toàn nhóm):** Chạy thử Demo live + bấm giờ thuyết trình + luyện trả lời bộ câu hỏi phản biện theo đúng mảng của từng người | *(cùng tổng duyệt)* | *(cùng tổng duyệt)* | Chuẩn bị bản backup offline (3 file audio chuẩn + video demo) phòng rủi ro mạng/micro |
| **23/12 (T4)** | **DEADLINE: Nộp báo cáo, mã nguồn & Trình diễn Demo Project 2!** | | | |

---

## 4. Quy tắc Vận hành Nhanh trong 14 Ngày

- **Daily Standup 10 phút lúc 21:00 mỗi tối** (nhắn ngắn trên nhóm chat theo mẫu: *Hôm nay xong gì / Ngày mai làm gì / Có bị kẹt ở đâu không*).
- **Git Branch cố định:** `feat/acoustic` (TV1), `feat/llm-rag` (TV2), `feat/lora-eval` (TV3), `feat/demo-ui` (TV4) → Merge về `main` tại 3 mốc **11/12, 13/12, 19/12**.
- **Quản lý Groq API:** Cả 4 bạn đều tạo tài khoản Groq lấy key riêng; mọi script chạy thực nghiệm **bắt buộc ghi checkpoint từng dòng `.jsonl`** và có `time.sleep` + exponential backoff để không bao giờ mất dữ liệu khi chạy batch ngày 16/12.
