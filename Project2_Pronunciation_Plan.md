# Project 2: AI Examiner cho IELTS Speaking — Nâng cao Đánh giá Phát âm (Pronunciation) với Audio-Aware LLM

> **Bối cảnh & Cấu hình đã chốt:**
> - **Tính chất dự án:** **Xây mới hoàn toàn từ đầu (Standalone)** — không phụ thuộc mã nguồn có sẵn (tài liệu `Project1_AI_Examiner_LLM_Baseline.pdf` chỉ đóng vai trò kế hoạch tham khảo ban đầu, chưa triển khai). Mốc đối chứng **Text-Only LLM (`B0`)** sẽ được tự cài đặt trực tiếp bên trong dự án này để so sánh định lượng công bằng.
> - **Mục tiêu:** Song hành **Thực nghiệm khoa học (Ablation + RAG + LoRA)** và **Ứng dụng Demo trực quan**.
> - **LLM & ASR Cloud:** **Groq API** (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, và `whisper-large-v3-turbo`).
> - **Phần cứng cục bộ phát hiện:** Python `3.10.11`, **NVIDIA GeForce RTX 4060 (8 GB VRAM)** — đủ sức chạy local toàn bộ Speech Frontend (`Wav2Vec2-IPA`, `HuBERT`, `Praat`) và huấn luyện **LoRA** trên Speech Foundation Models / 3B–4B models.
> - **Phạm vi người nói:** **L1-agnostic (tổng quát cho mọi ngôn ngữ mẹ đẻ)** — đánh giá dựa trên độ dễ hiểu (*intelligibility*) và tải chức năng (*functional load*), không thiên vị giọng bản xứ.
> - **Giao diện Demo:** **Streamlit** (hỗ trợ ghi âm gốc `st.audio_input`, vẽ biểu đồ Plotly $F_0$, hiển thị IPA Heatmap và chế độ so sánh *Text-Only Baseline vs. Audio-Aware Examiner*).

---

## 1. Bối cảnh & Phạm vi Bài toán (Xây mới chuyên sâu nhánh Pronunciation)

Dựa trên định hướng tham khảo ban đầu trong `Project1_AI_Examiner_LLM_Baseline.pdf`, khi đánh giá IELTS Speaking chỉ qua luồng `Audio → STT → Text LLM`, tiêu chí **Pronunciation** là điểm yếu lớn nhất do mô hình STT loại bỏ hoàn toàn đặc trưng âm học và thường tự động "sửa" từ phát âm sai thành văn bản chuẩn.

Vì kế hoạch ban đầu chưa được triển khai, **Project 2** được thiết kế như một **hệ thống độc lập hoàn chỉnh từ đầu**, tập trung sâu vào nhánh **Pronunciation** theo chuẩn **IELTS Speaking Band Descriptors** trên phạm vi **mọi L1**:

| Trụ cột IELTS Pronunciation | Đặc trưng cần đánh giá (L1-agnostic) | Kỹ thuật trích xuất (Local RTX 4060) |
| :--- | :--- | :--- |
| **Segmental (Âm vị)** | Lỗi thay thế (*substitution*), lược âm (*deletion*), chèn âm (*insertion*); mức độ ảnh hưởng đến nhận diện từ (**Functional Load** — ví dụ lỗi làm lẫn cặp tối thiểu như `/p/–/b/`, `/iː/–/ɪ/` nghiêm trọng hơn biến thể giọng địa phương) | `Wav2Vec2-IPA` (`facebook/wav2vec2-lv-60-espeak-cv-ft`) + Forced Alignment / CTC + **GOP (Goodness of Pronunciation)** + đối chiếu **Canonical IPA vs. Spoken IPA** |
| **Suprasegmental (Siêu đoạn tính — phân tách Band 7–9)** | **Word stress** (trọng âm từ), **Sentence stress** (trọng âm câu), **Intonation** (biến thiên cao độ $F_0$, tránh monotone), **Rhythm & Chunking** (nhịp điệu, ngắt nghỉ hợp lý theo cụm nghĩa) | `praat-parselmouth` + `librosa`: trích xuất $F_0$ (mean, std, range, slope), intensity ratio, syllable duration variance (`nPVI`), speaking/articulation rate, pause distribution |
| **Intelligibility (Độ dễ hiểu tổng thể)** | Mức độ nỗ lực của người nghe (*listener effort*); L1 accent chỉ bị trừ điểm khi làm suy giảm khả năng hiểu | Kết hợp `word_probability` từ Whisper, tỷ lệ lỗi âm vị trọng yếu, và điểm hồi quy từ **LoRA Acoustic Scorer** (`HuBERT/WavLM + LoRA`) |

---

## 2. Câu hỏi Nghiên cứu (Research Questions)

- **RQ1 (Text-Only vs. Audio-Aware):** Việc cung cấp bằng chứng âm học–âm vị có cấu trúc (IPA alignment, GOP, prosody $F_0$/stress/rhythm) cho LLM qua Groq API cải thiện mức độ tương đồng với giám khảo người (PCC, SRCC, QWK, MAE) như thế nào so với baseline chỉ dùng transcript (`B0: Text-Only LLM`)?
- **RQ2 (Ablation & Kiến trúc Cải tiến — RAG vs. LoRA):** Trong hệ thống đánh giá phát âm tổng quát mọi L1, từng thành phần đóng góp ra sao:
  - Đặc trưng **Segmental (IPA/GOP)** so với bổ sung **Suprasegmental (Prosody)**?
  - **Rubric + Anchor RAG** (truy xuất mô tả Band & mẫu chuẩn tương đồng về hồ sơ âm học)?
  - **PEFT/LoRA Acoustic Scorer** (`WavLM/HuBERT + LoRA` huấn luyện trên `speechocean762` ngay trên RTX 4060) kết hợp làm tín hiệu hiệu chuẩn (calibration) cho Groq LLM?
- **RQ3 (Khả năng Khái quát đa L1 & Giảm ảo giác):** Hệ thống có giữ được độ ổn định công bằng giữa nhiều nhóm L1 khác nhau (6 nhóm L1 trong `L2-ARCTIC`: Arabic, Chinese, Hindi, Korean, Spanish, Vietnamese) và giảm tỷ lệ nhận xét phát âm ảo giác (*hallucinated feedback*) so với baseline `B0` không?

---

## 3. Kiến trúc Hệ thống (Groq API + Local RTX 4060 + Streamlit)

```mermaid
flowchart TD
    A["Audio Input (.wav / Streamlit Mic)"] --> B["ASR & Word Alignment (Groq whisper-large-v3-turbo / WhisperX)"]
    A --> C["Segmental Engine - RTX 4060 (Wav2Vec2-IPA + G2P + GOP + S/D/I Alignment)"]
    A --> D["Prosody Engine - CPU (Praat-Parselmouth + librosa: F0, Stress, nPVI, Pauses)"]
    A --> E["LoRA Acoustic Scorer - RTX 4060 (WavLM/HuBERT + PEFT LoRA Multi-Aspect Head)"]

    B --> F["Structured Acoustic-Phonetic Evidence Builder (JSON Report)"]
    C --> F
    D --> F
    E --> F

    G["Vector Store RAG - ChromaDB/FAISS (IELTS Band 4-9 Descriptors + Multi-L1 Anchors + Functional Load Guide)"] --> H["Groq LLM Examiner (llama-3.3-70b-versatile / JSON Mode)"]
    F --> H

    H --> I["Structured Output: IELTS Band + 4 Sub-scores + Timestamped IPA Evidence + Drills"]
    I --> J["Streamlit Demo UI (Heatmap + Pitch Contour + Audio Replay + Text-Only vs Audio-Aware Diff)"]
```

### Vì sao kiến trúc này tối ưu cho **RTX 4060 (8 GB) + Groq API**?

1. **Tốc độ phản hồi Demo cực nhanh (~2–4 giây / câu nói):**
   - `Wav2Vec2-IPA` (~1.2 GB VRAM) và `WavLM/HuBERT + LoRA` (~0.8 GB VRAM) chạy song song gọn nhẹ trong 8 GB VRAM của RTX 4060.
   - `Groq API` (`whisper-large-v3-turbo` + `llama-3.3-70b-versatile`) xử lý ASR và suy luận Rubric JSON chỉ trong < 1 giây.
2. **Đáp ứng trọn vẹn định hướng RAG + PEFT/LoRA của Project 2:**
   - **RAG (ChromaDB / FAISS + `sentence-transformers`):** Truy xuất đúng IELTS Band Descriptors + các mẫu chuẩn (anchor samples) gần nhất với hồ sơ lỗi âm học + bảng hướng dẫn *Functional Load* (L1-agnostic).
   - **PEFT / LoRA (Hugging Face `peft` trên RTX 4060):** Fine-tune trực tiếp **WavLM-base-plus / HuBERT-base + LoRA** cho bài toán dự đoán đa khía cạnh (`accuracy`, `prosody`, `fluency`, `completeness`, `total`) trên `speechocean762` (mất ~15–25 phút/run trên RTX 4060). Tín hiệu điểm định lượng này được nạp vào JSON Report để **hiệu chuẩn (calibrate)** band điểm cho Groq LLM, khắc phục hiện tượng LLM chấm quá tay (*score inflation*).
   - *(Mở rộng tùy chọn trên Colab T4 16GB):* Cung cấp thêm 1 notebook đánh giá đối chứng **Zero-shot Speech-LLM (`Qwen2-Audio-7B-Instruct`)** để làm giàu bảng so sánh nghiên cứu.

---

## 4. Thiết kế Thực nghiệm (Experimental Protocol)

### 4.1. Bộ Dữ liệu (Đa L1 & Đa tác vụ)

| Dataset | Đặc điểm (L1-agnostic) | Mục đích trong Thực nghiệm |
| :--- | :--- | :--- |
| **[speechocean762](https://github.com/jimbozhang/speechocean762)** | 5.000 câu đọc (2.500 train / 2.500 test), 5 chuyên gia chấm ở mức Phoneme / Word / Utterance (Accuracy, Fluency, Prosody, Completeness, Total) | Huấn luyện & đánh giá **LoRA Acoustic Scorer**; chạy toàn bộ **Ablation Study** (PCC, SRCC, MAE, RMSE, QWK) |
| **[L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/)** | 24 người nói thuộc **6 nhóm L1 khác nhau** (Arabic, Chinese, Hindi, Korean, Spanish, Vietnamese) có nhãn lỗi âm vị S/D/I thủ công | Đánh giá **Mispronunciation Detection & Diagnosis (MDD)** (Precision, Recall, F1, PER) và kiểm chứng **tính công bằng đa L1** (phân tích phương sai theo từng L1) |
| **[Speak & Improve Corpus 2025](https://arxiv.org/abs/2412.11986)** *(hoặc tập mẫu IELTS Speaking công khai)* | Dữ liệu **nói tự do (spontaneous speech)** tương đồng trực tiếp với IELTS Speaking | Kiểm thử tổng quát hóa từ read-speech sang spontaneous speech; xây dựng **Anchor Bank** hiệu chuẩn thang IELTS Band 4.0–9.0 |

### 4.2. Ma trận So sánh Các Mô hình (Ablation Matrix)

Tất cả các cấu hình dùng Groq API sẽ cố định `temperature = 0.0` (và chạy lặp 3 lần ở `temperature = 0.2` để đo độ nhất quán/variance):

| Mã | Tên cấu hình | Đầu vào cho Examiner | Mục đích kiểm chứng |
| :---: | :--- | :--- | :--- |
| **B0** | **Text-Only Baseline** (Groq `llama-3.3-70b`) | Chỉ Transcript từ Whisper | Mốc đối chứng tự dựng (chứng minh text-only thất bại ở Pronunciation) |
| **B1** | **Fast LLM Baseline** (Groq `llama-3.1-8b-instant`) | Full Acoustic-Phonetic Report | So sánh hiệu năng/tốc độ giữa mô hình 8B vs. 70B |
| **P1** | **Segmental-Only Hybrid** (Groq 70B) | Transcript + IPA Alignment + GOP | Đo tác động riêng của đặc trưng âm vị (Segmental) |
| **P2** | **Full Hybrid (Seg + Prosody)** (Groq 70B) | P1 + Prosody ($F_0$, Stress, nPVI, Pauses) | Đo tác động khi bổ sung siêu đoạn tính (Suprasegmental) |
| **P3** | **Full Hybrid + Rubric/Anchor RAG** (Groq 70B) | P2 + Truy xuất Band Descriptors & Anchors | Đo tác động của RAG trong việc hiệu chuẩn điểm & rubric alignment |
| **P4** | **LoRA Acoustic Scorer (Local RTX 4060)** | Audio → `WavLM/HuBERT + LoRA` (multi-aspect) | Baseline thuần âm học tinh chỉnh bằng PEFT/LoRA (không có giải thích ngôn ngữ) |
| **P5** | **Proposed System (LoRA Calibrated + Hybrid RAG + Groq 70B)** | Kết hợp P3 + điểm dự báo hiệu chuẩn từ P4 | **Hệ thống đề xuất cuối cùng** (vừa đạt tương quan điểm cao nhất, vừa có giải thích IPA/ngữ điệu minh bạch) |

### 4.3. Chỉ số Đánh giá (Evaluation Metrics)

1. **Tương đồng điểm số (trên `speechocean762` & IELTS samples):** `PCC` (Pearson), `SRCC` (Spearman), `MAE`, `RMSE`, `QWK` (Quadratic Weighted Kappa), `Exact / Adjacent Agreement` ($\pm 0.5$ IELTS band).
2. **Độ chính xác phát hiện lỗi âm vị (trên 6 nhóm L1 của `L2-ARCTIC`):** `Precision`, `Recall`, `F1-score`, `PER`, `FAR/FRR` — báo cáo **tổng thể và tách riêng theo từng nhóm L1** để chứng minh tính L1-agnostic.
3. **Chất lượng Bằng chứng & Tính nhất quán:**
   - **Evidence Grounding Rate (%):** Tỷ lệ từ/âm LLM nêu lỗi thực sự khớp với nhãn lỗi trong audio (đo giảm ảo giác so với `B0`).
   - **Score Variance:** Độ lệch chuẩn điểm khi chạy lặp 3 lần.
   - **Feedback Quality (LLM-as-a-Judge + Human Audit trên 30 mẫu):** Đánh giá 3 tiêu chí (Đúng Rubric, Rõ nguyên nhân âm học, Có thể thực hành sửa ngay).

---

## 5. Thiết kế Ứng dụng Demo (Streamlit)

Ứng dụng Streamlit chạy tại `localhost:8501`, gồm **4 Tab chính**:

1. **Tab 1 — Live IELTS Pronunciation Examiner:**
   - Chọn đề IELTS Speaking Part 1 / 2 / 3 -> Thu âm trực tiếp (`st.audio_input`) hoặc upload `.wav/.mp3`.
   - Hiển thị **IELTS Pronunciation Band** + Biểu đồ Radar 4 chiều (*Segmental Accuracy, Stress & Rhythm, Intonation, Intelligibility*).
   - **Word-level IPA Heatmap:** Văn bản tô màu Xanh / Vàng / Đỏ theo điểm GOP; click hoặc chọn từ lỗi để xem `Expected IPA` vs. `Spoken IPA`, mô tả cách đặt lưỡi/khẩu hình, nghe lại chính đoạn phát âm của mình và nghe giọng đọc chuẩn tham khảo (TTS).
2. **Tab 2 — Prosody & Intonation Inspector:**
   - Biểu đồ Plotly đường cong cao độ **$F_0$ (Pitch Contour)** theo thời gian kèm vị trí từng từ.
   - Biểu đồ phân bố **khoảng lặng (pauses)**, tốc độ nói (WPM), và chỉ số biến thiên ngữ điệu (so với ngưỡng tự nhiên).
3. **Tab 3 — So sánh Trực tiếp: Text-Only Baseline (`B0`) vs. Audio-Aware Examiner (`P5`):**
   - Chạy song song `B0` và `P5` trên cùng 1 file audio để trình diễn trước hội đồng/người xem: thấy rõ `B0` (chỉ đọc transcript) không phát hiện được lỗi nuốt âm/ngữ điệu phẳng, còn `P5` chỉ ra chính xác từng mốc thời gian và âm vị sai.
4. **Tab 4 — Benchmark & Evaluation Dashboard:**
   - Hiển thị bảng kết quả thực nghiệm (`B0 → P5`), ma trận nhầm lẫn, biểu đồ scatter điểm AI vs. Human, và biểu đồ công bằng đa L1 trên `L2-ARCTIC`.

---

## 6. Cấu trúc Thư mục Dự án Đề xuất (`d:\LLM_Demo_final\`)

```text
d:\LLM_Demo_final\
├── Project1_AI_Examiner_LLM_Baseline.pdf
├── Project2_Pronunciation_Plan.md
├── requirements.txt
├── .env.example                      # GROQ_API_KEY=...
├── configs/
│   └── config.yaml                   # Model IDs, thresholds, paths
├── data/
│   ├── raw/                          # speechocean762, l2_arctic, ielts_samples
│   ├── processed/                    # Extracted features & JSON reports cache
│   └── rag_kb/                       # IELTS Band Descriptors, Anchors, Functional Load
├── src/
│   ├── asr/
│   │   └── transcriber.py            # Groq Whisper / local faster-whisper + word timestamps
│   ├── acoustic/
│   │   ├── segmental.py              # Wav2Vec2-IPA + G2P + GOP + S/D/I alignment
│   │   ├── prosody.py                # Praat-Parselmouth + librosa (F0, stress, nPVI, pauses)
│   │   └── evidence_builder.py       # Hợp nhất thành Structured Phonetic-Acoustic JSON
│   ├── lora_scorer/
│   │   ├── dataset.py                # PyTorch Dataset cho speechocean762
│   │   ├── train_lora.py             # Fine-tune WavLM/HuBERT + PEFT LoRA (RTX 4060)
│   │   └── infer_lora.py             # Dự đoán multi-aspect score & calibration
│   ├── rag/
│   │   └── retriever.py              # ChromaDB/FAISS truy xuất Rubric + Anchor + Functional Load
│   ├── llm/
│   │   ├── groq_examiner.py          # Groq API client (B0, P1, P2, P3, P5) + JSON schema
│   │   └── prompts.py                # Rubric-aware prompts (L1-agnostic)
│   └── eval/
│       ├── metrics.py                # PCC, SRCC, MAE, QWK, MDD F1/PER, Grounding Rate
│       └── run_experiments.py        # Script chạy trọn bộ Ablation Matrix & xuất CSV/PNG
└── app/
    └── streamlit_app.py              # Ứng dụng Demo 4 Tab
```

---

## 7. Lộ trình Thực hiện Chi tiết (8 Tuần)

| Tuần | Mục tiêu | Công việc & Đầu ra (Deliverables) |
| :---: | :--- | :--- |
| **Tuần 1** | **Khởi tạo dự án từ đầu & Baseline `B0`** | Tạo khung dự án mới hoàn toàn, cài đặt môi trường Python/CUDA (RTX 4060), tích hợp **Groq API**, tải `speechocean762` & `L2-ARCTIC`, xây dựng mốc đối chứng `B0` (Text-Only) |
| **Tuần 2** | **Segmental Engine (IPA + GOP + MDD)** | Cài đặt `Wav2Vec2-IPA` + G2P + thuật toán so khớp S/D/I + GOP; đo F1/PER trên **6 nhóm L1 của `L2-ARCTIC`** |
| **Tuần 3** | **Prosody Engine & Evidence Builder** | Trích xuất $F_0$, intensity, stress, `nPVI`, pauses bằng `Praat-Parselmouth`; hoàn thiện JSON Acoustic-Phonetic Report và chạy thử `P1`, `P2` trên Groq |
| **Tuần 4** | **RAG Rubric & Anchor Bank** | Xây dựng kho tri thức L1-agnostic (IELTS Pronunciation Band 4–9, bảng Functional Load, anchor examples); chạy và đo cải thiện của `P3` |
| **Tuần 5** | **PEFT / LoRA Acoustic Scorer (RTX 4060)** | Huấn luyện `WavLM-base-plus` / `HuBERT-base` + **LoRA** đa khía cạnh trên `speechocean762` (`P4`), tích hợp hiệu chuẩn điểm vào Groq LLM (`P5`) |
| **Tuần 6** | **Toàn bộ Thực nghiệm & Phân tích Đa L1** | Chạy hoàn chỉnh bảng so sánh `B0 → P5`, kiểm thử độ ổn định (variance), kiểm chứng Evidence Grounding Rate và công bằng trên 6 nhóm L1 |
| **Tuần 7** | **Xây dựng Ứng dụng Demo Streamlit** | Hoàn thiện 4 Tab Demo (Live Examiner + IPA Heatmap + Prosody Plotly + So sánh `B0` vs. `P5` + Benchmark Dashboard) |
| **Tuần 8** | **Error Analysis & Báo cáo Tổng kết** | Phân tích trường hợp sai lệch, tinh chỉnh UI/UX, quay video demo và hoàn thiện báo cáo Project 2 |

---

## 8. Nguồn Tham khảo & Nghiên cứu Tương tự (2021–2026)

### A. LLM & Speech-LLM cho Đánh giá Phát âm (Trực tiếp nhất)

1. **Read to Hear: A Zero-Shot Pronunciation Assessment Using Textual Descriptions and LLMs (TextPA)** — Yu-Wen Chen, Melody Ma, Julia Hirschberg (Columbia University, 2025) — [arXiv:2509.14187](https://arxiv.org/abs/2509.14187)
   - *Liên hệ trực tiếp:* Cơ sở khoa học cho **Hybrid Acoustic-Phonetic Bridge (`P1–P3`)** — chuyển âm thanh sang mô tả IPA/âm vị có cấu trúc để LLM đánh giá và giải thích minh bạch.
2. **Pronunciation Assessment with Multi-modal Large Language Models** — Kaiqi Fu et al. (2024) — [arXiv:2407.09209](https://arxiv.org/abs/2407.09209)
   - *Liên hệ:* Kết nối Speech Encoder vào LLM đánh giá đa khía cạnh trên `speechocean762`.
3. **Exploring the Potential of Large Multimodal Models as Effective Alternatives for Pronunciation Assessment** — Ke Wang et al. (Microsoft, 2025) — [arXiv:2503.11229](https://arxiv.org/abs/2503.11229)
   - *Liên hệ:* Phương pháp benchmark chấm điểm đa mức độ (word/phoneme) và đánh giá chất lượng feedback bằng LLM-as-a-Judge.
4. **English Pronunciation Evaluation without Complex Joint Training: LoRA Fine-tuned Speech Multimodal LLM** — (2025) — [arXiv:2509.02915](https://arxiv.org/abs/2509.02915)
   - *Liên hệ:* Cơ sở cho hướng dùng **PEFT/LoRA** đạt PCC > 0.7 và PER < 0.15 trên `speechocean762` mà không cần huấn luyện kiến trúc phức tạp.
5. **Zero-Shot Speech LLMs for Multi-Aspect Evaluation of L2 Speech: Challenges and Opportunities** — Aditya Kamlesh Parikh et al. (Radboud University, SLaTE / 2026) — [arXiv:2601.16230](https://arxiv.org/abs/2601.16230)
   - *Liên hệ:* Chỉ ra hiện tượng *score overprediction* và hạn chế bắt lỗi mức phoneme của Speech-LLM zero-shot — luận điểm sắc bén giải thích vì sao cần **LoRA Calibration + Phonetic Bridge (`P5`)**.

### B. Kiến trúc APA Nền tảng, SSL & Bộ Dữ liệu Chuẩn

6. **Transformer-Based Multi-Aspect Multi-Granularity Non-Native English Speaker Pronunciation Assessment (GOPT)** — Yuan Gong et al. (MIT, 2022) — [arXiv:2205.03432](https://arxiv.org/abs/2205.03432) | Code: [YuanGongND/gopt](https://github.com/YuanGongND/gopt)
7. **Automatic Pronunciation Assessment using Self-Supervised Speech Representation Learning** — Eesung Kim et al. (2022) — [arXiv:2204.03863](https://arxiv.org/abs/2204.03863) *(Cơ sở trực tiếp cho mô-đun `WavLM/HuBERT + LoRA` trên RTX 4060)*
8. **speechocean762: An Open-Source Non-native English Speech Corpus For Pronunciation Assessment** — Junbo Zhang et al. (Interspeech 2021) — [arXiv:2104.01378](https://arxiv.org/abs/2104.01378) | Repo: [jimbozhang/speechocean762](https://github.com/jimbozhang/speechocean762)
9. **L2-ARCTIC: A Non-Native English Speech Corpus** — Guanlong Zhao et al. (Interspeech 2018) — [L2-ARCTIC Corpus](https://psi.engr.tamu.edu/l2-arctic-corpus/) *(6 nhóm L1 khác nhau, lý tưởng cho đánh giá L1-agnostic)*
10. **Speak & Improve Corpus 2025: an L2 English Speech Corpus for Language Assessment and Feedback** — Kate M. Knill et al. (Cambridge ALTA, 2024/2025) — [arXiv:2412.11986](https://arxiv.org/abs/2412.11986)

### C. Mã nguồn Mở & Stack Tham khảo

- **Tham khảo MDD + Wav2Vec2 + LLM:** [crazycloud/mispronunciation-detection-diagnosis-wav2vec2-and-llm](https://github.com/crazycloud/mispronunciation-detection-diagnosis-wav2vec2-and-llm)
- **Kaldi GOP Baseline cho speechocean762:** [kaldi-asr/kaldi (`egs/gop_speechocean762`)](https://github.com/kaldi-asr/kaldi/tree/master/egs/gop_speechocean762)
- **Groq API Docs & Models:** [console.groq.com/docs/models](https://console.groq.com/docs/models) (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `whisper-large-v3-turbo`)
- **Thư viện Python cốt lõi:** `groq`, `torch`, `transformers`, `peft`, `faster-whisper`, `praat-parselmouth`, `librosa`, `phonemizer` (`espeak-ng`), `g2p_en`, `chromadb` / `faiss-cpu`, `sentence-transformers`, `scipy`, `scikit-learn`, `streamlit`, `plotly`.
