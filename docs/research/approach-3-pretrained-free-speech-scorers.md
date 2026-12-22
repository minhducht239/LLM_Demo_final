# Hướng nghiên cứu 3: Chấm điểm phát âm nói tự do bằng các Checkpoint công khai (`OpenPA`, `SSL fine-tuning`, `OpenPronounce`, `IELTS Speaking Scorer`)

- **Ngày lập:** 22/12/2026
- **Tài liệu nguồn:** [pretrained-pronunciation-free-speech.md](pretrained-pronunciation-free-speech.md) · [pronunciation-research-report.md](pronunciation-research-report.md)
- **Tài liệu song hành:** [Hướng 1: `l2_arctic_ctc` + GOP Calibrator](approach-1-ctc-gop-word-calibrator.md) · [Hướng 2: `KoelLabs/xlsr-english-01`](approach-2-koellabs-xlsr-english-01.md)
- **Mục tiêu:** Thay thế 4 ngưỡng tĩnh viết tay (`mean_phone_edit_ratio`) trong [src/pronunciation.py](../../src/pronunciation.py) bằng **bộ chấm điểm phát âm đa khía cạnh có sẵn (*Accuracy, Prosody, Fluency, Total*)** cho bài nói tự do, đồng thời thiết lập ma trận so sánh khoa học giữa nhóm **không dùng ASR (Audio-Only)** và nhóm **có ASR / Cross-Attention** trên cùng dữ liệu thực nghiệm.

---

## 1. Vị trí của Hướng 3 trong bức tranh kiến trúc tổng thể

Hai hướng trước giải quyết bài toán **tìm lỗi & chẩn đoán mức từ/âm vị** (trả lời câu hỏi *"sai ở từ nào, âm nào, giây thứ mấy"*):
- **Hướng 1:** `l2_arctic_ctc` (epoch 9) + hậu xử lý GOP Margin / Calibrator mức từ.
- **Hướng 2:** `KoelLabs/xlsr-english-01` (Speech2IPA 79 ký hiệu đa miền — đã tích hợp vào `SegmentalAnalyzer`).

**Hướng 3** bổ sung mảnh ghép còn thiếu ở **tầng chấm điểm tổng & đa khía cạnh** (trả lời câu hỏi *"mức phát âm tổng thể và ngữ điệu/độ chính xác ở đâu"*):
- Khắc phục nhược điểm của `mean_phone_edit_ratio` (chỉ đo âm vị rời rạc, bỏ qua Prosody & Fluency).
- Không phải tự huấn luyện lại từ đầu một mô hình chấm điểm phức tạp (tận dụng các checkpoint học sâu công khai đã đạt PCC `0,68–0,79` trên benchmark quốc tế).

---

## 2. Đánh giá khả thi kỹ thuật & Lọc ưu tiên cho môi trường hiện tại (Windows Python 3.10 + RTX 4060 / Kaggle)

| Checkpoint công khai | Cơ chế & Đầu vào | Đầu ra & Benchmark gốc | Tương thích môi trường hiện tại | Độ ưu tiên |
| :--- | :--- | :--- | :--- | :---: |
| **`OpenPA`** ([`fuann/openpa`](https://huggingface.co/fuann/openpa), [`Fuann/open-apa`](https://github.com/Fuann/open-apa)) | **Whisper cross-attention**, **alignment-free**; hỗ trợ cả *reference-free* (tự ASR) lẫn *reference-text*; cụm audio $\le 30\text{s}$. | Điểm cấp **từ** & cấp **câu** (`overall, accuracy, fluency, prosody`, 0–10). Trên 50 clip **nói tự phát thật** MultiPA: **Prosody PCC = `0,644`** (vượt MultiPA `0,473`). | **Rất tốt** — PyTorch + `transformers` chạy được ngay trên RTX 4060 / Kaggle; giấy phép nghiên cứu phi thương mại. | **Ưu tiên 1 (Chính)** |
| **`SSL fine-tuning`** ([`haeylee/ssl_ft_pron`](https://huggingface.co/haeylee/ssl_ft_pron), [`hy310/ssl_finetuning`](https://github.com/hy310/ssl_finetuning)) | **Pure Audio-Only** (waveform thẳng vào Wav2Vec2-large / HuBERT / WavLM + head `[4, 1024]`) — **không cần ASR hay alignment**. | 4 điểm cấp câu: **`accuracy, fluency, prosody, total`** (0–10). Trên SpeechOcean762: PCC = **`0,691 / 0,794 / 0,786 / 0,728`**. | **Tốt nhất** — chỉ cần `torch` + `transformers` + `safetensors`, chạy **100% trong `.venv` Python 3.10 Windows** không cần cài thêm thư viện ngoài! | **Ưu tiên 1 (Baseline Audio-Only)** |
| **`HiPPO`** ([`bicheng1225/HIPPO`](https://github.com/bicheng1225/HIPPO), `Fuann/open-apa/egs/hippo`) | Mô hình phân cấp + ordinal regularization trên transcript ASR. | SpeechOcean762 (ASR transcript): `accuracy PCC = 0,733`, `prosody PCC = 0,797`. | Tốt trên Linux/Kaggle GPU (dùng chung khung `Fuann/open-apa` với OpenPA). | **Ưu tiên 2 (Đối chứng Kaggle)** |
| **`OpenPronounce`** ([`OpenPronounce`](https://github.com/OpenPronounce/OpenPronounce)) | Dual-path Wav2Vec2 + FastDTW + `free_scorer_en.json`; tự chia đoạn 12s, có cờ `reliable` & timestamp. | 4 điểm + lỗi mức từ/âm vị (`PCC overall = 0,684` trên SpeechOcean762 chế độ bỏ transcript). | **Cần Python 3.12+ & `espeak-ng`** (khác `.venv` Python 3.10 hiện tại → chạy trên Kaggle/Docker hoặc venv 3.12 riêng). | **Ưu tiên 2 (Tham khảo chia đoạn dài)** |
| **`IELTS Speaking Scorer v0.2.0`** ([`saugataroy/ielts-speaking-scorer`](https://huggingface.co/saugataroy/ielts-speaking-scorer)) | `EmbeddingGemma + LoRA` + `Qwen3.5-0.8B` + `pr_head`; chia đoạn 20s, hỗ trợ nhiều lượt trả lời. | Điểm 4 tiêu chí IELTS (1–9), trong đó có `Pronunciation`. | **Cần Python 3.12+ & `torchcodec`**; nhãn Pronunciation sinh bằng *weak supervision* (chưa có kiểm định nhãn Pronunciation độc lập). | **Ưu tiên 3 (Tham khảo gộp nhiều lượt)** |
| **`MultiPA`** ([`yuwchen/MultiPA`](https://github.com/yuwchen/MultiPA)) | Whisper + Fairseq SSL open-response. | SpeechOcean762 open-response `total PCC = 0,730`; bị `OpenPA` vượt trên 50 clip hội thoại thật. | **Vướng `fairseq`** (khó cài trên Windows). | **Không triển khai** (chỉ trích dẫn trong tổng quan) |

---

## 3. Kế hoạch Nghiên cứu & Thực nghiệm (4 Giai đoạn)

### Giai đoạn 1 — Kiểm thử nhanh Baseline Audio-Only (`haeylee/ssl_ft_pron`) trong `.venv` (~30 phút)
1. Viết bộ nạp gọn (`src/eval/eval_ssl_ft_pron.py`) tải `01_wav2vec2-large/model.safetensors` (và/hoặc biến thể `WavLM` trong cùng kho `haeylee/ssl_ft_pron`) chỉ bằng `torch` + `transformers` + `safetensors`.
2. Đánh giá trực tiếp trên **cùng 250 clip (và full 2.500 clip) test `SpeechOcean762`** để lập bảng so sánh công bằng với **Notebook 4** (tự train):
   - Notebook 4 `Frozen WavLM` (`MAE = 0,8554`, `RMSE = 1,1850`)
   - Notebook 4 `WavLM + LoRA` 5 epoch (`MAE = 0,9130`, `RMSE = 1,3236`)
   - `haeylee/ssl_ft_pron` (`accuracy, fluency, prosody, total` — báo cáo đủ `PCC, SRCC, MAE, RMSE, QWK, Bias, SCR`, tách nhóm người lớn `age >= 18`).
3. *Ý nghĩa khoa học:* Thiết lập **mốc trần thuần âm thanh (Audio-Only)** không qua ASR — giúp đo chính xác tác động của lỗi ASR và forced alignment khi so với các mô hình có ASR.

### Giai đoạn 2 — Tích hợp & Đánh giá `OpenPA` (`fuann/openpa`) trên bài nói tự do
1. Tải adapter `fuann/openpa` và kiểm tra recipe `Fuann/open-apa/egs/openpa` (chạy trên RTX 4060 hoặc Kaggle GPU).
2. Thiết kế chiến lược **chia cụm giữ ngữ cảnh** cho bản thu dài $> 30\text{s}$ (như IELTS Part 1 dài hoặc Part 2 60–120s):
   - Chia tại **ranh giới khoảng lặng ($\ge 0{,}25\text{s}$)** từ VAD/Whisper sao cho mỗi cụm $\le 25\text{–}30\text{s}$, tránh cắt ngang giữa từ/mệnh đề.
   - Tổng hợp điểm đa cụm bằng **trung bình có trọng số theo thời lượng tiếng nói hữu hiệu** (loại bỏ khoảng lặng).
3. **Thí nghiệm A/B cốt lõi (chứng minh ảnh hưởng của ASR):**
   - So sánh `OpenPA` chế độ **`--reference-text` (transcript thủ công)** vs. **`--asr-model` (Whisper tự nhận diện)** trên cùng tập con S&I (hoặc SpeechOcean762) để đo:
     - `WER` của ASR trên giọng L2;
     - Độ lệch điểm (`MAE_shift`, `PCC`) giữa 2 chế độ;
     - Độ tương quan giữa điểm `overall / accuracy / prosody` của `OpenPA` với **điểm nói tổng hợp CEFR của S&I** (ghi rõ đây là kiểm định tương quan với điểm *holistic*, không ngộ nhận là nhãn Pronunciation thuần).

### Giai đoạn 3 — Kiến trúc Hợp nhất Đề xuất (Kết hợp Hướng 2 + Hướng 3 cho Demo Local)

```mermaid
flowchart TD
    A["Audio nói tự do (1 clip hoặc nhiều lượt Part 1)"] --> B["Chuẩn hóa FFmpeg 16kHz + Cổng chất lượng tín hiệu"]
    B --> C["Nhánh Chấm điểm Đa khía cạnh (Hướng 3)\nOpenPA (<=30s chunks) hoặc SSL Audio-Only\n→ Accuracy, Prosody, Fluency, Total (0–10)"]
    B --> D["Nhánh Bằng chứng Từ & Âm vị (Hướng 2)\nWhisper + KoelLabs/xlsr-english-01 + UK/Allophone + GOP Margin\n→ Lỗi âm vị / Từ nên nghe lại kèm mốc thời gian"]
    B --> E["Nhánh Siêu đoạn tính Trực quan\nPraat → F0 Contour, Monotone, Pauses, nPVI"]

    C --> F["Cổng Selective Prediction + Hồ sơ Phát âm Hợp nhất\n(Hiển thị điểm gốc 0–10 + Mức tham chiếu CEFR kèm phạm vi áp dụng)"]
    D --> F
    E --> F
    F --> G["Ollama Local (qwen2.5:7b-instruct — JSON Schema)\nSinh nhận xét & bài tập luyện tiếng Việt có căn cứ"]
```

**Vì sao kiến trúc ghép Hướng 2 + Hướng 3 này vượt trội hơn hẳn từng nhánh đứng riêng?**
- **`OpenPA` / `SSL fine-tuning`** giải quyết điểm yếu chí mạng của `src/pronunciation.py` hiện tại: thay 4 ngưỡng đoán tay chỉ dựa vào `phone_edit_ratio` bằng **điểm định lượng đa khía cạnh (`Accuracy, Prosody, Fluency, Total`)** đã được kiểm chứng trên hàng nghìn mẫu chuyên gia.
- **`KoelLabs/xlsr-english-01` + `Praat`** giải quyết điểm yếu chí mạng của mô hình học sâu hộp đen (`SSL` / `WavLM`): cung cấp **bằng chứng giải thích cụ thể ở từng từ, từng âm vị IPA, mốc nghe lại và biểu đồ ngữ điệu $F_0$** cho **Ollama** viết nhận xét tiếng Việt chống ảo giác.
- **Giữ nguyên tính trung thực khoa học:** Trong giao diện Demo và báo cáo, hiển thị **điểm gốc của từng mô hình (0–10)** cùng **mức tham chiếu CEFR** và nêu rõ giới hạn hiệu chỉnh khi chưa có tập nhãn IELTS Pronunciation độc lập từ 2 giám khảo.

### Giai đoạn 4 — Đối chứng mở rộng & Lộ trình Hiệu chỉnh (Nếu còn thời gian / Future Work)
- Nếu chạy trên môi trường Kaggle Linux (Python 3.12), chạy thêm đối chứng **`OpenPronounce`** (so sánh cách chia đoạn 12s & cờ `reliable`) và **`IELTS Speaking Scorer v0.2.0`** (so sánh cách gộp nhiều lượt trả lời thành Band 1–9).
- Khi có tập mẫu nói tự do có **2 giám khảo chấm độc lập Pronunciation** (chia tách người nói), dùng điểm đa khía cạnh từ `OpenPA` + `SSL` + đặc trưng `KoelLabs/Praat` làm đầu vào cho lớp hiệu chỉnh (Linear / Isotonic / Ordinal Regression) để ánh xạ chuẩn sang **IELTS Pronunciation Band (4.0–9.0)** hoặc **CEFR (A2–C1)** và báo cáo `MAE theo band`, `QWK`, `SRCC` so với **IAA**.

---

## 4. Ma trận So sánh Thực nghiệm Tổng hợp (Dùng trực tiếp cho Phần 3 & 4 Báo cáo)

| Tuyến thực nghiệm | Mô hình / Nhánh | Miền dữ liệu đánh giá | Chỉ số chính | Mục đích trả lời |
| :--- | :--- | :--- | :--- | :--- |
| **Tuyến 1 — Chấm điểm câu đọc (APA)** | Notebook 4 (`Frozen` vs `LoRA`) vs. **`haeylee/ssl_ft_pron`** vs. **`OpenPA`** | `SpeechOcean762` (tách người nói, tách `age >= 18`) | `PCC, SRCC, MAE, RMSE, QWK, SCR` | Đo khoảng cách giữa mô hình tự train nhẹ (LoRA 5 ep) với checkpoint SSL/OpenPA công khai. |
| **Tuyến 2 — Bắt lỗi mức từ nói tự do (MDD)** | `l2_arctic_ctc` (epoch 9) vs. **`KoelLabs/xlsr-english-01`** (+ Tầng 1A GOP Margin) | `Speak & Improve` (`100 clip seed=42`, 100% unseen) + 36 WAV audit | `AP (PR-AUC), Precision, Recall, FP, Recall@Top3` | Đo hiệu quả dữ liệu đa miền (`Buckeye + multi-L2`) và hậu xử lý GOP trong giảm `FP`. |
| **Tuyến 3 — Chấm điểm nói tự do & Ảnh hưởng ASR** | `si_baseline` (Ridge) vs. **`SSL Audio-Only`** vs. **`OpenPA` (Manual vs. Whisper ASR)** | `Speak & Improve` Part 1 (chia theo bài nộp) | `PCC, SRCC, MAE, WER, Score Shift` | Đo tác động của ASR khi chấm nói tự do và mức tương quan với điểm tổng hợp S&I. |
| **Tuyến 4 — Hệ thống Demo & LLM Grounding** | Pipeline hợp nhất (`OpenPA/SSL` + `KoelLabs` + `Praat` + `Ollama`) | Kiểm thử đơn vị + clip thực tế | `Coverage, Evidence F1, Atomic Faithfulness, Latency` | Chứng minh khả năng chống ảo giác và tính thực tiễn của hệ thống cục bộ. |
