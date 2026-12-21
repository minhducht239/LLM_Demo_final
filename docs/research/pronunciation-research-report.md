# Báo cáo Nghiên cứu & Đối chiếu Kiến trúc: Hệ thống Đánh giá Phát âm (Pronunciation Assessment) cho Nói Tự do

- **Ngày lập / Cập nhật:** 21/12/2026 (đã chốt định hướng phát triển theo commit `488b675`)
- **Định hướng đã chốt:** **Local-first · CEFR Phonological Control (A2–C1) · Bằng chứng âm học tách biệt LLM local (Ollama) · Đánh giá chọn lọc (Selective Prediction)**. Các thành phần Cloud/Groq và kế hoạch IELTS 4-tab cũ (`Project2_Pronunciation_Plan.md`, `notebooks/01–03`) giữ vai trò tài liệu tham khảo / đối chứng tùy chọn.
- **Quyết định kiến trúc liên quan:** [ADR-0001](../adr/0001-acoustic-evidence-for-pronunciation.md) · [ADR-0002](../adr/0002-local-pronunciation-evolution.md) · [Thuật ngữ dự án](../../GLOSSARY.md) · [Giải thích thuật ngữ (Mục 8)](#8-giải-thích-thuật-ngữ-chuyên-môn-trong-kế-hoạch) · [Công thức toán học chi tiết (Mục 9)](#9-hệ-thống-công-thức-chi-tiết-các-chỉ-số-đánh-giá-phục-vụ-viết-báo-cáo)
- **Phạm vi đối chiếu:** Khuyến nghị nghiên cứu trong [chat.md](../../chat.md) đối chiếu với hiện trạng mã nguồn, thực nghiệm, bộ chỉ số đánh giá ([src/eval/metrics.py](../../src/eval/metrics.py)) và tài liệu dự án tại commit `488b675`.

---

## 1. Tóm tắt Điều hành (Executive Summary)

Sau khi đối chiếu toàn diện giữa khung phân tích chuyên sâu trong [chat.md](../../chat.md) và toàn bộ mã nguồn dự án đến commit `488b675`, báo cáo rút ra 3 nhận định cốt lõi:

1. **Chốt hướng đi duy nhất theo commit `488b675` (xử lý tình trạng song song 2 luồng):**
   - **Luồng phát triển chính (từ commit `488b675`):** Chạy **100% local** (`faster-whisper` + `Wav2Vec2-IPA` + `Praat` + `Ollama qwen2.5:7b-instruct`), xuất **mức phát âm tham chiếu CEFR A2–C1** cho **clip / phiên nói tự do** (tương tự IELTS Speaking Part 1), tách bạch bằng chứng âm học khỏi lời giải thích tiếng Việt, kèm cổng kiểm soát đủ bằng chứng (`level = None` khi thiếu dữ liệu) và mục **Từ nên nghe lại**. Đi kèm 2 thực nghiệm độc lập, minh bạch giới hạn: `src/eval/si_baseline.py` (điểm nói tổng hợp *holistic* S&I) và `notebooks/04_pytorch_wavlm_pronunciation.ipynb` (benchmark câu đọc SpeechOcean762).
   - **Luồng kế hoạch ban đầu (commit `2ed4b36`, `6144d30` — lưu trữ tham khảo):** Thiết kế Cloud Groq API + IELTS Band 0–9 + RAG + Mock 4-tab ([Project2_Pronunciation_Plan.md](../../Project2_Pronunciation_Plan.md), [notebooks/01–03](../../notebooks/README.md)). Không tiếp tục mở rộng song song để tránh phân mảnh; chỉ tái sử dụng có chọn lọc phần tri thức *Functional Load* ([ielts_pronunciation_rubric.json](../../data/rag_kb/ielts_pronunciation_rubric.json)) và khung metric ([src/eval/metrics.py](../../src/eval/metrics.py)).

2. **Những quyết định đã đi đúng hướng khoa học ở commit `488b675`:**
   - Nhận thức minh bạch rằng **Speak & Improve (S&I) chỉ có điểm holistic**, không ngộ nhận mô hình dự đoán điểm S&I là mô hình chấm riêng Pronunciation ([docs/wiki/pronunciation-demo-2026-12-20.md](../wiki/pronunciation-demo-2026-12-20.md)).
   - Tách bạch rõ vai trò giữa **tầng bằng chứng âm học** và **tầng diễn giải LLM** ([docs/adr/0001-acoustic-evidence-for-pronunciation.md](../adr/0001-acoustic-evidence-for-pronunciation.md)), tránh hiện tượng LLM tự bịa lỗi phát âm (*hallucination*).
   - Áp dụng **cổng kiểm soát đủ bằng chứng** (không ép gán mức khi clip ngắn, nhiễu hoặc độ phủ từ thấp) và tránh bẫy đánh đồng tốc độ nói chậm hay giọng vùng miền (accent) với lỗi phát âm.
   - Tuân thủ chia tập **tách người nói / tách bài nộp** (*speaker/submission-disjoint*) trong cả `si_baseline.py` và `notebooks/04`.

3. **7 khoảng trống trọng yếu cần giải quyết ở giai đoạn cải tiến:**
   - **Thiếu 4/5 trụ cột Pronunciation khi chấm điểm:** `PronunciationAssessor` chỉ chấm theo lỗi đoạn tính (`phone_edit_ratio`), bỏ qua hoàn toàn trọng âm từ (*word stress*), nhịp điệu (*rhythm/chunking*), ngữ điệu (*intonation*) và độ dễ hiểu theo từ nội dung (*content-word intelligibility*).
   - **Bộ phát hiện lỗi cục bộ bị "mù" với lỗi đặc trưng của người Việt (Recall ≈ 0):** `_fit_pronunciation()` chặn hoàn toàn lỗi **lược âm (deletion)**, **chèn âm (insertion)**, nguyên âm và từ đa biến thể — khiến **100% lỗi bỏ âm cuối và rút gọn cụm phụ âm** không thể được chẩn đoán; thực nghiệm trên 22 clip thật (có 50 lỗi từ vựng S&I) trả về **0 lỗi vượt ngưỡng**.
   - **ASR chuẩn hóa lỗi nói tự do & từ điển đơn giọng:** Whisper có xu hướng tự "sửa" từ nói sai thành từ đúng ngữ cảnh; từ điển hiện chỉ dùng `cmudict` (Anh-Mỹ), thiếu biến thể Anh-Anh (UK) và dạng yếu (*weak forms*) của từ chức năng.
   - **Proxy GOP phụ thuộc chặt vào cắt đoạn của Whisper:** Chưa áp dụng cơ chế căn chỉnh không cần phân đoạn trước như **GOP-SF** (*Segmentation-Free GOP*, arXiv:2507.16838).
   - **Chấm từng clip đơn lẻ thay vì gộp theo thí sinh:** Một câu trả lời Part 1 quá ngắn để đại diện năng lực phát âm; luồng live chưa có cơ chế gom nhiều lượt nói của cùng một thí sinh trước khi ra điểm tổng.
   - **Chưa có mô hình hồi quy Bậc 1 (GOP + Prosody) hay Bậc 2 (GOPT):** Mới chỉ có ngưỡng cắt cứng bằng tay `[0.10, 0.23, 0.38, 1.0]` trong `configs/config.yaml` và công thức ánh xạ tuyến tính giả định `3.0 + 0.6 * score` trong `infer_lora.py`.
   - **Thiếu tập dữ liệu hiệu chỉnh & kiểm chứng của người Việt (Part 1):** Chưa có tập mẫu nói tự do do 2 giáo viên chấm riêng Pronunciation để hiệu chỉnh thang điểm (calibration) và đo mốc trần đồng thuận giữa người chấm (*Inter-Rater Agreement — IAA*).

---

## 2. Tổng quan Nghiên cứu & Thực tế Dữ liệu (Literature & Data Audit)

### 2.1. Thẩm định các nghiên cứu & bộ dữ liệu được nêu trong `chat.md`

| Nguồn / Nghiên cứu | Bản chất & Đóng góp chính | Giới hạn cốt lõi cần lưu ý | Trạng thái trong Repo hiện tại |
| :--- | :--- | :--- | :--- |
| **Zhou & Yu (CISAI 2025)** | Kiến trúc đa nhiệm 3 nhánh (Phát âm, Trôi chảy, Ngữ điệu) dùng CNN-LSTM + Transformer song song, fusion trọng số phát âm 0.3–0.5; báo cáo 92.3% và Pearson 0.87. | **Không thể tái lập & không dùng làm mốc so sánh:** thiếu loss, optimizer, LR, batch size, epoch, công cụ căn phoneme, thang điểm, cách gộp 5 rater, IAA; báo cáo độ trễ mâu thuẫn (<200ms, <150ms, 180ms). | Đúng định hướng: repo **không** sao chép hay dùng con số của bài này làm benchmark. |
| **Speak & Improve (S&I) Corpus** (Knill et al., 2024/2025) | Dữ liệu **nói tự do** sát cấu trúc IELTS/CEFR. Kiểm kê local xác nhận **1.400 clip Train Part 1** khớp audio–transcript; có 392 nhãn lỗi mức từ trong 279 clip. | **Không có điểm Pronunciation riêng** (chỉ có điểm nói tổng hợp *holistic*). Nhãn lỗi phát âm mức từ chỉ đánh lỗi từ vựng, yêu cầu bỏ qua accent. | Đã chạy thực nghiệm phụ `si_baseline.py` (292 train / 73 val submission, MAE 0.457, RMSE 0.545) và ghi rõ giới hạn target holistic. |
| **LearnerVoice** | Fine-tune Whisper cho ASR người học L2. | **Chỉ là bài toán ASR**, không cung cấp điểm chấm phát âm. | Chưa sử dụng (nhưng gợi ý hướng cải tiến ASR cho L2 giữ lỗi nói). |
| **SpeechOcean762** (Zhang et al., 2021) | 5.000 câu đọc (2.500 train / 2.500 test), 5 chuyên gia chấm 3 cấp: **Phoneme, Word, Utterance** (Accuracy, Fluency, Prosody, Completeness, Total). | **Lệch miền & lệch L1 nghiêm trọng:** 100% **read speech** của 250 người nói **tiếng Trung (có cả trẻ em)**. Trần tương quan mức phoneme trên chính bộ này chỉ khoảng **0.59–0.70**. | Có [notebooks/01](../../notebooks/01_train_eval_lora_speechocean762.ipynb) và [notebooks/04](../../notebooks/04_pytorch_wavlm_pronunciation.ipynb), chưa có kết quả benchmark chính thức lưu trong repo và chưa xử lý domain shift. |
| **L2-ARCTIC** (Zhao et al., 2018) | 24 người nói thuộc **6 nhóm L1** (trong đó có **tiếng Việt**) với nhãn lỗi âm vị S/D/I thủ công. | Vẫn là **read speech** (đọc câu cho sẵn), không có nhãn band điểm IELTS/CEFR tổng thể. | Có [notebooks/02](../../notebooks/02_extract_acoustic_and_mdd_l2arctic.ipynb) để đánh giá MDD đa L1, chưa chạy chốt kết quả. |

### 2.2. Các nghiên cứu nền tảng cần tích hợp cho bài toán Nói Tự do (Unscripted APA)

1. **GOPT — Gong et al. (MIT, 2022, arXiv:2205.03432):** Transformer đa tác vụ học đồng thời điểm mức phoneme, word và utterance từ đặc trưng GOP. Là chuẩn mực cho **Bậc 2** khi cần cả điểm tổng lẫn chẩn đoán chi tiết.
2. **GOP-SF — Cao et al. (*IEEE TASLPRO*, 2025, arXiv:2507.16838; repo `frank613/CTC-based-GOP`):** Tính *Segmentation-Free Goodness of Pronunciation* trực tiếp trên mô hình CTC bằng cách tổng hợp mọi đường căn chỉnh khả dĩ thay vì phụ thuộc vào bước cắt ranh giới phoneme (forced alignment) dễ sai lệch; có chuẩn hóa xử lý đặc tính "đỉnh nhọn" (*peakiness*) của CTC.
3. **HiPPO (2025, arXiv:2512.04964):** Mô hình đánh giá phát âm phân cấp (*hierarchical*) thiết kế riêng cho **lời nói tự do không có kịch bản** (*unscripted speech*), dùng *Contrastive Ordinal Regularizer* (tận dụng bản chất thứ tự của điểm số) và *Curriculum Learning*.
4. **TextPA (Chen et al., 2025, arXiv:2509.14187) & Parikh et al. (SLaTE/2026, arXiv:2601.16230):** Khẳng định mô hình cầu nối *Acoustic-Phonetic Evidence → LLM* giải quyết điểm yếu chấm quá tay (*score overprediction*) và bắt lỗi mức phoneme kém của các Speech-LLM zero-shot.

---

## 3. Đối chiếu Chi tiết: Khuyến nghị `chat.md` vs. Hiện trạng Codebase

### 3.1. Trục 1 — 5 Thành phần cấu thành "Điểm phát âm" (Pronunciation Construct)

Theo `chat.md`, GOP chỉ đo âm đơn lẻ; tiêu chí Pronunciation (IELTS / CEFR Phonological Control) bắt buộc phải bao phủ 5 thành phần:

| Thành phần | Cách đo chuẩn (`chat.md`) | Hiện trạng trong Repo (`commit 488b675`) | Mức độ đáp ứng | Khoảng trống & Vấn đề kỹ thuật cụ thể |
| :--- | :--- | :--- | :---: | :--- |
| **1. Phụ âm, nguyên âm (Segmental)** | GOP, tỷ lệ thay/xóa/chèn âm (S/D/I) | [src/acoustic/segmental.py](../../src/acoustic/segmental.py): dùng `wav2vec2-lv-60-espeak-cv-ft` + `cmudict` + Levenshtein (`phone_edit_ratio`) + log-posterior tại đỉnh CTC. | **Trung bình (Có lỗi thiết kế)** | `_fit_pronunciation()` (dòng 126–144) yêu cầu `len(variants) == 1`, `len(spoken) >= 3`, `len(expected) == len(spoken)` và chỉ 1 phụ âm sai → **loại bỏ hoàn toàn deletion, insertion, lỗi nguyên âm và từ đa biến thể**. Thực tế trên 22 clip S&I cho **0 lỗi được báo**. |
| **2. Trọng âm từ (Word Stress)** | Độ dài, $F_0$, cường độ (intensity) của âm tiết mang trọng âm so với từ điển | **Chưa cài đặt.** | **0% (Thiếu hoàn toàn)** | `cmudict` vốn có sẵn nhãn trọng âm `0/1/2` cho từng nguyên âm, nhưng dòng 120 của `segmental.py` đang gọi `phone.rstrip("012")` làm **mất toàn bộ thông tin trọng âm từ** ngay từ đầu. |
| **3. Nhịp & chia cụm (Rhythm & Chunking)** | nPVI (âm tiết/nguyên âm), vị trí ngắt nghỉ theo cụm nghĩa | [src/acoustic/prosody.py](../../src/acoustic/prosody.py): có `compute_npvi()`, `pause_count`, `avg_pause_sec`. | **Yếu (Chưa đúng chuẩn & chưa nối vào scorer)** | (1) `compute_npvi(word_durations)` đang tính trên **độ dài từ** thay vì **độ dài nguyên âm / âm tiết** theo Grabe & Low (2002); (2) `articulation_rate_sps` ước lượng cứng `len(words) * 1.5 / speaking_time_sec`; (3) chưa xét vị trí ngắt nghỉ có đúng ranh giới cụm hay không; (4) `pronunciation.py` **không sử dụng `report.prosody`** khi ước lượng mức phát âm. |
| **4. Ngữ điệu (Intonation)** | Biên độ và **hướng biến thiên $F_0$** (rising/falling contour) | [src/acoustic/prosody.py](../../src/acoustic/prosody.py): trích xuất `f0_mean_hz`, `f0_std_st`, `f0_range_st`, `is_monotone` bằng Praat. | **Yếu (Mới đo biên độ, chưa nối vào live)** | Mới đo độ phân tán $F_0$ toàn clip (`std`, `95th–5th percentile`), chưa đo **hướng ngữ điệu** ở cuối mệnh đề/câu hỏi; không được dùng trong `PronunciationAssessor` và không hiển thị ở tab Live của `streamlit_app.py`. |
| **5. Độ dễ hiểu (Intelligibility)** | Mức độ ASR nhận đúng **từ nội dung (content words)** | [src/pronunciation.py](../../src/pronunciation.py): kiểm tra `avg_asr_confidence >= 0.65` và `coverage >= 0.50`. | **Yếu (Chỉ làm quality gate)** | Mới dùng như bộ lọc loại clip kém chất lượng; chưa tách độ tin cậy trên **từ nội dung** vs **từ chức năng**, và chưa áp trọng số **Functional Load** trong luồng local (tất cả mọi sai khác âm vị bị tính đồng hạng trong `phone_edit_ratio`). |

---

### 3.2. Trục 2 — Lộ trình Mô hình 3 Bậc

| Bậc (`chat.md`) | Mô hình đề xuất | Hiện trạng trong Repo | Đánh giá & Nhận xét |
| :--- | :--- | :--- | :--- |
| **Bậc 1** *(Làm trước, dễ giải thích, ít dữ liệu)* | **GOP + đặc trưng 5 thành phần → Ridge / Gradient Boosting** | - `src/pronunciation.py`: dùng **ngưỡng cắt viết tay** (`[0.10, 0.23, 0.38, 1.0]`) trên `mean_edit_ratio`, không có học máy.<br>- `src/eval/si_baseline.py`: dùng Ridge trên **50 đặc trưng phổ thô** (`log_duration`, `near_silence`, quantile của `log_rms, ZCR, centroid, flux, 12 MFCC`) để dự đoán **holistic S&I**, không phải Pronunciation. | **Chưa có mô hình Bậc 1 đúng nghĩa cho Pronunciation.** Cần xây pipeline hợp nhất đặc trưng GOP + Prosody + Intelligibility rồi mới đưa vào Ridge/GBDT. |
| **Bậc 2** *(Cần điểm đa cấp)* | **GOPT** (Transformer trên đặc trưng GOP, học đa nhiệm phoneme/word/utterance) | Chỉ được nhắc trong mục tài liệu tham khảo của `Project2_Pronunciation_Plan.md`. | **Chưa triển khai.** Nên xem xét sau khi hoàn thiện Bậc 1 nếu cần điểm định lượng ở cả 3 cấp độ. |
| **Bậc 3** *(Khi đủ dữ liệu giáo viên chấm)* | **Fine-tune Wav2Vec2 / WavLM ra thẳng điểm** | - `notebooks/04_pytorch_wavlm_pronunciation.ipynb`: cài đặt chuẩn chỉnh (so sánh Frozen WavLM vs. WavLM+LoRA `r=8`, `SmoothL1Loss`, masked mean pooling, speaker-disjoint) trên SpeechOcean762 (utterance accuracy 0–10).<br>- `src/lora_scorer/train_lora.py`: mới là skeleton 44 dòng.<br>- `notebooks/01`: cấu hình multi-aspect 5 chiều trên Colab/Kaggle. | **Có nền tảng code tốt nhưng chưa có kết quả benchmark thực tế** và còn khoảng cách miền lớn từ read-speech (TQ) sang spontaneous Part 1 (VN). |
| **Phoneme Recognizer & Unscripted Model** | Thử `facebook/wav2vec2-xlsr-53-espeak-cv-ft`; tham khảo **HiPPO** | Đang cố định `facebook/wav2vec2-lv-60-espeak-cv-ft` trong `configs/config.yaml` và `segmental.py`. | `lv-60` pretrain thuần tiếng Anh nên dễ kém linh hoạt trước âm chuyển di từ L1 (như tiếng Việt) so với `xlsr-53` (pretrain đa ngôn ngữ 53 thứ tiếng). Cần chạy thực nghiệm A/B trực tiếp giữa 2 checkpoint này. |

---

### 3.3. Trục 3 — Quy trình Chấm 5 Bước cho Nói Tự do (Unscripted Part 1)

| Bước quy trình (`chat.md`) | Thực tế trong Repo hiện tại | Rủi ro / Hạn chế phát hiện |
| :--- | :--- | :--- |
| **1. ASR giữ nguyên ấp úng & lỗi (không tự "sửa" từ)** | `LocalAudioTranscriber` dùng `faster-whisper` (`base`, `vad_filter=True`, `temperature=0.0`); `AudioTranscriber` dùng Groq `whisper-large-v3-turbo`. | Whisper vốn được train để xuất văn bản sạch, có xu hướng **tự sửa từ nói sai** hoặc **loại bỏ disfluency** (`uh, um`, lặp từ). Ngoài ra, `segmental.py` lọc bỏ mọi từ có `asr_confidence < 0.80` — chính những từ bị phát âm sai nặng nhất thường có `asr_confidence` thấp và vô tình bị **bỏ qua khỏi phân tích**! |
| **2. Tạo phoneme chuẩn chấp nhận UK, US và dạng yếu** | `segmental.py` dùng duy nhất `cmudict` (Anh-Mỹ) + bảng `_ALLOPHONES` rất hẹp (`ɾ` ↔ `t/d`, `ʔ` ↔ `t`). | Người nói theo giọng Anh-Anh (UK: không phát âm `/r/` cuối, nguyên âm `/ɒ/` trong *hot*, `/ɑː/` trong *ask/bath*) hoặc dùng **dạng yếu** (*for* `/fə/`, *to* `/tə/`, *and* `/ən/`) bị phạt oan thành sai lệch âm vị (`phone_edit_ratio` tăng giả tạo). |
| **3. Căn thời gian & trích đặc trưng (hoặc GOP-SF)** | Kết hợp 2 cơ chế: (a) cắt audio theo timestamp từ của Whisper (`_analyze_slice`), kiểm chứng bằng cắt lùi 15ms hai đầu; (b) giải mã CTC theo cửa sổ 10s (overlap 1.5s) rồi gán đỉnh CTC vào khoảng `[start_sample, end_sample)` của từ (`_analyze_context`). | Phụ thuộc mạnh vào **độ chính xác timestamp từ của Whisper** (vốn hay lệch 30–80ms ở biên từ trong lời nói nhanh). Proxy GOP dùng log-posterior tại 1 frame đỉnh duy nhất bị nhạy cảm với CTC peakiness và không xét xác suất căn chỉnh toàn cục như **GOP-SF**. |
| **4. Gộp mọi câu trả lời của 1 thí sinh rồi mới ra Band** | `PronunciationAssessor.assess()` và `streamlit_app.py` chỉ xử lý **1 file audio đơn lẻ**. Chỉ `si_baseline.py` có gộp theo `submission`. | Một câu trả lời Part 1 thường chỉ dài 10–25 giây (25–50 từ), phương sai điểm phát âm rất lớn. Thiếu tầng **Session/Speaker Aggregation** (gom 4–6 câu Part 1 của cùng thí sinh trước khi kết luận Band/CEFR). |
| **5. Hiệu chỉnh theo điểm giáo viên (Calibration)** | - `pronunciation.py` ghi rõ ngưỡng A2–C1 chưa hiệu chỉnh.<br>- `infer_lora.py` dùng ánh xạ cứng `3.0 + (score / 10) * 6.0`. | **GOP thô và `phone_edit_ratio` không phải là IELTS Band hay CEFR.** Không thể tin cậy mức A2–C1 hoặc Band 0–9 cho đến khi có bước fit hàm hiệu chỉnh (Linear / Isotonic / Ordinal Regression) trên dữ liệu có nhãn giám khảo. |

---

### 3.4. Trục 4 — Kiểm toán 5 Cái bẫy Nghiên cứu (Pitfalls Audit)

1. **Bẫy 1 — Kỳ vọng quá cao từ benchmark:**
   - Trong [Project2_Evaluation_Metrics.md](../../Project2_Evaluation_Metrics.md), kỳ vọng Utterance PCC `0.70–0.81+` cho SSL/LoRA trên `speechocean762` là hợp lý ở cấp câu đọc, nhưng cần tách bạch rõ: **ở cấp độ phoneme**, trần tương quan trên chính `speechocean762` chỉ đạt ~`0.59–0.70`, và khi chuyển sang **nói tự do không có kịch bản**, hiệu năng chắc chắn sẽ giảm thêm do lỗi ASR và co-articulation.
2. **Bẫy 2 — Lệch đối tượng (SpeechOcean762 TQ vs. Người Việt nói tự do):**
   - Hai nhóm lỗi phát âm phổ biến nhất và ảnh hưởng trực tiếp đến độ dễ hiểu của người Việt là:
     - **Lược bỏ phụ âm cuối** (*final consonant deletion*: `/t, d, k, s, z, p, l/` — ví dụ *like* → `/laɪ/`, *worked* → `/wɜːk/`).
     - **Rút gọn cụm phụ âm** (*consonant cluster reduction*: ví dụ *text*, *world*, *student*).
   - **Phát hiện nghiêm trọng:** Trong [src/acoustic/segmental.py](../../src/acoustic/segmental.py#L126-L144), `_fit_pronunciation()` chặn ngay lập tức nếu `len(expected) != len(spoken)`. Điều này có nghĩa là **hệ thống hiện tại về mặt toán học không thể phát hiện bất kỳ lỗi lược âm cuối hay rút gọn cụm phụ âm nào** dưới dạng lỗi chẩn đoán (`issues`), mà chỉ đẩy tối đa 3 từ sang danh sách chung chung `review_words`.
3. **Bẫy 3 — Accent ≠ Lỗi (Functional Load):**
   - Repo đã thiết kế bảng *Functional Load* rất tốt trong [data/rag_kb/ielts_pronunciation_rubric.json](../../data/rag_kb/ielts_pronunciation_rubric.json) cho luồng Groq RAG, nhưng **luồng local chưa áp dụng**. Hiện tại lỗi thay `/θ/ → /s/` (tải chức năng thấp–trung bình nếu ngữ cảnh rõ) hay sai khác nguyên âm vùng miền bị tính trọng số ngang với lỗi xóa phụ âm cuối làm biến đổi nghĩa/ngữ pháp (ví dụ *rice* vs *right*, *walk* vs *walked*).
4. **Bẫy 4 — Lẫn với Fluency:**
   - Luồng local (`pronunciation.py`) đã tránh được bẫy này khi không dùng tốc độ nói (WPM) làm tiêu chí hạ điểm phát âm. Tuy nhiên, nếu tích hợp điểm từ `si_baseline.py` hoặc `WavLM` train trên holistic score, cần đặc biệt cẩn trọng vì đặc trưng `log(duration)`, `near_silence` và độ mượt câu sẽ kéo yếu tố Fluency/Lexical lẫn vào điểm Pronunciation.
5. **Bẫy 5 — Tự xác nhận (Self-Confirmation Bias):**
   - Nếu sau này nhóm dùng một mô hình scorer để lọc dữ liệu tổng hợp hoặc bán tự động gán nhãn (như nhắc tới ở mốc S10 trong `chat.md`), tuyệt đối **không được dùng lại chính mô hình đó** để báo cáo kết quả đánh giá cuối cùng. Cần giữ tập test hoàn toàn độc lập do người thật chấm.

---

### 3.5. Trục 5 — Thiết kế Đánh giá (Evaluation Design)

| Yêu cầu đánh giá (`chat.md`) | Hiện trạng trong Repo | Thiếu hụt cần bổ sung |
| :--- | :--- | :--- |
| **Test trên audio thật, chia theo người nói** | `notebooks/04` kiểm tra `set(train.speaker).isdisjoint(test.speaker)`; `si_baseline.py` chia theo `submission`. | Cần áp dụng chuẩn này cho mọi bộ test tương lai (kể cả L2-ARCTIC và tập người Việt). |
| **Báo cáo Pearson (PCC), RMSE, tỷ lệ lệch trong ±0.5 band** | Đã cài đặt đầy đủ trong [src/eval/metrics.py](../../src/eval/metrics.py) (`compute_apa_metrics`), cộng thêm SRCC, MAE, QWK, Bias. | `notebooks/04` mới chỉ in `MAE` và `RMSE`, chưa in `PCC`, `SRCC`, `±0.5/±1.0 agreement`. |
| **Phân tích sai số theo từng band (per-band breakdown)** | Chưa có hàm tính metric tách riêng cho từng mức Band (ví dụ Band 4–5 vs 5.5–6.5 vs 7–8). | Bắt buộc bổ sung để phát hiện hiện tượng *regression to the mean* (mô hình chỉ đoán đúng ở dải giữa 5.5–6.5 nhưng sai nặng ở hai đầu). |
| **So sánh với độ đồng thuận giữa 2 giáo viên (Human IAA)** | Chưa có dữ liệu 2 người chấm độc lập. | Cần đo IAA (`PCC`, `QWK`, `ICC`, `% ±0.5 band` giữa Giám khảo A và Giám khảo B) làm **mốc trần thực tế (human ceiling)**. |
| **Tập kiểm chứng Part 1 người Việt (100–200 người, 2 giáo viên chấm riêng Pronunciation)** | **Chưa có.** | Đây là **nút thắt lớn nhất của toàn bộ nhánh Pronunciation**; không có tập này thì mọi thang điểm Band/CEFR đều dừng ở mức tham chiếu chưa kiểm chứng. |

---

## 4. Chẩn đoán Sâu 5 Vấn đề Kỹ thuật Trong Mã nguồn Hiện tại

1. **Độ nhạy bằng 0 (Zero Recall) ở tầng chẩn đoán lỗi cục bộ (`src/acoustic/segmental.py`):**
   - Để một từ được gắn cờ lỗi trong `_analyze_slice()`, nó phải vượt qua đồng thời **7 điều kiện cực nghiêm ngặt**:
     1. `asr_confidence >= 0.80` (loại mất các từ phát âm sai nặng khiến Whisper không chắc chắn);
     2. Thời lượng từ `>= 0.15s` và không chồng lấn `> 20ms` với từ kế cận;
     3. Chỉ có **đúng 1 cách đọc** trong `cmudict` (`len(variants) == 1`) — loại hầu hết từ đa âm tiết/biến thể;
     4. Số âm vị phát ra `>= 3` và **bằng đúng độ dài từ điển** (`len(expected) == len(spoken)`) — chặn 100% deletion và insertion;
     5. Sai **đúng 1 vị trí** và cả 2 âm phải là **phụ âm** — chặn toàn bộ lỗi nguyên âm và lỗi kép;
     6. Posterior của âm nghe thấy `>= 0.85` và không xuất phát từ token ghép;
     7. Cắt bớt `15ms` hai đầu vẫn phải giải mã ra chuỗi âm vị y hệt và posterior `>= 0.85`.
   - Hệ quả đã được chính tài liệu của nhóm xác nhận ([docs/wiki/pronunciation-demo-2026-12-20.md](../wiki/pronunciation-demo-2026-12-20.md)): trên 10 clip thử nghiệm đầu tiên và 12 clip chứa **50 lỗi phát âm mức từ S&I**, số lỗi vượt ngưỡng hiển thị là **0**.

2. **Bỏ phí kết quả tính toán Prosody & đứt gãy luồng dữ liệu:**
   - `AcousticEvidenceBuilder.build()` luôn chạy Praat (`ProsodyAnalyzer.analyze()`) cho mỗi clip, tốn chi phí xử lý, nhưng `PronunciationAssessor.assess_evidence()` và `render_live()` trong `streamlit_app.py` **không hề đọc một trường nào** của `report.prosody`.

3. **Hai chế độ Demo phản ánh hai sản phẩm khác nhau:**
   - Trong [app/streamlit_app.py](../../app/streamlit_app.py), chế độ *"Đánh giá bản thu"* (Live) hiển thị CEFR A2–C1 + bảng từ + phản hồi template từ Ollama; trong khi chế độ *"Thử nghiệm với dữ liệu mẫu"* (Mock) hiển thị IELTS Band + Radar 4 chiều + IPA Heatmap + đường cong $F_0$ + so sánh `B0` vs `P5`. Sự lệch pha này gây khó khăn khi thuyết trình và tích hợp nghiên cứu vào ứng dụng thật.

4. **Phản hồi tiếng Việt (`src/llm/local_feedback.py`) an toàn nhưng quá cứng:**
   - Thiết kế bắt Ollama chọn 1 trong 2 câu mẫu tĩnh cho mỗi loại lỗi (`substitution`, `deletion`, `insertion`, `multiple`) giúp đạt **0% hallucination**, nhưng đổi lại lời khuyên hoàn toàn chung chung (ví dụ *"Tập riêng âm cần phát, rồi ghép âm đó vào từ và thu lại"*), chưa tận dụng được ngữ cảnh âm vị cụ thể (vị trí đầu/cuối từ, cặp tối thiểu tương ứng, hay nhận xét về ngữ điệu/trọng âm).

5. **Kết quả thực nghiệm định lượng trong repo còn trống:**
   - Chưa có file kết quả thực nghiệm chính thức nào cho các notebook `01–04` được tổng hợp lại (trừ 1 con số MAE 0.457 / RMSE 0.545 của `si_baseline.py` ghi trong wiki, vốn là điểm holistic S&I chứ chưa phải Pronunciation).

---

## 5. Lý thuyết & Khung Chỉ số Đánh giá Toàn hệ thống (Audio + APA/MDD + LLM/RAG)

Một hệ thống đánh giá phát âm nói tự do tích hợp LLM **không thể chỉ đánh giá bằng một chỉ số đơn lẻ** (như MAE hay BLEU/ROUGE). Lỗi ở tầng tiền xử lý (ví dụ Whisper tự sửa từ nói sai) có thể âm thầm làm sai lệch tầng dưới, còn một LLM trả lời "né lỗi" (không trích dẫn lỗi nào) lại có thể đạt điểm trung thực ảo `100%` nếu công thức đo không chặt. Do đó, hệ thống cần được đánh giá khép kín theo **7 tầng**:

```mermaid
flowchart LR
    T1["Tầng 1: Unscripted ASR\n(L2 WER, Content WER, Over-Correction, ms)"]
    T2["Tầng 2: Segmental MDD & Multi-L1\n(F1, FRR/FAR, PER, DER, Del-Recall, FL-F1, AUC)"]
    T3["Tầng 3: Suprasegmental\n(Word Stress F1, Prosody PCC/SRCC, GPE)"]
    T4["Tầng 4: APA & CEFR Scoring\n(PCC, SRCC, QWK, ICC, Per-Band MAE, ECE, IAA)"]
    T5["Tầng 5: Selective Prediction\n(Coverage, Selective MAE, AURC, Abstain F1)"]
    T6["Tầng 6: LLM & RAG Examiner\n(Atomic Faithfulness, Evidence F1, G-Eval, α)"]
    T7["Tầng 7: Engineering & Rigor\n(p50/p95 Latency, Fallback%, 95% CI, Williams)"]

    T1 --> T2 --> T4 --> T5 --> T6 --> T7
    T1 --> T3 --> T4
```

### 5.1. Tầng 1 — Tiền xử lý Nói Tự do (Unscripted ASR & Alignment)

| Metric | Định nghĩa / Công thức | Vai trò trong bài toán Nói Tự do L2 |
| :--- | :--- | :--- |
| **L2 WER / CER** | $\frac{S + D + I}{N_{\text{ref}}}$ trên transcript thủ công giữ nguyên lỗi | Đo độ chính xác nhận diện cơ bản trên giọng L2 (S&I hoặc tập người Việt). |
| **Content-Word WER** | WER tính riêng trên **từ nội dung** (*danh, động, tính, trạng từ*), bỏ từ chức năng & disfluency | Đo trực tiếp tiêu chí **độ dễ hiểu (Intelligibility)** theo `chat.md`. |
| **ASR Over-Correction Rate** | $\frac{\text{Số từ nói sai nặng nhưng ASR tự sửa thành từ chuẩn với conf} \ge \tau}{\text{Tổng số từ bị phát âm sai thật}}$ | Đo "điểm mù" của Whisper khi vô tình che giấu lỗi phát âm thành văn bản đúng. |
| **Word Boundary Shift (ms)** | Trung vị (`p50`) và `p90` của độ lệch biên từ so với forced alignment chuẩn | Quyết định độ tin cậy của cắt lát audio (`_analyze_slice`) và mốc **nghe lại từng từ**. |

### 5.2. Tầng 2 — Phát hiện & Chẩn đoán Lỗi Âm vị (MDD & Multi-L1 Fairness)

Trên tập có nhãn âm vị thủ công (**L2-ARCTIC** — 6 nhóm L1, tách riêng nhóm **Vietnamese**):
- **Nhóm cơ bản (TA/TR/FR/FA):** `Precision`, `Recall`, `F1-score`, `FRR` (báo lỗi oan), `FAR` (bỏ sót lỗi), `Detection Accuracy`, `PER` (Phoneme Error Rate), `DER` (Diagnosis Error Rate).
- **Nhóm mở rộng bắt buộc (hiện thiếu trong `src/eval/metrics.py`):**
  - **Per-Error-Type Recall/F1 (S / D / I):** tách riêng `Substitution`, `Deletion` và `Insertion`; đặc biệt **Final Consonant Deletion Recall** và **Consonant Cluster Reduction Recall** để phát hiện ngay bệnh "Zero Recall ở Deletion" đối với người Việt.
  - **Threshold-Free Ranking (`AUC-ROC`, `PR-AUC`, `EER`):** tính trên điểm GOP / GOP-SF liên tục nhằm tách bạch chất lượng bộ trích xuất âm học khỏi việc chọn ngưỡng cắt (`PR-AUC` đặc biệt hữu ích khi tỷ lệ âm vị sai mất cân bằng ~10–15%).
  - **Functional-Load-Weighted F1 (`FL-F1`):** gắn trọng số cao hơn cho lỗi ảnh hưởng độ dễ hiểu (*High Functional Load*) và trọng số thấp/0 cho biến thể giọng vùng miền (*Accent ≠ Lỗi*).
  - **Cross-L1 Fairness ($\sigma_{\text{L1}}, \Delta_{\text{L1}}$):** độ lệch chuẩn và khoảng chênh $\max - \min$ của `F1` và `FRR` giữa 6 nhóm L1.

### 5.3. Tầng 3 — Đánh giá Siêu đoạn tính (Suprasegmental)

- **Word Stress Detection (`Macro-F1` / `Accuracy`):** đo độ chính xác phát hiện sai trọng âm trên từ $\ge 2$ âm tiết (so sánh với trọng âm từ điển `0/1/2` và nhãn người gán).
- **Prosody & Rhythm Correlation (`PCC`, `SRCC`, `MAE`):** đối chiếu đặc trưng/sub-score prosody với nhãn `prosody` trên `speechocean762` và sub-score ngữ điệu/nhịp của giáo viên.
- **Pitch Tracking Quality (`GPE` — Gross Pitch Error %, `VDE` — Voicing Decision Error %):** kiểm tra độ ổn định của Praat $F_0$ trên audio có nhiễu nền trước khi tin vào cờ `is_monotone`.

### 5.4. Tầng 4 — Chấm điểm Phát âm (APA Scoring, Ordinal CEFR & Calibration)

- **Điểm liên tục / IELTS Band (0–9, bước 0.5) & SpeechOcean762 (0–10):**
  - `PCC`, `SRCC`, `MAE`, `RMSE`, `QWK` (Quadratic Weighted Kappa — phạt bậc 2 sai lệch lớn), `ICC(2,1)` (absolute agreement).
  - `Exact Agreement (%)` và `Adjacent Agreement (%)` trong ngưỡng $\pm 0.5$ IELTS Band (hoặc $\pm 1.0$ trên thang 0–10).
  - **Mean Signed Bias** ($\frac{1}{N}\sum(\hat{y}_i - y_i)$) để bắt hiện tượng *score inflation* (chấm quá tay), kết hợp **Score Compression Ratio** ($\text{SCR} = \frac{\sigma(\hat{y})}{\sigma(y)}$) để bắt bệnh co cụm điểm về giữa thang (*regression to the mean* khi $\text{SCR} < 0.6$).
- **Phân loại thứ tự CEFR (A2, B1, B2, C1 — cho luồng commit `488b675`):**
  - `Ordinal QWK`, `Macro-F1`, `Adjacent-Level Accuracy` ($\pm 1$ bậc CEFR), `Off-by-2+ Error Rate` (ví dụ chấm A2 thành B2/C1), và **Expected Calibration Error (ECE)** / **Brier Score** nếu mô hình xuất xác suất.
- **Yêu cầu cốt lõi từ `chat.md`:**
  - **Phân tầng theo từng Band (Per-Band Breakdown):** báo cáo riêng `MAE`, `RMSE`, `Bias` và `% ±0.5 band` cho từng band (hoặc 3 vùng Thấp / Trung bình / Cao).
  - **Tách cấp câu vs. cấp thí sinh (`Utterance-level` vs. `Speaker/Session-level`)** trên tập chia tách speaker hoàn toàn.
  - **Mốc trần Người chấm (Human IAA) & Human–AI Gap:** đo `PCC`, `QWK`, `MAE`, `% ±0.5 band` giữa 2 giáo viên chấm độc lập và tính $\Delta_{\text{human}} = \text{Metric}_{\text{AI vs. Consensus}} - \text{Metric}_{\text{Human A vs. Human B}}$.

### 5.5. Tầng 5 — Cơ chế Từ chối Chấm (Abstention / Selective Prediction)

Do `PronunciationAssessor` chủ động trả `level = None` khi clip thiếu bằng chứng, bắt buộc đánh giá theo chuẩn **Selective Prediction** để tránh "ăn gian" MAE bằng cách từ chối quá nhiều clip khó:
- **Coverage ($c$):** tỷ lệ clip được hệ thống chấp nhận gán mức trên tổng số clip đầu vào.
- **Selective Risk (`Selective MAE / QWK`):** sai số tính trên tập clip được chấp nhận chấm.
- **Risk–Coverage Curve & `AURC` (Area Under Risk–Coverage Curve):** diện tích dưới đường cong sai số theo độ phủ (*càng thấp càng tốt*, chứng tỏ cổng lọc đẩy đúng các clip dễ sai vào nhóm từ chối).
- **Abstention Precision / Recall:** đo mức độ khớp giữa quyết định từ chối `level = None` và nhãn chất lượng âm thanh thực tế.

### 5.6. Tầng 6 — Đánh giá Hệ thống LLM & RAG (Faithfulness, Consistency & Pedagogical Quality)

Các chỉ số trùng khớp bề mặt như **BLEU/ROUGE** không đo được tính trung thực âm học hay chất lượng sư phạm. Hệ thống LLM (cả **Ollama local** lẫn **Groq API + RAG**) cần đánh giá theo 4 nhóm:

1. **Faithfulness & Groundedness (Chống ảo giác):**
   - **Strict Structured Evidence Precision, Recall & F1:** kiểm tra khớp đồng thời bộ 4 trường `(word, error_type/category, expected/spoken IPA, timestamp ±0.15s)` giữa đầu ra LLM và `AcousticEvidenceReport`. Bắt buộc có **Evidence Recall** để ngăn LLM "im lặng không nêu lỗi" vẫn đạt 100% precision.
   - **Atomic Fact Faithfulness (kiểu FActScore / RAGAS):** tách toàn bộ văn bản tự do (`feedback`, `rubric_justification`) thành các mệnh đề nguyên tử (*atomic claims*), gán nhãn **Supported / Unsupported (Hallucinated) / Contradicted** so với bằng chứng âm học để tính `Claim Faithfulness` và `Hallucination Rate`.
   - **Direct Contradiction Rate:** tỷ lệ mệnh đề mâu thuẫn trực tiếp với số liệu âm học (ví dụ `is_monotone = True` nhưng LLM khen *"ngữ điệu tự nhiên"* — phải tiệm cận **0%**).
2. **Độ ổn định & Thiên lệch khi LLM chấm điểm (`B0–P5`):**
   - **Test-Retest Consistency:** chạy lặp $K = 3\text{–}5$ lần ở `temperature = 0.2` → đo `Mean Score Std`, `Max Score Std`, và **Krippendorff's $\alpha$** (mục tiêu $\alpha \ge 0.85$).
   - **Prompt / Order Sensitivity:** đo độ dịch chuyển band trung bình khi đảo thứ tự danh sách bằng chứng trong prompt.
   - **Low-Band Score Inflation:** đo riêng `Bias` trên thí sinh yếu (Band $\le 5.0$ / CEFR A2), nơi LLM hay chấm lỏng $+1.0$ đến $+1.5$ band (Parikh et al., 2026).
3. **Đánh giá tầng RAG (RAG Triad — cho `P3`, `P5`):**
   - **Band Descriptor Recall@k (Rubric Hit Rate):** tập descriptor truy xuất có chứa đúng Band thật ($\pm 0.5$ band) không.
   - **Functional Load Rule Precision** và **Rubric Alignment Faithfulness** (giải thích có bám sát đúng tiêu chí đã truy xuất hay bịa tiêu chí ngoài).
4. **Chất lượng Phản hồi Sư phạm (G-Eval / LLM-as-a-Judge + Human Audit):**
   - Chấm thang 1–5 theo 5 tiêu chí: **Diagnostic Accuracy**, **Actionability & Specificity** (chỉ rõ khẩu hình/minimal pairs thay vì câu template chung chung), **Prioritization (Functional Load)**, **Rubric Alignment**, và **Constructive / Non-Stigmatizing Tone** (không kỳ thị accent).
   - **4 kiểm soát chống bias cho LLM-as-a-Judge:** (a) dùng model **khác họ** làm Judge để tránh *Self-Preference Bias*; (b) **hoán đổi vị trí `(A, B)` ↔ `(B, A)`** khi chấm pairwise để tránh *Position Bias*; (c) ràng buộc tính súc tích để tránh *Verbosity Bias*; (d) hiệu chuẩn trên **30–50 mẫu do 2 người thật chấm** (yêu cầu tương quan Judge–Human $\ge 0.75$).

### 5.7. Tầng 7 — Kiểm toán Lỗ hổng `src/eval/metrics.py`, Kiểm định Thống kê & Ngưỡng Mục tiêu

**4 lỗ hổng cụ thể cần sửa trong [src/eval/metrics.py](../../src/eval/metrics.py) ở giai đoạn cải tiến:**
1. *Thưởng điểm 1.0 cho sự im lặng:* `compute_evidence_grounding()` (dòng 186–187) trả về `grounding_rate = 1.0` khi `cited_items` rỗng — thiếu `evidence_recall` và `evidence_f1`.
2. *Kiểm tra grounding quá lỏng:* chỉ khớp chuỗi tên từ, không kiểm tra `expected_ipa`, `spoken_ipa`, `error_type` hay `timestamp_sec`.
3. *Lỗi logic Prosody Grounding:* dòng 194 gộp chung `is_monotone or pause_count >= 2`, khiến mọi nhận xét sai về `intonation` đều tự động tính là grounded khi clip có $\ge 2$ khoảng lặng.
4. *Thiếu hàm đánh giá & kiểm định thống kê:* chưa có `per-band breakdown`, `CEFR ordinal/ECE`, `selective prediction (AURC)`, `per-error-type MDD (deletion/cluster)` và kiểm định ý nghĩa thống kê (**Cluster/Speaker Paired Bootstrap 95% CI**, **Williams' Test** cho chênh lệch 2 PCC phụ thuộc, **Paired Permutation / Wilcoxon Test** cho MAE).

**Chỉ số kỹ thuật vận hành (Engineering) cần theo dõi thêm:** `Per-stage Latency` (`p50/p95` tách FFmpeg / ASR / Wav2Vec2 / Praat / Scorer / LLM), **Real-Time Factor** ($\text{RTF} < 0.5$), `JSON Schema Validity Rate` ($\ge 99\%$), **Ollama Fallback Rate** và `Peak VRAM/RAM`.

**Bảng Ngưỡng Mục tiêu Thực tế (KPI Tham chiếu cho Giai đoạn Cải tiến):**

| Nhóm đánh giá | Chỉ số chính | Mốc hiện tại / Baseline | Mục tiêu sau cải tiến |
| :--- | :--- | :---: | :---: |
| **APA — SpeechOcean762** *(Read, 0–10)* | Utterance `PCC` / `MAE` | Frozen WavLM: ~0.55–0.65 | WavLM+LoRA / GOPT: **$\ge 0.72$** / `MAE` $\le 0.70$ *(phoneme trần ~0.59–0.70)* |
| **APA — Part 1 Tiếng Việt** *(Speaker-level)* | `PCC` / `±0.5 band` / `Human Gap` | Ngưỡng tĩnh segmental: chưa hiệu chỉnh | **$\Delta_{\text{human}} \le 0.10$** so với IAA 2 giáo viên; **$\ge 75\text{–}80\%$ trong ±0.5 band** |
| **MDD — L2-ARCTIC** *(6 L1 & Tiếng Việt)* | `F1` / `FRR` / `Final-Del Recall` | Hiện tại `Del Recall = 0%` | `F1` $\ge 0.55\text{–}0.65$; `FRR` $\le 10\%$; `Del Recall` $\ge 0.50$ |
| **Selective Prediction** *(Local Demo)* | `Coverage` & `Selective MAE` | Chưa đo hệ thống | `Coverage` $\ge 80\%$ (audio sạch); `Selective MAE < All-clip MAE` (theo `AURC`) |
| **LLM Faithfulness & Consistency** | Strict Evidence `F1` / Atomic `Faithfulness` / `Contradiction` / $\alpha$ | `B0`: ảo giác cao; `Ollama template`: ít đặc thù | Evidence `F1` $\ge 0.90$; Atomic Faithfulness **$\ge 95\%$**; Contradiction **$< 1\%$**; $\alpha \ge 0.85$ |
| **Engineering (Local Demo)** | `JSON Valid` / `Latency p95` / `RTF` | Chưa benchmark đầy đủ | JSON Valid $\ge 99\%$; `p95` $< 5\text{–}8$s; `RTF` $< 0.5$ |

---

## 6. Kiến trúc Đích Local-First & Lộ trình Cải tiến (Bám sát Commit `488b675`)

> **Nguyên tắc đã chốt ([ADR-0002](../adr/0002-local-pronunciation-evolution.md)):** Phát triển duy nhất trên nhánh **Local CEFR Phonological Control (A2–C1)** — giữ toàn bộ giá trị trung thực dữ liệu và chống ảo giác của commit `488b675`, đồng thời lấp đầy 7 khoảng trống kỹ thuật đã phân tích theo trình tự: **Đo đúng (Metrics + 5 đặc trưng) → Chẩn đoán đúng (Mở khóa lỗi người Việt + UK/US/weak forms) → Chấm & gộp đúng (Tier-1 Scorer + gộp cấp phiên Part 1) → Hiệu chỉnh trên dữ liệu người chấm & Nâng cấp Demo Local**.

```mermaid
flowchart TD
    A["Local Input: 1 Clip hoặc Phiên Part 1 (3-6 câu nói tự do)"] --> B["Local ASR (faster-whisper + phân tích confidence từ nội dung & disfluency)"]
    A --> C["Segmental Engine Local (XLSR-53 / LV-60 + GOP-SF + US/UK/Weak Lexicon + Final Deletion/Cluster + Functional Load)"]
    A --> D["Suprasegmental Engine Local (Word Stress 0/1/2 + Vocalic/Syllabic nPVI + F0 Range & Final Slope + Pause Chunking)"]

    B --> E["Evidence Aggregator (Từng từ + Cấp clip + Gộp cấp phiên Part 1)"]
    C --> E
    D --> E

    E --> F["Quality & Evidence Gate (Selective Prediction: đủ dữ liệu → chấm; thiếu → trả None + giữ bằng chứng)"]
    F --> G["Tier-1 Local Scorer (Ridge / GBDT trên 5 nhóm đặc trưng → hiệu chỉnh CEFR A2–C1)"]
    E --> H["Grounded Word Issues & Review Words (Kèm mốc nghe lại + Functional Load)"]

    G --> I["Local LLM Coach (Ollama qwen2.5:7b-instruct — khóa chặt theo bằng chứng âm học & prosody)"]
    H --> I
    I --> J["Streamlit Local Demo (Mức CEFR + Hồ sơ 5 trụ cột + Nghe lại từng từ + F0/Stress)"]
```

### Giai đoạn 1 — Sửa Bộ Đo lường & Mở khóa Tầng Bằng chứng Âm học (Segmental + Prosody)
1. **Chuẩn hóa `src/eval/metrics.py` trước khi tối ưu mô hình:**
   - Sửa 4 lỗ hổng đã kiểm toán: thêm `evidence_recall` & `evidence_f1`, kiểm tra chặt `(word, error_type, IPA, timestamp)`, tách riêng grounding cho `intonation` vs `rhythm_chunking`, bổ sung `compute_cefr_metrics()`, `compute_per_level_metrics()`, `compute_selective_metrics()` (`Coverage`, `Selective MAE`, `AURC`), `compute_mdd_by_error_type()` (tách S/D/I & final consonant deletion), và kiểm định thống kê (**Cluster Bootstrap 95% CI**, **Williams' Test**).
2. **Nâng cấp Segmental (`src/acoustic/segmental.py`) để giải quyết "Zero Recall" với người Việt:**
   - Mở rộng từ điển chuẩn sang **US (`cmudict`) + UK (British variants) + bảng dạng yếu (*weak forms*)** cho từ chức năng thông dụng.
   - Tách riêng nhánh phát hiện **final consonant deletion** và **consonant cluster reduction** có xác minh âm học (không khóa cứng `len(expected) == len(spoken)` nữa), gắn trọng số **Functional Load** (*high / medium / low*) để phân biệt lỗi gây khó hiểu với biến thể accent.
   - Chạy thực nghiệm đối chứng `facebook/wav2vec2-lv-60-espeak-cv-ft` vs. `facebook/wav2vec2-xlsr-53-espeak-cv-ft` và thử nghiệm **GOP-SF** (`arXiv:2507.16838`) trên **L2-ARCTIC** (báo cáo tách riêng nhóm **Vietnamese** + 5 L1 còn lại).
3. **Hoàn thiện Suprasegmental (`src/acoustic/prosody.py`):**
   - Giữ nhãn trọng âm `0/1/2` từ từ điển (không `rstrip("012")` toàn bộ) để trích xuất đặc trưng **Word Stress** (tỷ số duration, $F_0$, intensity giữa âm tiết mang trọng âm chính và không trọng âm trên từ $\ge 2$ âm tiết).
   - Sửa `compute_npvi()` sang tính trên **khoảng thời gian nguyên âm / âm tiết** thay vì độ dài từ; thay hệ số ước lượng cứng `1.5` bằng đếm âm tiết thực từ từ điển.
   - Bổ sung đặc trưng **hướng ngữ điệu ($F_0$ slope)** ở cuối cụm trước khoảng lặng và nối toàn bộ `ProsodySummary` vào `PronunciationAssessor`.
4. **Cải tiến ASR cho Nói tự do (`src/asr/transcriber.py`):**
   - Tách chỉ số **Content-Word ASR Confidence** làm đặc trưng đo độ dễ hiểu (*Intelligibility*); không loại bỏ sạch từ có confidence `0.50–0.80` khỏi luồng theo dõi từ nghi ngờ để hạn chế điểm mù do Whisper tự sửa lỗi.

### Giai đoạn 2 — Gộp Cấp Phiên Part 1, Mô hình Bậc 1 & Thực nghiệm Độc lập
1. **Hỗ trợ gộp cấp phiên nói Part 1 (`src/pronunciation.py`):**
   - Bổ sung chế độ chấm **1 phiên Part 1 (nhiều clip của cùng thí sinh)** bên cạnh chế độ 1 clip đơn lẻ (khi chỉ có 1 clip ngắn, hiển thị rõ cảnh báo độ biến động cao).
   - Kết hợp 5 nhóm đặc trưng (*Segmental GOP/edit có trọng số Functional Load, Word Stress, Rhythm/nPVI, Intonation $F_0$, Content-Word Intelligibility*) vào cấu trúc hồ sơ phát âm rõ ràng, đồng thời giữ nguyên cơ chế **Selective Prediction** (trả `level = None` khi thiếu bằng chứng).
2. **Huấn luyện Mô hình Bậc 1 (Ridge / Gradient Boosting) & Benchmark Bậc 3 Độc lập:**
   - Xây pipeline **Bậc 1** (Ridge / `HistGradientBoosting`) trên vector đặc trưng 5 thành phần, kiểm chứng chéo theo speaker/submission.
   - Chạy chốt benchmark `notebooks/04_pytorch_wavlm_pronunciation.ipynb` (`SMOKE = False`, bổ sung `PCC`, `SRCC`, `±1.0 agreement` cùng seed cho Frozen vs. WavLM+LoRA trên SpeechOcean762) làm mốc tham chiếu Bậc 3 trên câu đọc (giữ tách bạch, không gán ép vào demo CEFR nếu chưa hiệu chỉnh).
3. **Chuẩn bị Dữ liệu Hiệu chỉnh CEFR Tiếng Việt (Calibration Track):**
   - Xây dựng biểu mẫu & rubric chấm độc lập theo **CEFR Phonological Control (A2–C1)** cho 2 giáo viên tiếng Anh; khởi động **Pilot 30–50 thí sinh Việt Nam** (3–5 câu Part 1/người; mục tiêu mở rộng 100–200 người theo `chat.md`).
   - Đo **Human IAA** giữa 2 giáo viên làm mốc trần, sau đó fit hàm hiệu chỉnh (Ordinal / Isotonic Regression, tách speaker) thay cho các ngưỡng tĩnh thử nghiệm hiện tại trong `configs/config.yaml`.

### Giai đoạn 3 — Hợp nhất Demo Local & Nâng cấp Phản hồi Ollama
1. **Nâng cấp `src/llm/local_feedback.py` (Ollama `qwen2.5:7b-instruct`):**
   - Mở rộng đầu vào bằng chứng gồm cả **lỗi âm vị cụ thể (vị trí đầu/cuối từ, âm mục tiêu → âm quan sát)** và **tín hiệu prosody (trọng âm, ngữ điệu phẳng, nhịp)**; giữ ràng buộc cấu trúc JSON nghiêm ngặt để vừa tăng điểm *Actionability & Specificity* vừa duy trì **Atomic Faithfulness $\ge 95\%$** và **Contradiction Rate $< 1\%$**.
   - Ghi log `Ollama Fallback Rate` và `Per-stage Latency` để theo dõi vận hành trên máy cục bộ.
2. **Hợp nhất giao diện `app/streamlit_app.py` xoay quanh luồng Local:**
   - Đưa biểu đồ $F_0$, tóm tắt 5 trụ cột phát âm (Segmental, Word Stress, Rhythm, Intonation, Intelligibility), bảng lỗi có gắn mức *Functional Load*, mục **Từ nên nghe lại** và tùy chọn tải **nhiều clip Part 1 của cùng thí sinh** trực tiếp vào luồng Live (giảm sự tách rời với tab Mock cũ).

---

## 7. Checklist Triển khai Ưu tiên (Implementation Backlog)

| Thứ tự | Hạng mục | Tệp đích chính | Tiêu chí hoàn thành (Done) |
| :---: | :--- | :--- | :--- |
| **1** | Sửa 4 lỗ hổng metric & thêm CEFR / Selective Prediction / Per-error-type MDD / Bootstrap CI | `src/eval/metrics.py`, `tests/test_contracts_and_metrics.py` | Pass `pytest`; có test cho trường hợp `cited_items=[]`, tách `intonation` vs `rhythm`, `AURC`, `Deletion Recall`, `CEFR QWK/ECE`. |
| **2** | Mở khóa phát hiện Deletion cuối từ / Cluster + từ điển US/UK/Weak forms + trọng số Functional Load | `src/acoustic/segmental.py`, `configs/config.yaml`, `tests/` | Không còn `Deletion Recall = 0%`; giảm báo lỗi oan trên giọng UK & từ chức năng; giữ `FRR <= 10%` trên L2-ARCTIC. |
| **3** | Giữ nhãn stress `0/1/2`, thêm Word Stress, sửa Vocalic/Syllabic `nPVI` & $F_0$ final slope | `src/acoustic/prosody.py`, `src/acoustic/segmental.py`, `src/schemas.py` | Trích xuất đủ 5 nhóm đặc trưng vào `AcousticEvidenceReport` và nối vào `PronunciationAssessor`. |
| **4** | Hỗ trợ đánh giá cấp Phiên Part 1 (multi-clip) & Tier-1 Feature Scorer | `src/pronunciation.py`, `tests/test_pronunciation_reference.py` | Chấm được cả 1 clip đơn và 1 phiên nhiều clip; giữ nguyên cổng Selective Prediction (`level=None`). |
| **5** | Benchmark `lv-60` vs `xlsr-53` (+ GOP-SF) trên L2-ARCTIC & chạy chốt `notebooks/04` (`SMOKE=False`) | `notebooks/04_pytorch_wavlm_pronunciation.ipynb`, script eval mới trong `src/eval/` | Có bảng số liệu thật lưu trong `outputs/` (`PCC, SRCC, MAE, RMSE, MDD F1/FRR/Del-Recall` tách riêng nhóm Vietnamese). |
| **6** | Nâng cấp Ollama feedback giàu tính sư phạm (vẫn khóa bằng chứng) & hợp nhất UI Local Streamlit | `src/llm/local_feedback.py`, `app/streamlit_app.py` | Hiển thị đủ 5 trụ cột + $F_0$ + nghe lại từng từ ngay trên luồng Live; kiểm chứng `Evidence F1 >= 0.90` & `Fallback Rate` thấp. |
| **7** | Thiết kế gói thu thập & hiệu chỉnh CEFR trên tập Pilot Part 1 người Việt (2 giáo viên chấm) | `docs/` (rubric chấm), script calibration trong `src/eval/` | Có mốc trần IAA 2 giáo viên và thay ngưỡng tĩnh A2–C1 bằng ngưỡng hiệu chỉnh có 95% CI. |

---

## 8. Giải thích Thuật ngữ Chuyên môn trong Kế hoạch

Phần này giải thích ngắn gọn, dễ tra cứu toàn bộ các thuật ngữ chuyên môn và ký hiệu xuất hiện trong báo cáo nghiên cứu, bộ chỉ số đánh giá và lộ trình cải tiến.

### 8.1. Ngữ âm học & Tiêu chí Phát âm (Phonetics & Pronunciation Construct)

| Thuật ngữ / Ký hiệu | Giải thích ngắn gọn | Ý nghĩa trực tiếp trong dự án |
| :--- | :--- | :--- |
| **CEFR Phonological Control** | Tiêu chí kiểm soát phát âm của Khung tham chiếu Ngôn ngữ chung Châu Âu (A2–C1), gồm: độ rõ âm vị, trọng âm–nhịp–ngữ điệu và độ dễ hiểu tổng thể. | Là hệ quy chiếu chính mà luồng demo local hướng tới thay vì tự quy đổi không căn cứ sang IELTS Band. |
| **Segmental (Đoạn tính)** | Các âm đơn lẻ: phụ âm (*consonants*) và nguyên âm (*vowels*). | Hiện đang là trụ cột duy nhất được dùng trong `src/pronunciation.py`. |
| **Suprasegmental / Prosody (Siêu đoạn tính)** | Các yếu tố trải rộng trên nhiều âm/từ: trọng âm từ (*word stress*), nhịp điệu (*rhythm*), ngắt nghỉ theo cụm (*chunking*) và ngữ điệu (*intonation*). | Là 3/5 trụ cột bắt buộc cần nối từ `prosody.py` vào hệ thống chấm điểm để phân biệt rõ B1, B2 và C1. |
| **Phoneme (Âm vị) / IPA** | Đơn vị âm thanh nhỏ nhất có khả năng phân biệt nghĩa từ; ký hiệu theo bảng phiên âm quốc tế **IPA** (ví dụ `/θ/`, `/ɪ/`, `/t/`). | Dùng để đối chiếu giữa âm chuẩn kỳ vọng (**Canonical IPA**) và âm mô hình nghe được (**Spoken IPA**). |
| **Allophone (Biến thể âm vị)** | Các cách phát âm khác nhau của cùng một âm vị mà không làm đổi nghĩa (ví dụ `/t/` đọc lướt thành flap `[ɾ]` trong *water* giọng Mỹ, hoặc `[ʔ]` cuối từ). | Cần chấp nhận allophone để không báo lỗi oan người nói. |
| **S / D / I (Substitution, Deletion, Insertion)** | 3 loại sai lệch âm vị cơ bản: **Thay âm** (nói `/s/` thay `/θ/`), **Lược âm** (bỏ mất `/t/` cuối từ), **Chèn âm** (thêm âm thừa). | Hiện `_fit_pronunciation()` mới cho phép 1 phụ âm thay âm (`S`), chặn hoàn toàn `D` và `I`. |
| **Final Consonant Deletion & Cluster Reduction** | **Lược phụ âm cuối** (ví dụ *like* → `/laɪ/`, *worked* → `/wɜːk/`) và **rút gọn cụm phụ âm** (ví dụ *text*, *world* mất âm giữa/cuối). | Hai lỗi phổ biến nhất và ảnh hưởng độ dễ hiểu nặng nhất của người học Việt Nam; ưu tiên mở khóa ở Hạng mục 2. |
| **Functional Load (Độ tải chức năng)** | Mức độ một cặp/âm vị tham gia phân biệt nhiều từ khác nhau (**Minimal Pairs**, ví dụ *rice–right*, *ship–sheep*). Lỗi tải chức năng cao làm người nghe hiểu sai nghĩa. | Cơ sở khoa học của nguyên tắc **Accent ≠ Lỗi**: phạt nặng lỗi gây khó hiểu, không phạt biến thể giọng vùng miền. |
| **Content Words vs. Function Words & Weak Forms** | **Từ nội dung** (danh, động, tính, trạng từ mang nghĩa chính) vs. **Từ chức năng** (*to, for, of, and, can*). Trong lời nói tự nhiên, từ chức năng thường đọc lướt ở **dạng yếu (*weak forms*)** như *to* → `/tə/`, *and* → `/ən/`. | Không chấp nhận *weak forms* sẽ làm hệ thống phạt oan người nói trôi chảy tự nhiên. |
| **Word Stress (Trọng âm từ, nhãn `0/1/2`)** | Sự nhấn mạnh (kéo dài thời lượng, tăng cao độ $F_0$ và cường độ) vào âm tiết chính của từ $\ge 2$ âm tiết. Trong `cmudict`, `1` = trọng âm chính, `2` = trọng âm phụ, `0` = không trọng âm. | Hiện đang bị mất vì `segmental.py` xóa hậu tố `0/1/2`; cần giữ lại để chấm trọng âm từ. |
| **nPVI (Normalized Pairwise Variability Index)** | Chỉ số đo độ chênh lệch thời lượng giữa các cặp nguyên âm/âm tiết liên tiếp (Grabe & Low, 2002). Tiếng Anh là ngôn ngữ nhịp trọng âm (*stress-timed*) nên có `nPVI` nguyên âm cao hơn tiếng Việt (*syllable-timed*). | Cần sửa `prosody.py` từ tính trên độ dài từ sang tính trên độ dài nguyên âm/âm tiết. |
| **$F_0$, Semitone (`st`), Pitch Slope & Monotone** | **$F_0$** là tần số cơ bản (cao độ giọng nói, tính bằng Hz); đổi sang **semitone (`st`)** để loại bỏ khác biệt giọng nam/nữ. **Pitch Slope** là hướng lên/xuống của $F_0$ ở cuối cụm; **Monotone** là giọng đều đều ít biến thiên. | Đo trụ cột Ngữ điệu (*Intonation*). |
| **Intelligibility vs. Fluency vs. Holistic Score** | **Intelligibility** = người nghe có hiểu đúng ý/từ không; **Fluency** = độ trôi chảy, tốc độ, ngập ngừng; **Holistic Score** = điểm nói gộp chung mọi kỹ năng (như điểm S&I). | Tránh bẫy phạt người nói chậm (nhầm Fluency với Pronunciation) hoặc dùng điểm Holistic thay nhãn Pronunciation. |

### 8.2. Nhận dạng Tiếng nói, Căn chỉnh & Kiến trúc Mô hình (ASR, Alignment & Models)

| Thuật ngữ / Ký hiệu | Giải thích ngắn gọn | Ý nghĩa trực tiếp trong dự án |
| :--- | :--- | :--- |
| **Read Speech vs. Spontaneous / Unscripted Speech** | **Read Speech** là đọc lại câu cho sẵn (như SpeechOcean762, L2-ARCTIC); **Spontaneous/Unscripted** là nói tự do không kịch bản (như Part 1). | Nói tự do khó hơn vì không có văn bản chuẩn trước, bắt buộc phải đi qua ASR. |
| **Disfluency & ASR Over-Correction** | **Disfluency** là ngập ngừng (*uh, um*), tự sửa, lặp từ. **ASR Over-Correction** là hiện tượng mô hình như Whisper dựa vào ngữ cảnh để tự "sửa" từ thí sinh nói sai thành từ đúng chính tả. | Nếu Whisper tự sửa quá mạnh, lỗi phát âm của thí sinh có nguy cơ bị che giấu hoàn toàn. |
| **CTC, Posterior Probability & CTC Peakiness** | **CTC** (*Connectionist Temporal Classification*) là cơ chế huấn luyện Wav2Vec2 ánh xạ khung âm thanh sang chuỗi âm vị mà không cần căn nhãn từng khung. **Posterior** là xác suất mô hình gán cho mỗi âm vị tại một khung; **Peakiness** là xu hướng CTC chỉ phát ra xác suất cao ở 1–2 khung đỉnh nhọn rồi trả về ký hiệu trống (*blank*). | Proxy GOP hiện tại chỉ đọc 1 khung đỉnh nên rất nhạy với *peakiness* và lệch mốc từ. |
| **Forced Alignment vs. GOP vs. GOP-SF** | **Forced Alignment** là ép căn mốc thời gian của từng âm vị chuẩn lên audio. **GOP** (*Goodness of Pronunciation*) đo mức độ âm thanh khớp với âm vị kỳ vọng. **GOP-SF** (*Segmentation-Free GOP*, arXiv:2507.16838) tính GOP trực tiếp trên mô hình CTC bằng tổng mọi đường căn chỉnh khả dĩ, **không cần cắt cứng biên âm vị trước**. | Hướng nâng cấp quan trọng giúp giảm sai số do lệch timestamp từ của Whisper. |
| **CMUdict & US/UK Lexicon** | **CMUdict** là từ điển phát âm chuẩn tiếng Anh-Mỹ (*General American*). | Cần bổ sung biến thể Anh-Anh (**UK**) để không phạt oan thí sinh học theo giọng Anh (ví dụ bỏ `/r/` cuối, nguyên âm `/ɒ/`). |
| **Wav2Vec2 (`lv-60` vs `xlsr-53`) & WavLM** | Các mô hình biểu diễn tiếng nói tự giám sát (**SSL**). `lv-60` pretrain 60.000 giờ tiếng Anh; `xlsr-53` pretrain đa ngôn ngữ 53 thứ tiếng; **WavLM** mạnh về đặc trưng âm học & chống nhiễu. | `xlsr-53` có thể bắt các âm chuyển di từ tiếng Việt linh hoạt hơn `lv-60` (cần benchmark A/B trên L2-ARCTIC). |
| **PEFT / LoRA (Low-Rank Adaptation)** | Kỹ thuật tinh chỉnh hiệu quả tham số bằng cách chèn các ma trận hạng thấp nhỏ vào mô hình lớn (chỉ train vài % tham số, chạy được trên GPU 8–16GB). | Dùng trong `notebooks/04` để so sánh Frozen WavLM vs. WavLM+LoRA trên SpeechOcean762. |
| **Mô hình Bậc 1 / Bậc 2 (GOPT) / Bậc 3 (SSL, HiPPO)** | **Bậc 1:** hồi quy đơn giản (**Ridge / GBDT** — cây quyết định tăng cường gradient) trên đặc trưng tường minh (dễ giải thích, cần ít dữ liệu). **Bậc 2 (GOPT):** Transformer trên đặc trưng GOP chấm đồng thời phoneme/word/utterance. **Bậc 3:** fine-tune trực tiếp mạng âm thanh (`WavLM-LoRA`, hoặc **HiPPO** có *Ordinal Loss* cho nói tự do). | Luồng cải tiến đi đúng thứ tự từ Bậc 1 trước khi lên Bậc 2/3. |
| **Speaker-Disjoint / Submission-Disjoint Split** | Chia tập Train / Val / Test sao cho **cùng một người nói (hoặc cùng bài nộp) không bao giờ xuất hiện ở cả hai tập**. | Bắt buộc để tránh rò rỉ dữ liệu (*data leakage*) khiến mô hình chỉ nhớ giọng người nói thay vì học năng lực phát âm. |
| **Domain Shift & L1 Shift** | Sự khác biệt phân phối giữa dữ liệu huấn luyện (câu đọc, người Trung Quốc, trẻ em) và dữ liệu thực tế (nói tự do Part 1, người Việt trưởng thành). | Lý do không thể lấy trực tiếp điểm từ SpeechOcean762 làm nhãn CEFR cho người Việt mà không hiệu chỉnh. |
| **Calibration & Self-Confirmation Bias** | **Calibration** là bước khớp/hiệu chỉnh điểm thô (như `phone_edit_ratio` hay điểm 0–10) sang thang điểm người chấm bằng hồi quy tuyến tính/isotonic/ordinal. **Self-Confirmation Bias** là lỗi dùng chính một mô hình vừa để lọc dữ liệu vừa để tự đánh giá mình. | Đảm bảo mức CEFR A2–C1 phản ánh đúng chuẩn giám khảo và kết quả đánh giá trung thực. |

### 8.3. Chỉ số Đánh giá Hệ thống Phát âm & Thống kê (Metrics & Statistical Rigor)

| Thuật ngữ / Ký hiệu | Giải thích ngắn gọn | Vai trò đánh giá |
| :--- | :--- | :--- |
| **APA vs. MDD** | **APA** (*Automated Pronunciation Assessment*) là bài toán **chấm điểm** tổng thể/khía cạnh; **MDD** (*Mispronunciation Detection & Diagnosis*) là bài toán **bắt lỗi và chẩn đoán** cụ thể từng âm vị/từ sai. | Hai bài toán cần 2 nhóm chỉ số đo khác nhau hoàn toàn. |
| **WER / CER / PER / DER** | **WER/CER** = tỷ lệ lỗi từ/ký tự của ASR; **PER** = tỷ lệ lỗi chuỗi âm vị của Wav2Vec2; **DER** (*Diagnosis Error Rate*) = khi đã bắt đúng có lỗi, tỷ lệ đoán sai âm mà thí sinh thực tế phát ra. | Đo độ chính xác của ASR và tầng giải mã âm vị. |
| **TA, TR, FR, FA · FRR & FAR** | Trong MDD: **TA** (đúng→báo đúng), **TR** (sai→bắt đúng lỗi), **FR** (đúng→**báo lỗi oan**), **FA** (sai→**bỏ sót lỗi**). **FRR** = tỷ lệ báo lỗi oan; **FAR** = tỷ lệ bỏ sót lỗi. | FRR cao làm người học mất niềm tin vì nói đúng vẫn bị bôi đỏ; FAR cao làm hệ thống vô tác dụng. |
| **Precision, Recall, F1 & FL-F1** | **Precision** = tỷ lệ báo lỗi thật trong các từ bị bôi đỏ; **Recall** = tỷ lệ lỗi thật tìm được; **F1** = trung bình điều hòa của P và R; **FL-F1** là F1 có nhân trọng số *Functional Load*. | Cân bằng giữa không báo oan và không bỏ sót lỗi quan trọng. |
| **AUC-ROC, PR-AUC & EER** | Chỉ số đo khả năng phân tách âm đúng vs âm sai trên điểm GOP liên tục **không phụ thuộc ngưỡng cắt**; **PR-AUC** mạnh khi lớp lỗi thiểu số; **EER** (*Equal Error Rate*) là điểm mà `FRR = FAR`. | Tách chất lượng mô hình âm học khỏi việc chọn ngưỡng thủ công. |
| **GPE & VDE** | **GPE** (*Gross Pitch Error*) = tỷ lệ khung đo sai cao độ $F_0$ quá 20%; **VDE** (*Voicing Decision Error*) = nhầm khung hữu thanh/vô thanh. | Kiểm tra độ tin cậy của Praat khi âm thanh có nhiễu. |
| **PCC, SRCC, MAE, RMSE, QWK, ICC(2,1)** | **PCC** (tương quan tuyến tính Pearson), **SRCC** (tương quan thứ hạng Spearman), **MAE/RMSE** (sai số tuyệt đối / căn bậc hai trung bình bình phương), **QWK** (Quadratic Weighted Kappa — phạt bậc 2 sai lệch xa), **ICC(2,1)** (tương quan nội lớp kiểm tra cả độ lệch tuyệt đối). | Bộ chỉ số chuẩn cho chấm điểm APA và so sánh với người chấm. |
| **Mean Signed Bias, Score Inflation & SCR** | **Bias** = trung bình $(\hat{y} - y)$ (`> 0` là **Score Inflation** — chấm quá tay). **SCR** (*Score Compression Ratio* = $\sigma(\hat{y})/\sigma(y)$) đo mức độ mô hình bị co cụm về giữa thang điểm (*regression to the mean*). | Phát hiện mô hình "đoán an toàn" quanh B1/B2 hoặc chấm lỏng nhóm yếu. |
| **ECE & Brier Score** | **ECE** (*Expected Calibration Error*) đo độ lệch giữa xác suất tự tin của mô hình với tỷ lệ đúng thực tế; **Brier Score** đo sai số bình phương của xác suất dự báo lớp. | Đánh giá độ tin cậy xác suất khi phân loại thang thứ tự CEFR A2–C1. |
| **IAA (Inter-Rater Agreement) & Human–AI Gap ($\Delta_{\text{human}}$)** | **IAA** là độ đồng thuận giữa 2 giáo viên chấm độc lập cùng một bộ bài; **Human–AI Gap** là khoảng cách giữa độ đồng thuận của AI so với đồng thuận của chính giáo viên. | Xác định "mốc trần thực tế" — AI không thể (và không nên kỳ vọng) vượt vô lý độ nhất quán của con người. |
| **Selective Prediction, Coverage & AURC** | **Selective Prediction (Abstention)** là cơ chế cho phép hệ thống từ chối chấm (`level = None`) khi không đủ bằng chứng. **Coverage** = % bài được chấm; **AURC** (*Area Under Risk–Coverage Curve*) = diện tích dưới đường cong sai số theo độ phủ (*càng nhỏ càng tốt*). | Bắt buộc cho luồng commit `488b675` để đo đồng thời độ phủ và độ chính xác phần được chấm. |
| **Cross-L1 Fairness ($\sigma_{\text{L1}}, \Delta_{\text{L1}}$)** | Độ lệch chuẩn ($\sigma$) và khoảng chênh lớn nhất ($\Delta = \max - \min$) của `F1` và `FRR` giữa 6 nhóm ngôn ngữ mẹ đẻ trong L2-ARCTIC. | Đảm bảo hệ thống công bằng, không thiên vị hay phạt oan riêng một nhóm giọng L1 nào. |
| **Cluster Bootstrap 95% CI, Williams' Test & Permutation Test** | **Cluster Bootstrap** lấy mẫu lại theo cụm *người nói* để ước lượng khoảng tin cậy 95%; **Williams' Test** kiểm định xem chênh lệch giữa 2 hệ số Pearson trên cùng tập test có ý nghĩa thống kê không; **Paired Permutation/Wilcoxon** kiểm định chênh lệch MAE/QWK. | Tránh kết luận cải tiến giả do nhiễu chọn mẫu trên tập test nhỏ/vừa. |

### 8.4. Đánh giá LLM, RAG & Kỹ thuật Hệ thống (LLM/RAG & Engineering)

| Thuật ngữ / Ký hiệu | Giải thích ngắn gọn | Ý nghĩa trực tiếp trong dự án |
| :--- | :--- | :--- |
| **Faithfulness & Groundedness** | **Faithfulness** = mọi nội dung LLM viết ra đều suy luận trung thực từ dữ liệu đầu vào; **Groundedness** = mọi nhận định lỗi đều truy vết được về một bằng chứng âm học cụ thể. | Yêu cầu sống còn cho `local_feedback.py` (Ollama) để không hướng dẫn sai người học. |
| **Hallucination & Contradiction Rate** | **Hallucination** = LLM tự bịa lỗi không có trong audio; **Contradiction Rate** = tỷ lệ câu LLM nói ngược lại số liệu âm học (ví dụ dữ liệu báo giọng phẳng nhưng LLM khen ngữ điệu tốt). | Mục tiêu giữ Contradiction Rate $< 1\%$ và Atomic Faithfulness $\ge 95\%$. |
| **Atomic Fact Verification (FActScore / RAGAS)** | Kỹ thuật tách một đoạn phản hồi dài thành từng mệnh đề sự kiện đơn lẻ (*atomic claims*) rồi đối chiếu từng mệnh đề với bằng chứng gốc (đúng / bịa / mâu thuẫn). | Đánh giá văn bản phản hồi tự do chính xác hơn nhiều so với BLEU/ROUGE. |
| **Evidence Precision / Recall / F1** | **Precision** = tỷ lệ lỗi LLM nêu có thật trong bằng chứng; **Recall** = tỷ lệ lỗi nghiêm trọng trong bằng chứng được LLM nhắc tới; **F1** kết hợp cả hai. | Sửa lỗ hổng của `metrics.py` nơi LLM "im lặng không nêu lỗi nào" vẫn ăn điểm `1.0`. |
| **Test-Retest Consistency & Krippendorff's $\alpha$** | Chạy lặp nhiều lần cùng một đầu vào để đo độ ổn định điểm/nhận xét; **Krippendorff's $\alpha$** là hệ số đồng thuận tổng quát ($\alpha = 1$ là hoàn toàn nhất quán, $\ge 0.85$ đạt chuẩn tin cậy). | Kiểm chứng độ ổn định của LLM khi sinh phản hồi ở nhiệt độ $> 0$. |
| **RAG Triad** | 3 thước đo cho hệ thống truy xuất tri thức (*Retrieval-Augmented Generation*): tài liệu truy xuất có đúng không (**Context Precision/Recall**), câu trả lời có bám tài liệu không (**Faithfulness**), và có trả lời đúng trọng tâm không (**Answer Relevance**). | Dùng khi đối chứng với nhánh RAG (`P3`, `P5`). |
| **G-Eval / LLM-as-a-Judge & 3 loại Bias** | Dùng một LLM làm giám khảo chấm chất lượng phản hồi sư phạm theo rubric + suy luận từng bước (*Chain-of-Thought*). Cần chống 3 thiên lệch: **Self-Preference** (tự chấm cao cho model cùng họ), **Position Bias** (thích phương án đứng trước/sau), và **Verbosity Bias** (thích câu dài dù rỗng). | Luôn phải hiệu chuẩn Judge bằng 30–50 mẫu do người thật chấm (tương quan $\ge 0.75$). |
| **JSON Schema Validity, Fallback Rate, Latency (`p50/p95`) & RTF** | **JSON Validity** = tỷ lệ LLM trả đúng cấu trúc JSON hợp lệ; **Fallback Rate** = tỷ lệ Ollama lỗi/timeout phải rơi về câu mẫu tĩnh; **`p50/p95` Latency** = thời gian phản hồi trung vị và phân vị 95%; **RTF** (*Real-Time Factor*) = thời gian xử lý chia cho độ dài clip audio (`RTF < 0.5` là xử lý nhanh gấp đôi thời gian nói). | Đảm bảo trải nghiệm demo local mượt, ổn định và không treo máy người dùng. |

### 8.5. Thuật ngữ Triển khai Mã nguồn & Kiến trúc Phần mềm (Implementation & Engineering)

| Thuật ngữ / Ký hiệu | Giải thích ngắn gọn | Vị trí & Vai trò cụ thể trong Repo |
| :--- | :--- | :--- |
| **ADR (Architecture Decision Record)** | Tài liệu ngắn ghi lại một quyết định kiến trúc quan trọng, bối cảnh, lựa chọn đã chốt và đánh đổi đi kèm. | `docs/adr/0001-*.md`, `docs/adr/0002-*.md` — giữ ngữ cảnh nhất quán qua nhiều commit. |
| **Implementation Backlog & Tiêu chí Done** | Danh sách các đầu việc kỹ thuật sắp theo thứ tự phụ thuộc, mỗi việc gắn rõ tệp đích và điều kiện nghiệm thu (*Definition of Done*). | Mục 7 của báo cáo này — làm bản đồ triển khai từng bước từ `metrics.py` đến UI. |
| **Contract / Pydantic Schema** | Lớp mô tả cấu trúc dữ liệu chuẩn có tự động kiểm tra kiểu, miền giá trị và chuẩn hóa đầu vào/đầu ra giữa các module. | `src/schemas.py` (`AcousticEvidenceReport`, `WordPronunciationDetail`, `ProsodySummary`, `ExaminerOutput`). |
| **Skeleton / Stub vs. Mock / Fixture** | **Skeleton/Stub** là khung mã nguồn mới khai báo lớp/hàm nhưng chưa hoàn thiện phần xử lý lõi; **Mock/Fixture** là dữ liệu giả lập cố định dùng cho kiểm thử tự động hoặc giao diện mẫu. | `src/lora_scorer/train_lora.py` (skeleton); `tests/mocks/*.json` và `unittest.mock.Mock` trong `tests/` (mock/fixture). |
| **Unit Test & `pytest`** | Bộ kiểm thử tự động xác minh hành vi từng hàm/module nhỏ; chạy lại sau mỗi lần sửa để tránh lỗi hồi quy (*regression*). | `tests/test_contracts_and_metrics.py`, `tests/test_pronunciation_reference.py` (`python -m pytest -q tests`). |
| **Orchestrator / Pipeline** | Lớp điều phối nối tuần tự nhiều bộ xử lý độc lập thành một luồng khép kín từ audio thô ra kết quả cuối. | `AcousticEvidenceBuilder` (`src/acoustic/evidence_builder.py`) và `PronunciationAssessor` (`src/pronunciation.py`). |
| **Quality Gate / Guardrail** | Cổng kiểm tra điều kiện an toàn trước hoặc sau khi suy luận; nếu không đạt sẽ dừng sớm hoặc trả trạng thái chưa đủ dữ liệu thay vì xuất kết quả sai. | `_check_signal()` và điều kiện độ phủ từ trong `src/pronunciation.py`. |
| **Audio Normalization, Resampling, RMS & Clipping** | **Normalization/Resampling** đưa mọi định dạng audio về mono `16 kHz` chuẩn đầu vào model (`FFmpeg`, `resample_poly`); **RMS** đo năng lượng tín hiệu (lọc file quá nhỏ/im lặng); **Clipping** là tín hiệu chạm trần biên độ ($\ge 0.999$) gây méo tiếng. | `_normalize_audio()`, `_check_signal()` (`src/pronunciation.py`) và `_usable_signal()` (`src/acoustic/segmental.py`). |
| **VAD (`vad_filter=True`)** | *Voice Activity Detection* — bộ lọc phát hiện vùng có tiếng nói, loại bỏ khoảng lặng dài và nhiễu nền trước khi ASR giải mã. | Bật mặc định trong `LocalAudioTranscriber` (`src/asr/transcriber.py`). |
| **Sliding Window + Overlap** | Chia tín hiệu dài thành các cửa sổ cố định (10 giây) có phần gối nhau (1,5 giây) khi chạy mạng nơ-ron để không tràn RAM/VRAM và tránh cắt đứt âm vị tại biên cửa sổ. | `_CONTEXT_WINDOW_SAMPLES`, `_CONTEXT_OVERLAP_SAMPLES` trong `src/acoustic/segmental.py`. |
| **Receptive Field, Frame Stride & Frame Center** | Mỗi khung đầu ra của bộ trích xuất CNN trong Wav2Vec2 đại diện cho một đoạn mẫu âm thanh đầu vào (*receptive field*); tính tâm khung (`_frame_center`) và bước nhảy (`_frame_stride`) để ánh xạ chính xác đỉnh âm vị về mốc thời gian giây. | `SegmentalAnalyzer.load_model()` và `analyze_words()` (`src/acoustic/segmental.py`). |
| **Quantization (`int8`) & `torch.inference_mode()`** | **`int8`** nén trọng số mô hình sang số nguyên 8-bit để `faster-whisper` chạy nhanh trên CPU; **`torch.inference_mode()`** tắt lưu đồ thị gradient trong PyTorch nhằm giảm bộ nhớ và tăng tốc suy luận. | `LocalAudioTranscriber` (`src/asr/transcriber.py`) và `_infer_posteriors()` (`src/acoustic/segmental.py`). |
| **Structured Output / JSON Mode** | Ép mô hình ngôn ngữ chỉ sinh chuỗi JSON hợp lệ theo lược đồ (*JSON Schema*) quy định sẵn trong request, giúp phân tích kết quả an toàn bằng code. | Trường `format` gửi tới Ollama trong `src/llm/local_feedback.py` và `response_format` trong `src/llm/groq_examiner.py`. |
| **Loopback HTTP API (`127.0.0.1:11434`), Timeout & Graceful Fallback** | Gọi dịch vụ Ollama cục bộ qua cổng nội bộ máy (`localhost`) có giới hạn thời gian chờ; nếu dịch vụ tắt hoặc quá hạn, hệ thống tự chuyển mượt (**Fallback**) sang câu gợi ý dự phòng thay vì báo lỗi sập app. | `_ollama_practice()` và `generate_feedback()` (`src/llm/local_feedback.py`). |
| **Streamlit Session State, Cache & Content Hash (`sha256`)** | `st.session_state` giữ kết quả phân tích giữa các lần người dùng tương tác UI; băm `sha256` nội dung audio để nhận diện clip đã chấm, tránh chạy lại model khi người dùng bấm nghe lại từng từ. | `render_live()` và `load_mock_bundle()` (`app/streamlit_app.py`). |
| **Checkpoint Weights & JSONL Resume** | Tệp lưu trọng số đã huấn luyện (`.pt`, `.safetensors`, `.npz`, adapter LoRA); **JSONL Resume** ghi kết quả từng mẫu theo từng dòng để nếu quá trình benchmark bị ngắt có thể chạy tiếp mà không mất tiến độ. | `outputs/si_baseline/weights.npz`, `notebooks/04` (`regression_head.pt`, `lora_adapter/`), `src/eval/run_experiments.py`. |
| **Smoke Test (`SMOKE = True/False`)** | Lượt chạy thử nhanh trên tập rất nhỏ (1 epoch, vài chục clip) để kiểm tra đường ống dữ liệu, kích thước tensor và bước lưu file hoạt động trơn tru trước khi chạy benchmark đầy đủ trên GPU. | Biến `SMOKE` trong `notebooks/04_pytorch_wavlm_pronunciation.ipynb`. |
| **Masked Mean Pooling & `SmoothL1Loss`** | Khi các clip trong một batch có độ dài khác nhau và được đệm 0 (*padding*), **Masked Mean Pooling** chỉ tính trung bình trên các khung thật; **SmoothL1Loss** (Huber) giảm tác động của mẫu ngoại lai (*outlier*) hơn MSE nhưng vẫn mượt quanh 0. | Lớp `Scorer` và vòng lặp huấn luyện trong `notebooks/04_pytorch_wavlm_pronunciation.ipynb`. |

---

## 9. Hệ thống Công thức Chi tiết các Chỉ số Đánh giá (Phục vụ Viết Báo cáo)

Mục này trình bày đầy đủ công thức toán học, định nghĩa ký hiệu, miền giá trị và chiều tối ưu ($\uparrow$ càng cao càng tốt, $\downarrow$ càng thấp càng tốt) cho toàn bộ 7 tầng chỉ số đánh giá để có thể trích dẫn trực tiếp vào báo cáo nghiên cứu / đồ án.

---

### 9.1. Nhóm A — Tiền xử lý Nói Tự do (Unscripted ASR & Alignment)

1. **Word Error Rate (`WER` $\downarrow$) & Content-Word WER (`CW-WER` $\downarrow$):**
   Với chuỗi từ chuẩn tham chiếu có độ dài $N_{\text{ref}}$, số lỗi thay thế $S$, lược bỏ $D$, chèn thêm $I$ thu được bằng thuật toán khoảng cách Levenshtein:
   $$\text{WER} = \frac{S + D + I}{N_{\text{ref}}}$$
   Khi lọc chỉ giữ lại tập **từ nội dung** (*content words*: danh, động, tính, trạng từ), ta thu được $\text{CW-WER}$ phản ánh trực tiếp độ dễ hiểu (*intelligibility*). Tương tự, tính ở mức ký tự ta có $\text{CER}$.

2. **ASR Over-Correction Rate (`OCR` $\downarrow$):**
   Gọi $\mathcal{M}_{\text{true}}$ là tập các từ bị phát âm sai thật (do người gán nhãn xác nhận), và $\hat{w}_j, c_j$ lần lượt là từ và độ tin cậy do ASR trả về với ngưỡng $\tau$ (ví dụ $\tau = 0.80$):
   $$\text{OCR} = \frac{\left|\{ j \in \mathcal{M}_{\text{true}} : \hat{w}_j = w_j^{\text{canon}} \;\land\; c_j \ge \tau \}\right|}{|\mathcal{M}_{\text{true}}|}$$
   Miền giá trị $[0, 1]$: cho biết tỷ lệ lỗi phát âm thật bị ASR tự "chữa" thành từ đúng với độ tự tin cao.

3. **Word Boundary Alignment Shift ($\Delta t_{\text{word}}$ $\downarrow$, đơn vị ms):**
   Với mỗi từ khớp $j \in \{1, \dots, M\}$ có mốc thời gian chuẩn $[t_{j,\text{start}}, t_{j,\text{end}}]$ và mốc dự đoán $[\hat{t}_{j,\text{start}}, \hat{t}_{j,\text{end}}]$:
   $$\Delta t_j = \frac{|\hat{t}_{j,\text{start}} - t_{j,\text{start}}| + |\hat{t}_{j,\text{end}} - t_{j,\text{end}}|}{2} \times 1000 \;\; (\text{ms})$$
   Báo cáo phân vị trung vị (`p50`) và phân vị 90 (`p90`) trên toàn bộ từ khớp.

---

### 9.2. Nhóm B — Phát hiện & Chẩn đoán Lỗi Âm vị (MDD & Multi-L1 Fairness)

Xét ma trận nhầm lẫn mức âm vị với 4 đại lượng: **TA** (*True Acceptance*: đọc đúng, máy báo đúng), **TR** (*True Rejection*: đọc sai, máy bắt đúng lỗi — lớp dương tính), **FR** (*False Rejection*: đọc đúng, máy báo lỗi oan), **FA** (*False Acceptance*: đọc sai, máy bỏ sót). Trong tập **TR**, chia tiếp thành **CD** (*Correct Diagnosis*: chẩn đoán đúng âm thực tế) và **DE** (*Diagnosis Error*: chẩn đoán sai âm thực tế).

1. **Phoneme Error Rate (`PER` $\downarrow$):**
   $$\text{PER} = \frac{\sum_{u=1}^{U} \text{Levenshtein}(P_u^{\text{ref}}, P_u^{\text{hyp}})}{\sum_{u=1}^{U} |P_u^{\text{ref}}|}$$
   trong đó $P_u^{\text{ref}}$ và $P_u^{\text{hyp}}$ là chuỗi âm vị IPA chuẩn và chuỗi giải mã của câu $u$.

2. **Bộ chỉ số MDD cơ bản:**
   $$\text{FRR} = \frac{\text{FR}}{\text{TA} + \text{FR}} \;(\downarrow), \qquad \text{FAR} = \frac{\text{FA}}{\text{FA} + \text{TR}} \;(\downarrow)$$
   $$\text{Precision} = \frac{\text{TR}}{\text{TR} + \text{FR}} \;(\uparrow), \qquad \text{Recall} = \frac{\text{TR}}{\text{TR} + \text{FA}} \;(\uparrow)$$
   $$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} \;(\uparrow), \qquad \text{DetAcc} = \frac{\text{TA} + \text{TR}}{\text{TA} + \text{TR} + \text{FR} + \text{FA}} \;(\uparrow)$$
   $$\text{DER} = \frac{\text{DE}}{\text{CD} + \text{DE}} \;(\downarrow)$$

3. **Recall theo từng loại lỗi & đặc thù tiếng Việt (`Del-Recall`, `Final-Del Recall`, `Cluster Recall` $\uparrow$):**
   Gọi $\mathcal{E}_{\text{type}}$ là tập các lỗi thật thuộc nhóm cần đo (ví dụ: lược phụ âm cuối *final consonant deletion* hoặc rút gọn cụm phụ âm *cluster reduction*):
   $$\text{Recall}_{\text{type}} = \frac{\left|\{ e \in \mathcal{E}_{\text{type}} : \text{hệ thống phát hiện đúng lỗi } e \}\right|}{|\mathcal{E}_{\text{type}}|}$$

4. **Functional-Load-Weighted F1 (`FL-F1` $\uparrow$):**
   Gán trọng số tải chức năng $w_k \in \{1.0 \text{ (High)},\; 0.5 \text{ (Medium)},\; 0.1 \text{ (Low/Accent)}\}$ cho từng âm vị/vị trí $k$:
   $$\text{FL-P} = \frac{\sum_{k \in \text{TR}} w_k}{\sum_{k \in \text{TR}} w_k + \sum_{k \in \text{FR}} w_k}, \qquad \text{FL-R} = \frac{\sum_{k \in \text{TR}} w_k}{\sum_{k \in \text{TR}} w_k + \sum_{k \in \text{FA}} w_k}$$
   $$\text{FL-F1} = \frac{2 \cdot \text{FL-P} \cdot \text{FL-R}}{\text{FL-P} + \text{FL-R}}$$

5. **Chỉ số không phụ thuộc ngưỡng trên điểm GOP liên tục (`AUC-ROC` $\uparrow$, `PR-AUC` $\uparrow$, `EER` $\downarrow$):**
   Với điểm bất thường $s_k = -\text{GOP}_k$ và ngưỡng quét $\theta$:
   $$\text{TPR}(\theta) = \frac{\text{TR}(\theta)}{\text{TR}(\theta) + \text{FA}(\theta)}, \qquad \text{FPR}(\theta) = \frac{\text{FR}(\theta)}{\text{TA}(\theta) + \text{FR}(\theta)}$$
   $$\text{AUC-ROC} = \int_0^1 \text{TPR}\big(\text{FPR}^{-1}(u)\big)\,du, \qquad \text{PR-AUC} = \int_0^1 \text{Precision}\big(\text{Recall}^{-1}(r)\big)\,dr$$
   $$\text{EER} = \text{FRR}(\theta^*) \quad \text{tại } \theta^* \text{ thỏa } \text{FRR}(\theta^*) = \text{FAR}(\theta^*)$$

6. **Cross-L1 Fairness ($\sigma_{\text{L1}}$ $\downarrow$, $\Delta_{\text{L1}}$ $\downarrow$):**
   Với $G$ nhóm ngôn ngữ mẹ đẻ ($G = 6$ trong L2-ARCTIC) và chỉ số $m_g \in \{\text{F1}_g, \text{FRR}_g\}$ của từng nhóm $g$:
   $$\bar{m}_{\text{L1}} = \frac{1}{G}\sum_{g=1}^{G} m_g, \qquad \sigma_{\text{L1}} = \sqrt{\frac{1}{G}\sum_{g=1}^{G} (m_g - \bar{m}_{\text{L1}})^2}, \qquad \Delta_{\text{L1}} = \max_{g} m_g - \min_{g} m_g$$

---

### 9.3. Nhóm C — Siêu đoạn tính (Suprasegmental & Acoustic Feature Metrics)

1. **Vocalic / Syllabic `nPVI` (Grabe & Low, 2002):**
   Với chuỗi độ dài $m$ khoảng nguyên âm (hoặc âm tiết) liên tiếp $d_1, d_2, \dots, d_m$:
   $$\text{nPVI} = \frac{100}{m - 1} \sum_{k=1}^{m-1} \left| \frac{d_k - d_{k+1}}{(d_k + d_{k+1})/2} \right|$$
   *(Lưu ý: Tiếng Anh thường có Vocalic nPVI cao ~55–70, khác biệt rõ với nhịp đều từng âm tiết.)*

2. **Chuẩn hóa Cao độ sang Semitone (`st`) & Độ biến thiên Ngữ điệu:**
   Với tập $T$ khung hữu thanh có tần số cơ bản $f_t > 0$ và trung bình $\bar{f} = \frac{1}{T}\sum_{t=1}^{T} f_t$:
   $$s_t = 12 \log_2\!\left(\frac{f_t}{\bar{f}}\right), \qquad \sigma_{st} = \sqrt{\frac{1}{T}\sum_{t=1}^{T} (s_t - \bar{s})^2}, \qquad \text{Range}_{st} = Q_{0.95}(s) - Q_{0.05}(s)$$

3. **Chất lượng trích xuất $F_0$ (`GPE` $\downarrow$, `VDE` $\downarrow$):**
   $$\text{GPE} = \frac{\left|\{ t \in \mathcal{V}_{\text{both}} : |\hat{f}_t - f_t| > 0.20 \, f_t \}\right|}{|\mathcal{V}_{\text{both}}|}, \qquad \text{VDE} = \frac{N_{v \to u} + N_{u \to v}}{N_{\text{frames}}}$$
   trong đó $\mathcal{V}_{\text{both}}$ là tập khung hữu thanh ở cả chuẩn và dự đoán; $N_{v \to u}, N_{u \to v}$ là số khung nhầm hữu thanh↔vô thanh.

4. **Word Stress Detection (`Macro-F1` $\uparrow$):**
   Gồm 2 lớp (*đúng trọng âm* vs *sai trọng âm* trên từ $\ge 2$ âm tiết):
   $$\text{Macro-F1} = \frac{1}{C}\sum_{c=1}^{C} F_{1,c}$$

---

### 9.4. Nhóm D — Chấm điểm Phát âm (APA Regression, Ordinal CEFR & Calibration)

Gọi $y = (y_1, \dots, y_N)$ là điểm người chấm (ground truth) và $\hat{y} = (\hat{y}_1, \dots, \hat{y}_N)$ là điểm hệ thống dự đoán trên $N$ mẫu (hoặc $N$ thí sinh), với trung bình $\bar{y}, \bar{\hat{y}}$.

1. **Pearson Correlation Coefficient (`PCC` $\uparrow$, miền $[-1, 1]$):**
   $$r = \frac{\sum_{i=1}^{N} (y_i - \bar{y})(\hat{y}_i - \bar{\hat{y}})}{\sqrt{\sum_{i=1}^{N} (y_i - \bar{y})^2}\;\sqrt{\sum_{i=1}^{N} (\hat{y}_i - \bar{\hat{y}})^2}}$$

2. **Spearman Rank Correlation (`SRCC` $\uparrow$, miền $[-1, 1]$):**
   Áp dụng công thức Pearson trên vector thứ hạng $R(y_i)$ và $R(\hat{y}_i)$; khi không có giá trị trùng hạng:
   $$\rho = 1 - \frac{6\sum_{i=1}^{N} \big(R(y_i) - R(\hat{y}_i)\big)^2}{N(N^2 - 1)}$$

3. **Sai số tuyệt đối & bình phương (`MAE` $\downarrow$, `MSE` $\downarrow$, `RMSE` $\downarrow$):**
   $$\text{MAE} = \frac{1}{N}\sum_{i=1}^{N} |\hat{y}_i - y_i|, \qquad \text{MSE} = \frac{1}{N}\sum_{i=1}^{N} (\hat{y}_i - y_i)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}$$

4. **Quadratic Weighted Kappa (`QWK` $\uparrow$, miền $[-1, 1]$):**
   Rời rạc hóa điểm về $K$ mức thứ tự nguyên $\{0, 1, \dots, K-1\}$ (ví dụ $K=4$ cho CEFR A2–C1; $K=19$ cho IELTS 0–9 bước 0.5; $K=11$ cho SpeechOcean762 0–10). Gọi $O_{ij}$ là ma trận quan sát, $E_{ij} = \frac{1}{N}\big(\sum_b O_{ib}\big)\big(\sum_a O_{aj}\big)$ là ma trận kỳ vọng độc lập, và trọng số phạt bậc 2 $w_{ij} = \frac{(i - j)^2}{(K - 1)^2}$:
   $$\kappa_w = 1 - \frac{\sum_{i=0}^{K-1}\sum_{j=0}^{K-1} w_{ij}\, O_{ij}}{\sum_{i=0}^{K-1}\sum_{j=0}^{K-1} w_{ij}\, E_{ij}}$$

5. **Intraclass Correlation Coefficient `ICC(2,1)` ($\uparrow$, Two-way random, single measure, absolute agreement):**
   Với $n = N$ đối tượng và $k = 2$ nguồn chấm (người và máy), tính tổng bình phương trung bình hàng $MS_R$, cột $MS_C$ và sai số $MS_E$ từ bảng ANOVA hai chiều:
   $$\text{ICC}(2,1) = \frac{MS_R - MS_E}{MS_R + (k - 1)MS_E + \frac{k(MS_C - MS_E)}{n}}$$

6. **Exact Agreement (`Exact%` $\uparrow$) & Adjacent Agreement (`Adj%` $\uparrow$):**
   $$\text{Exact} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = y_i), \qquad \text{Adj}_\delta = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(|\hat{y}_i - y_i| \le \delta)$$
   với $\delta = 0.5$ cho IELTS Band, $\delta = 1.0$ cho SpeechOcean762, hoặc $\delta = 1$ bậc cho CEFR A2–C1 (và tỷ lệ sai nặng $\text{Off-by-2+} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}(|\hat{y}_i - y_i| \ge 2)$).

7. **Mean Signed Bias (lý tưởng $\approx 0$) & Score Compression Ratio (`SCR`, lý tưởng $\approx 1$):**
   $$\text{Bias} = \frac{1}{N}\sum_{i=1}^{N} (\hat{y}_i - y_i), \qquad \text{SCR} = \frac{\sigma(\hat{y})}{\sigma(y)} = \frac{\sqrt{\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i - \bar{\hat{y}})^2}}{\sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i - \bar{y})^2}}$$

8. **Hiệu chỉnh Xác suất CEFR (`ECE` $\downarrow$, `Multi-class Brier Score` $\downarrow$):**
   Khi mô hình xuất phân phối xác suất $\hat{p}_i = (\hat{p}_{i,1}, \dots, \hat{p}_{i,K})$ cho $K=4$ lớp CEFR, chia độ tự tin $\hat{c}_i = \max_k \hat{p}_{i,k}$ vào $M$ khoảng $B_1, \dots, B_M$:
   $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N}\,\big|\text{acc}(B_m) - \text{conf}(B_m)\big|, \qquad \text{Brier} = \frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K} \big(\hat{p}_{i,k} - \mathbb{I}(y_i = k)\big)^2$$

9. **Human–AI Gap ($\Delta_{\text{human}}$, càng gần $0$ càng tốt):**
   $$\Delta_{\text{human}}(M) = M(\hat{y}_{\text{AI}}, y_{\text{consensus}}) - M(y_{\text{Human A}}, y_{\text{Human B}})$$
   trong đó $M \in \{\text{PCC}, \text{QWK}, \text{ICC}(2,1), \text{Adj}_{0.5}\}$.

---

### 9.5. Nhóm E — Đánh giá Chọn lọc (Selective Prediction / Abstention)

Gọi $g(x_i) \in \{0, 1\}$ là hàm cổng chấp nhận chấm ($g(x_i) = 1$ khi gán mức CEFR, $g(x_i) = 0$ khi trả `level = None`), và $\ell(y_i, \hat{y}_i)$ là hàm tổn thất (ví dụ $|\hat{y}_i - y_i|$ cho MAE hoặc $\mathbb{I}(\hat{y}_i \ne y_i)$ cho lỗi phân lớp):

1. **Coverage ($c$ $\uparrow$) & Selective Risk ($\hat{R}$ $\downarrow$):**
   $$c = \frac{1}{N}\sum_{i=1}^{N} g(x_i), \qquad \hat{R}(f, g) = \frac{\sum_{i=1}^{N} g(x_i)\,\ell(y_i, \hat{y}_i)}{\sum_{i=1}^{N} g(x_i)}$$

2. **Area Under Risk–Coverage Curve (`AURC` $\downarrow$):**
   Sắp xếp các mẫu theo điểm độ tin cậy/độ phủ $\kappa(x_i)$ **giảm dần** ($\kappa_{(1)} \ge \kappa_{(2)} \ge \dots \ge \kappa_{(N)}$). Với mỗi mức phủ $c_k = k / N$ ($k = 1, \dots, N$), tính rủi ro tích lũy $\hat{R}(c_k) = \frac{1}{k}\sum_{j=1}^{k} \ell_{(j)}$:
   $$\text{AURC} = \frac{1}{N}\sum_{k=1}^{N} \hat{R}(c_k) = \frac{1}{N}\sum_{k=1}^{N} \left(\frac{1}{k}\sum_{j=1}^{k} \ell_{(j)}\right)$$
   *(Mẹo báo cáo: vẽ đường cong $\hat{R}(c_k)$ theo $c_k$ và so sánh thêm với **E-AURC** $= \text{AURC} - \text{AURC}_{\text{oracle}}$ để tách lỗi xếp hạng độ tin cậy khỏi lỗi mô hình.)*

3. **Abstention Precision / Recall / F1 ($\uparrow$):**
   Gọi $a_i = \mathbb{I}(\text{clip } i \text{ thật sự không đủ chất lượng để chấm})$ và $\hat{a}_i = 1 - g(x_i)$:
   $$P_{\text{abs}} = \frac{\sum_i \hat{a}_i a_i}{\sum_i \hat{a}_i}, \qquad R_{\text{abs}} = \frac{\sum_i \hat{a}_i a_i}{\sum_i a_i}, \qquad F_{1,\text{abs}} = \frac{2 P_{\text{abs}} R_{\text{abs}}}{P_{\text{abs}} + R_{\text{abs}}}$$

---

### 9.6. Nhóm F — Đánh giá Thành phần LLM & RAG

1. **Strict Structured Evidence Precision, Recall & F1 ($\uparrow$):**
   Gọi $\mathcal{E}_{\text{LLM}}$ là tập các mục bằng chứng LLM trích dẫn, $\mathcal{E}_{\text{ac}}^{\text{sig}}$ là tập các lỗi âm học mức *High/Medium* trong `AcousticEvidenceReport`, và hàm khớp chặt $\text{match}(e, a) = 1$ khi và chỉ khi khớp đồng thời `(word, error_type/category, expected/spoken IPA, |t_LLM - t_ac| <= 0.15s)`:
   $$P_{\text{ev}} = \frac{|\{ e \in \mathcal{E}_{\text{LLM}} : \exists a \in \mathcal{E}_{\text{ac}},\; \text{match}(e, a) \}|}{|\mathcal{E}_{\text{LLM}}|}, \qquad R_{\text{ev}} = \frac{|\{ a \in \mathcal{E}_{\text{ac}}^{\text{sig}} : \exists e \in \mathcal{E}_{\text{LLM}},\; \text{match}(e, a) \}|}{|\mathcal{E}_{\text{ac}}^{\text{sig}}|}$$
   $$F_{1,\text{ev}} = \frac{2\,P_{\text{ev}}\,R_{\text{ev}}}{P_{\text{ev}} + R_{\text{ev}}}$$
   *(Quy ước biên: nếu $|\mathcal{E}_{\text{ac}}^{\text{sig}}| > 0$ nhưng $|\mathcal{E}_{\text{LLM}}| = 0$ thì $R_{\text{ev}} = 0$ và $F_{1,\text{ev}} = 0$, chấm dứt lỗi thưởng 1.0 cho phản hồi im lặng.)*

2. **Atomic Fact Faithfulness (`FActScore / RAGAS` $\uparrow$), Hallucination Rate ($\downarrow$) & Contradiction Rate ($\downarrow$):**
   Tách văn bản phản hồi thành $C$ mệnh đề nguyên tử (*atomic claims*), phân loại thành $C_{\text{sup}}$ (*Supported*), $C_{\text{unsup}}$ (*Unsupported*), $C_{\text{contra}}$ (*Contradicted*), với $C = C_{\text{sup}} + C_{\text{unsup}} + C_{\text{contra}}$:
   $$\text{Faithfulness} = \frac{C_{\text{sup}}}{C}, \qquad \text{Hallucination} = \frac{C_{\text{unsup}} + C_{\text{contra}}}{C}, \qquad \text{Contradiction} = \frac{C_{\text{contra}}}{C}$$

3. **Test-Retest Consistency (`Mean Std` $\downarrow$, `Krippendorff's α` $\uparrow$):**
   Chạy lặp $K$ lần trên $N$ mẫu, thu ma trận điểm $S \in \mathbb{R}^{N \times K}$:
   $$\bar{\sigma} = \frac{1}{N}\sum_{i=1}^{N} \sqrt{\frac{1}{K - 1}\sum_{r=1}^{K} (S_{i,r} - \bar{S}_i)^2}$$
   Với thang đo khoảng (*interval metric*), bất đồng quan sát $D_o$ và bất đồng kỳ vọng $D_e$:
   $$D_o = \frac{2}{N K (K - 1)} \sum_{i=1}^{N} \sum_{1 \le r < r' \le K} (S_{i,r} - S_{i,r'})^2, \qquad D_e = \frac{2}{NK(NK - 1)} \sum_{u < v} (s_u - s_v)^2 = 2\,\text{Var}_{\text{ddof}=1}(S)$$
   $$\alpha = 1 - \frac{D_o}{D_e}$$

4. **RAG Retrieval Metrics (`Rubric Recall@k` $\uparrow$, `Context Precision@k` $\uparrow$):**
   $$\text{Recall@}k = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\left(\exists d \in \mathcal{R}_k(i) : |b(d) - y_i| \le 0.5\right), \qquad \text{Precision@}k = \frac{1}{N}\sum_{i=1}^{N} \frac{|\mathcal{R}_k(i) \cap \mathcal{R}_{\text{rel}}(i)|}{k}$$

5. **G-Eval / LLM-as-a-Judge Score ($\uparrow$) & Pairwise Win-Rate (chống Position Bias):**
   Với xác suất token $p(s)$ cho từng mức điểm $s \in \{1, 2, 3, 4, 5\}$ trên tiêu chí $c$:
   $$\text{G-Eval}_c = \sum_{s=1}^{5} s \cdot p(s)$$
   Khi chấm đối đầu A vs. B bằng 2 lượt hoán đổi vị trí $(A, B)$ và $(B, A)$, A chỉ tính thắng trên mẫu $i$ khi thắng nhất quán cả hai lượt:
   $$\text{WinRate}(A > B) = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\left(\text{Judge}_i(A, B) = A \;\land\; \text{Judge}_i(B, A) = A\right)$$

---

### 9.7. Nhóm G — Kiểm định Ý nghĩa Thống kê & Chỉ số Kỹ thuật Hệ thống

1. **Cluster / Speaker Paired Bootstrap 95% Confidence Interval:**
   Gọi tập $S$ thí sinh độc lập trong tập test. Lặp $B$ lần ($B = 1000\text{–}2000$): ở mỗi lần $b$, lấy mẫu có hoàn lại $S$ thí sinh (giữ nguyên toàn bộ clip thuộc mỗi thí sinh được chọn) để tính chênh lệch metric $\Delta^{(b)} = M(\hat{y}_B^{(b)}, y^{(b)}) - M(\hat{y}_A^{(b)}, y^{(b)})$:
   $$\text{CI}_{95\%} = \left[ Q_{0.025}\!\left(\{\Delta^{(b)}\}_{b=1}^{B}\right),\; Q_{0.975}\!\left(\{\Delta^{(b)}\}_{b=1}^{B}\right) \right]$$
   Cải thiện có ý nghĩa thống kê ở mức $\alpha = 0.05$ khi khoảng $\text{CI}_{95\%}$ không chứa $0$.

2. **Williams' Test (Kiểm định chênh lệch 2 hệ số Pearson phụ thuộc trên cùng tập test):**
   So sánh $H_0: r_{yA} = r_{yB}$ với $r_{AB} = \text{PCC}(\hat{y}_A, \hat{y}_B)$ trên $N$ mẫu (bậc tự do $df = N - 3$):
   $$|R| = 1 - r_{yA}^2 - r_{yB}^2 - r_{AB}^2 + 2\,r_{yA}\,r_{yB}\,r_{AB}, \qquad \bar{r} = \frac{r_{yA} + r_{yB}}{2}$$
   $$t = (r_{yA} - r_{yB})\,\sqrt{\frac{(N - 1)(1 + r_{AB})}{2\left(\frac{N - 1}{N - 3}\right)|R| + \bar{r}^2 (1 - r_{AB})^3}} \sim t_{N-3}$$

3. **Paired Permutation Test (cho $\Delta \text{MAE}$ hoặc $\Delta \text{QWK}$):**
   Với sai số từng mẫu/thí sinh $d_i = \ell(\hat{y}_{A,i}, y_i) - \ell(\hat{y}_{B,i}, y_i)$ và chênh lệch quan sát $\Delta_{\text{obs}} = \frac{1}{N}\sum_i d_i$, thực hiện $B$ lần đảo dấu ngẫu nhiên $s_i^{(b)} \in \{-1, +1\}$:
   $$p = \frac{1 + \sum_{b=1}^{B} \mathbb{I}\!\left(\left|\frac{1}{N}\sum_{i=1}^{N} s_i^{(b)} d_i\right| \ge |\Delta_{\text{obs}}|\right)}{B + 1}$$

4. **Chỉ số Kỹ thuật Vận hành (Local Engineering Metrics):**
   $$\text{RTF} = \frac{T_{\text{process}}}{T_{\text{audio}}} \;(\downarrow), \qquad \text{JSON Validity} = \frac{N_{\text{valid}}}{N_{\text{total}}} \;(\uparrow), \qquad \text{Fallback Rate} = \frac{N_{\text{fallback}}}{N_{\text{LLM calls}}} \;(\downarrow)$$
   Báo cáo thêm phân vị độ trễ $Q_{0.50}(T_{\text{process}})$ (`p50`) và $Q_{0.95}(T_{\text{process}})$ (`p95`) tách riêng theo từng chặng (`FFmpeg`, `ASR`, `Segmental`, `Prosody`, `Scorer`, `Ollama`).
