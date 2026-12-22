# Hướng nghiên cứu 2: Thay thế tầng nhận diện âm vị bằng `KoelLabs/xlsr-english-01` (Speech2IPA đa miền)

- **Ngày lập:** 22/12/2026
- **Mô hình trung tâm:** [KoelLabs/xlsr-english-01](https://huggingface.co/KoelLabs/xlsr-english-01) (Hugging Face Hub)
- **Tài liệu liên quan:** [pronunciation-experiments.md](../../pronunciation-experiments.md) · [approach-1-ctc-gop-word-calibrator.md](approach-1-ctc-gop-word-calibrator.md) · [pronunciation-research-report.md](pronunciation-research-report.md)
- **Mục tiêu:** Đánh giá khả năng dùng mô hình **Speech2IPA** tiền huấn luyện đa miền (`KoelLabs/xlsr-english-01`) thay thế cho `facebook/wav2vec2-lv-60-espeak-cv-ft` và `l2_arctic_ctc` nhằm giảm mạnh **domain shift từ read speech sang spontaneous speech** trên **Speak & Improve (S&I)** và nâng chất lượng bằng chứng âm vị cho **Demo Local**.

---

## 1. Phân tích kỹ thuật mô hình `KoelLabs/xlsr-english-01`

### 1.1. Thông số cốt lõi
| Thuộc tính | Chi tiết đã xác minh |
| :--- | :--- |
| **Kiến trúc & Quy mô** | Meta **XLS-R** (Wav2Vec2 CTC), quy mô ~**300M tham số** (~1,18 GB) — chạy thoải mái trên **RTX 4060 (8 GB VRAM)** cục bộ và Kaggle GPU. |
| **Đầu ra & Từ vựng** | **Speech2IPA** với bảng **79 ký hiệu IPA chuẩn hóa**, tương thích chuẩn `AutoModelForCTC` & `AutoProcessor` của Hugging Face `transformers`. |
| **Dữ liệu huấn luyện (~41 giờ, 7 tập dữ liệu)** | Kết hợp cả giọng bản xứ, **nói tự do hội thoại**, giọng L2 đa accent và giọng khiếm khuyết: **TIMIT**, **Buckeye** (*spontaneous conversational English*), **L2-ARCTIC**, **EpaDB**, **SpeechOcean**, **DoReCo**, **PSST**. |
| **Chiến lược huấn luyện** | *Curriculum learning*: XLS-R SSL → đa ngôn ngữ ASR → tinh chỉnh G2P → tinh chỉnh trên dữ liệu gán nhãn âm vị thủ công (xử lý thống nhất ký hiệu IPA giữa 7 tập). |
| **Giấy phép (License)** | **`AGPL-3.0`** (phù hợp hoàn toàn cho nghiên cứu học thuật & đồ án; lưu ý điều khoản copyleft nếu triển khai dịch vụ thương mại). |

### 1.2. Vì sao mô hình này đặc biệt phù hợp với bài toán của dự án?
1. **Giải quyết trực diện điểm nghẽn `Read → Spontaneous Domain Shift`:** Khác với `l2_arctic_ctc` (chỉ học trên câu đọc chậm L2-ARCTIC) và `wav2vec2-lv-60-espeak-cv-ft` (chủ yếu CommonVoice đọc câu), `KoelLabs/xlsr-english-01` đã được huấn luyện trực tiếp trên **Buckeye** (lời nói hội thoại tự nhiên đầy nối âm và biến thể rút gọn) kết hợp **3 bộ dữ liệu L2** (`L2-ARCTIC`, `EpaDB`, `SpeechOcean`).
2. **Không cần xử lý dữ liệu hay train lại:** Có thể lắp trực tiếp vào [src/acoustic/segmental.py](../../src/acoustic/segmental.py) (chỉ cần ánh xạ bảng 79 ký hiệu IPA của model về bảng âm vị tiếng Anh chuẩn + `CMUdict`/UK).
3. **Thế mạnh đối chứng khoa học sạch trên S&I:** Tập **Speak & Improve (S&I)** **không nằm trong 7 bộ dữ liệu huấn luyện** của `KoelLabs/xlsr-english-01`, nên mọi kết quả đánh giá trên S&I đều là **zero-shot out-of-domain hoàn toàn sạch (0% data leakage)**.

### 1.3. Cảnh báo khoa học bắt buộc (Chống Data Leakage)
- **KHÔNG dùng `L2-ARCTIC` hay `SpeechOcean762` làm bài kiểm thử zero-shot cho `KoelLabs/xlsr-english-01`:** Vì hai tập này đã nằm trong tập huấn luyện 41 giờ của mô hình; nếu đo `PER` hay `MDD F1` trên `L2-ARCTIC` sẽ bị rò rỉ dữ liệu (*in-distribution / potential overlap*) và không công bằng khi so với `l2_arctic_ctc` (tách người nói nghiêm ngặt).
- **Kênh so sánh công bằng duy nhất giữa 3 mô hình:** Tập **Speak & Improve (S&I)** (`100 clip seed=42` và `3.883 clip`) + bộ **36 đoạn WAV nghe kiểm định thủ công** (`listening_checklist.csv`) — nơi cả ba mô hình (`wav2vec2-lv-60`, `l2_arctic_ctc`, `KoelLabs/xlsr-english-01`) đều **chưa từng thấy dữ liệu**.

---

## 2. Kế hoạch Nghiên cứu & Tích hợp (4 Giai đoạn)

### Giai đoạn 1 — Khảo sát Tokenizer & Ánh xạ 79 ký hiệu IPA (~30 phút)
1. Tải `AutoProcessor.from_pretrained("KoelLabs/xlsr-english-01")` và `AutoModelForCTC.from_pretrained("KoelLabs/xlsr-english-01")` trong `.venv` (RTX 4060).
2. Xuất toàn bộ danh sách 79 token của tokenizer và lập **bảng ánh xạ IPA chuẩn hóa** (mapping sang cùng không gian âm vị với `CMUdict` + biến thể UK/allophone trong `src/acoustic/segmental.py`):
   - Kiểm tra cách model ký hiệu nguyên âm đôi (*diphthongs*: `aɪ, eɪ, oʊ, aʊ, ɔɪ`), phụ âm tắc-xát (`tʃ, dʒ`), âm dài (`ː`), âm rhotic (`ɹ, ɚ, ɝ`), schwa (`ə`), flap (`ɾ`), glottal stop (`ʔ`) và token khoảng trắng / `pad_token_id`.
   - Đảm bảo **không có lỗi lệch phone-set** (bài học từ thực nghiệm TN3 trước đó) bằng cách kiểm tra thủ công trên 10 câu mẫu rõ giọng (kiểm tra `PER` trên giọng đọc chuẩn phải $< 10\%$).

### Giai đoạn 2 — Benchmark đối chứng sạch trên Speak & Improve (100 clip `seed=42`)
Chạy đúng cùng quy trình căn biên cưỡng bức (`facebook/wav2vec2-base-960h` trên transcript thủ công) và cùng bộ 100 clip `seed = 42` để so sánh công bằng 1-đối-1:

| Cấu hình đối chứng (100 clip S&I `seed=42`) | Loại mô hình | Kích thước | Cách chấm điểm | Chỉ số đo |
| :--- | :--- | :---: | :--- | :--- |
| **M0:** `facebook/wav2vec2-lv-60-espeak-cv-ft` | Pre-trained CommonVoice | ~315M | `edit_ratio` & `GOP Margin` | `AP`, `Precision`, `Recall`, `FP` |
| **M1:** `l2_arctic_ctc` (epoch 9) *(đã có)* | Tự fine-tune L2-ARCTIC | ~95M | `edit_ratio` *(AP = 2,08%)* & `GOP Margin` | `AP`, `Precision`, `Recall`, `FP` |
| **M2:** `KoelLabs/xlsr-english-01` | Pre-trained 7 tập (có Buckeye) | ~300M | `edit_ratio` thô (đo đúng như M1) | `AP`, `Precision`, `Recall`, `FP` |
| **M3:** `KoelLabs/xlsr-english-01` + **Tầng 1A** | M2 + lọc content words + UK + **GOP Margin / GOP-SF** | ~300M | Điểm xác suất liên tục | `AP`, `Precision@Top3`, `Recall@Top3` |

- **Câu hỏi nghiên cứu trực tiếp trả lời được ở Giai đoạn 2:**
  1. **RQ-A (Hiệu quả dữ liệu đa miền):** Khi giữ nguyên hoàn toàn pipeline căn chỉnh và `edit_ratio`, việc thay `l2_arctic_ctc` bằng `KoelLabs/xlsr-english-01` có giúp giảm mạnh tỷ lệ từ vượt ngưỡng `0,50` (hiện đang là `59,9%`) và tăng `AP` trên S&I hay không?
  2. **RQ-B (Hiệu quả GOP liên tục + lọc ngữ cảnh):** Kết hợp `KoelLabs/xlsr-english-01` với lọc *function words*, biến thể UK và **GOP Margin** (`M3`) cải thiện `AP` và `Precision@Top3` thêm bao nhiêu?
  3. **RQ-C (Đánh đổi tốc độ / VRAM):** Đo thời gian suy luận thực tế (`RTF`, `latency p50/p95`, `Peak VRAM`) của model 300M này trên RTX 4060 và CPU so với `l2_arctic_ctc` (95M) để quyết định tính khả thi cho Demo Local.

### Giai đoạn 3 — Đối chiếu định tính trên 36 đoạn WAV kiểm định thủ công
- Chạy `KoelLabs/xlsr-english-01` trên đúng **36 đoạn WAV** (`outputs/si_ctc_baseline/listening_audio/`) gồm 12 từ có tag S&I và 24 cảnh báo ngoài tag của `l2_arctic_ctc`.
- So sánh chuỗi IPA giải mã của 2 mô hình cạnh nhau trên từng đoạn nghe:
  - `KoelLabs/xlsr-english-01` có **xóa được các cảnh báo oan** do nối âm / nói nhanh / giọng UK hay không?
  - Trên 12 từ có tag lỗi thật, `KoelLabs/xlsr-english-01` có chẩn đoán được **âm vị sai thực tế** sát với tai người nghe hơn không?

### Giai đoạn 4 — Tích hợp tùy chọn vào Demo Local (`src/acoustic/segmental.py`)
Nếu `M2/M3` vượt trội rõ rệt về `AP` và chất lượng trên 36 mẫu nghe (với độ trễ chấp nhận được trên RTX 4060):
1. Cho phép chọn `phoneme_model: "KoelLabs/xlsr-english-01"` qua [configs/config.yaml](../../configs/config.yaml) (giữ tương thích ngược với `facebook/wav2vec2-lv-60-espeak-cv-ft`).
2. Cập nhật bộ chuyển đổi token IPA trong [src/acoustic/segmental.py](../../src/acoustic/segmental.py) theo bảng ánh xạ 79 ký hiệu đã kiểm chứng ở Giai đoạn 1.
3. Mở khóa phát hiện cả **substitution** và **deletion** (kèm ngưỡng xác suất ổn định và *Functional Load*) để nạp bằng chứng phong phú hơn cho **Ollama (`local_feedback.py`)**.
4. *(Mở rộng)* Chạy toàn bộ **3.883 clip S&I** (nếu 100 clip đạt kết quả khả quan) và kết hợp với **Tầng 1B** (Word-level Calibrator từ [Hướng 1](approach-1-ctc-gop-word-calibrator.md)) để đạt trần hiệu năng cao nhất.

---

## 3. Tiêu chí quyết định (Go / No-Go Gate) & Đóng góp vào Báo cáo

| Tiêu chí kiểm định | Ngưỡng đạt (**Go** — chọn tích hợp Demo) | Nếu chưa đạt (**No-Go**) |
| :--- | :--- | :--- |
| **Tỷ lệ báo động thừa (`edit >= 0.50`) trên S&I 100 clip** | Giảm rõ rệt từ `59,9%` xuống **$< 25\text{–}30\%$** | Kiểm tra lại bảng ánh xạ 79 IPA & biên forced alignment |
| **PR-AUC (`AP`) trên S&I 100 clip (`seed=42`)** | Vượt mốc `2,08%` của `l2_arctic_ctc` (kỳ vọng $\ge 4\text{–}10\%$ sau khi thêm Tầng 1A) | Giữ làm mốc đối chứng thực nghiệm để phân tích domain shift trong báo cáo |
| **Độ trễ trên RTX 4060 (clip 30s)** | `< 2–3 giây` (`RTF < 0.15`) | Dùng cho đánh giá offline / batch; giữ model nhẹ cho chế độ CPU |

### Giá trị cho Báo cáo môn IT5421
Đặt **Hướng 1** (`l2_arctic_ctc` tự fine-tune + hậu xử lý GOP/Calibrator) song song với **Hướng 2** (`KoelLabs/xlsr-english-01` pre-trained đa miền có Buckeye) tạo ra một **thiết kế thực nghiệm so sánh rất chặt chẽ**:
- Chứng minh tác động của **dữ liệu huấn luyện nói tự do (Buckeye + multi-L2)** so với **chỉ fine-tune câu đọc (L2-ARCTIC)** khi suy luận zero-shot trên **Speak & Improve**.
- Chứng minh tác động của **hậu xử lý ngữ âm (content words + UK variants + GOP Margin)** độc lập với việc đổi backbone.
- Giữ vững tính trung thực khoa học nhờ nhận diện và loại trừ nguy cơ *data leakage* trên L2-ARCTIC/SpeechOcean762.
