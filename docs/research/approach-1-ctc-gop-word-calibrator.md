# Hướng xử lý 1: Giữ `l2_arctic_ctc` (Epoch 9) + Hậu xử lý GOP và Bộ hiệu chỉnh mức từ (Zero-Audio-Reprocessing)

- **Ngày lập:** 22/12/2026
- **Tài liệu nền:** [pronunciation-experiments.md](../../pronunciation-experiments.md) · [pronunciation-research-report.md](pronunciation-research-report.md)
- **Mục tiêu:** Cải thiện mạnh `PR-AUC (AP)` và `Precision` phát hiện từ lỗi trên **Speak & Improve (S&I)** mà **không cần xử lý lại audio thô hay huấn luyện lại mạng sâu Wav2Vec2**, bảo toàn toàn bộ thành quả fine-tune `l2_arctic_ctc` epoch 9 (`PER validation = 15,48%`, `Suitcase Diagnosis F1 = 38,05%`).

---

## 1. Chẩn đoán vấn đề hiện tại (Từ kết quả thực nghiệm S&I)

Trên `100 clip` S&I (`seed = 42`, `3.292` từ chấm được, `35` từ có tag `pronunciation`) và `3.883 clip` (`135.769` từ, `1.652` từ có tag), mô hình `l2_arctic_ctc` (epoch 9) + căn chỉnh cưỡng bức (`facebook/wav2vec2-base-960h`) đạt `AP = 2,08%` và `Precision = 1,57%` tại ngưỡng `0,50` (`31 TP` / `1.940 FP`).

Ba nguyên nhân kỹ thuật trực tiếp gây ra tỷ lệ `FP` cao (không do model CTC hỏng):
1. **Nhiễu từ chức năng (*function words*) & từ ngắn:** Các từ như *the, a, to, of, in, and, is...* thường bị đọc lướt thành *weak forms* trong lời nói tự do, tạo ra lượng lớn `FP` dù hầu như không bao giờ mang tag lỗi từ vựng S&I.
2. **Lệch chuẩn giọng Mỹ–Anh (`CMUdict` vs. Cambridge S&I):** S&I có nhiều thí sinh nói giọng Anh–Anh (*non-rhotic*, biến thể nguyên âm `AA`/`AO`), bị phạt oan khi so cứng với từ điển Mỹ `CMUdict`.
3. **Điểm xếp hạng `edit distance` rời rạc:** Với từ dài 3 âm vị, `phone_edit_ratio` chỉ nhận 4 giá trị rời rạc `{0.00, 0.33, 0.67, 1.00}`, khiến hàng nghìn từ sai nhẹ/accent bị xếp đồng hạng với 1% từ bị phát âm sai hẳn mặt từ vựng.

---

## 2. Thiết kế 2 tầng cải tiến nối tiếp

### 2.1. Tầng 1A — Hậu xử lý & đổi hàm xếp hạng (Zero-Training)

Áp dụng trực tiếp lên đầu ra của `l2_arctic_ctc` epoch 9 (chỉ sửa ~30–40 dòng code trong bước tính điểm mức từ, không cần train):

1. **Lọc từ chức năng & biên độ thời lượng:**
   - Gán cờ `is_function_word` cho danh sách ~45 từ chức năng tiếng Anh phổ biến.
   - Bỏ cảnh báo đối với từ thuộc nhóm *function words*, từ có `len(canonical_phones) < 3`, hoặc `duration_sec < 0.12s` / `> 1.50s` (dấu hiệu alignment kéo dính khoảng lặng).
   - *Nguyên tắc đánh giá công bằng:* Khi tính `Recall including unscored`, giữ nguyên mẫu số `42` (100 clip) hoặc `1.906` (3.883 clip) để không làm sai lệch so sánh với mốc cũ.
2. **Mở rộng biến thể UK & Allophone cho tập từ điển chuẩn:**
   - Tự động sinh thêm biến thể chuẩn cho mỗi từ từ `CMUdict` trước khi so khớp:
     - Cho phép lược `/R/` ở vị trí cuối âm tiết / trước phụ âm (*coda-r optional*: *car, work, more, hard*).
     - Chấp nhận nhóm tương đương nguyên âm gần nhau (`AA ↔ AO`, `AH0 ↔ IH0`) và bỏ ký hiệu trọng âm `0/1/2` ở bước so khớp đoạn tính.
   - Lấy `min_edit_ratio` nhỏ nhất trên toàn bộ tập biến thể mở rộng.
3. **Chuyển điểm xếp hạng sang GOP / Posterior Margin liên tục:**
   - Trích từ ma trận log-xác suất `log_probs` của chính `l2_arctic_ctc` tại đoạn từ $[t_{\mathrm{start}}, t_{\mathrm{end}}]$:
     - `gop_mean`: trung bình $\log P(p_{\mathrm{expected}})$ trên các âm vị mục tiêu.
     - `gop_min`: giá trị $\log P(p_{\mathrm{expected}})$ thấp nhất trong từ (bắt âm sai nặng nhất).
     - `gop_margin_min`:
       $$\text{Margin}_{\min} = \min_{k} \left( \log P(p_k) - \max_{q \ne p_k} \log P(q) \right)$$
     - `mean_ctc_entropy`: trung bình entropy khung CTC (phân biệt **mơ hồ/nhiễu** với **chắc chắn phát âm sang âm sai**).
   - Công thức xếp hạng zero-shot kết hợp (không cần train):
     $$S_{\mathrm{zero}} = w_1 \cdot \mathrm{edit\_ratio}_{\mathrm{UK}} + w_2 \cdot (-\mathrm{gop\_mean}) + w_3 \cdot \max(0, -\text{Margin}_{\min})$$

---

### 2.2. Tầng 1B — Bộ hiệu chỉnh mức từ siêu nhẹ (Word-Level Calibrator, ~10 giây CPU)

Tận dụng trực tiếp **135.769 từ (`1.652` từ có tag)** đã có từ 3.883 clip S&I để huấn luyện một lớp phân loại bảng gọn nhẹ, học cách tách **1% lỗi từ vựng S&I** khỏi lỗi accent nhẹ:

#### Bảng 12 đặc trưng cấp từ (tính ngay trong 1 lượt suy luận)
| Nhóm | Đặc trưng | Ý nghĩa phân tách |
| :--- | :--- | :--- |
| **Khoảng cách âm vị** | `edit_ratio_uk`, `sub_rate`, `del_rate`, `ins_rate` | Phân tách thay âm/lược âm nặng khỏi chèn âm do nhiễu biên. |
| **Xác suất CTC (GOP)** | `gop_mean`, `gop_min`, `gop_margin_min`, `mean_ctc_entropy` | Entropy thấp + `gop_margin_min` âm sâu chỉ ra lỗi sai âm rõ ràng. |
| **Thuộc tính từ vựng** | `n_canonical_phones`, `is_function_word`, `n_variants` | Tag S&I tập trung mạnh ở từ nội dung dài ($\ge 3$ âm vị). |
| **Độ tin cậy căn biên** | `duration_sec`, `sec_per_phone`, `aligner_word_score` | Khi thí sinh đọc sai hẳn từ, chính `wav2vec2-base-960h` cũng cho điểm khớp thấp. |

#### Giao thức huấn luyện chống rò rỉ dữ liệu (*Data Leakage Prevention*)
- **Đơn vị chia tập:** Bắt buộc chia theo **`submission` (bài nộp / thí sinh)** — không bao giờ chia ngẫu nhiên theo từ hoặc theo clip.
- **Tập test cố định:** Tách toàn bộ các `submission` chứa 100 clip `seed = 42` làm tập test độc lập (hoặc chia 80% train / 20% test theo `submission` trên 3.883 clip) để so sánh trực tiếp với mốc `AP = 2,08%`.
- **Mô hình ứng viên:**
  1. `StandardScaler + LogisticRegression(class_weight="balanced", C=1.0)` — tuyến tính, dễ giải thích trọng số đặc trưng.
  2. `HistGradientBoostingClassifier` / `LightGBM` (`max_depth=4`, `min_samples_leaf=50`, `class_weight="balanced"`) — bắt tương tác phi tuyến mà không overfit lớp 1%.
- **Hiệu chỉnh & Chế độ hiển thị:**
  - Hiệu chỉnh xác suất bằng *Isotonic / Platt calibration* trên validation set tách `submission`.
  - Hỗ trợ 2 chế độ vận hành: **Cảnh báo lỗi chính xác cao** (chọn ngưỡng tối ưu Precision) và **Top-3 Từ nên nghe lại mỗi clip** (đo bằng `Precision@Top3` và `Recall@Top3`).

---

## 3. Kế hoạch thực nghiệm & Bảng đối chứng cho Báo cáo

| Bước | Cấu hình trên cùng tập test S&I (tách `submission`) | Chỉ số cần báo cáo | Kỳ vọng |
| :---: | :--- | :--- | :--- |
| **B0** | Epoch 5 + mốc Whisper *(đã có)* | `AP = 0,52%`, `Recall = 42,86%` | Mốc gốc |
| **B1** | Epoch 9 + căn chỉnh trực tiếp + `edit_ratio` *(đã có)* | `AP = 2,08%`, `Recall = 73,81%`, `FP = 1.940` | Tăng 4× AP nhờ forced alignment |
| **B2** | B1 + **Tầng 1A** (lọc function words + UK variants + GOP Margin) | `AP`, `FP`, `Precision`, `Recall`, `Recall@Top3` | Giảm mạnh `FP` không cần train |
| **B3** | B2 + **Tầng 1B** (Logistic / GBDT Calibrator, tách `submission`) | `AP`, `PR-AUC`, `Precision@Top3`, `Recall@Top3`, `95% CI` | Tối ưu độ chính xác trên tag S&I |
| **Audit** | Chấm thủ công **36 đoạn WAV** (`listening_checklist.csv`) | Tỷ lệ *lỗi thật ngoài tag* vs *báo lỗi oan thật sự* | Làm rõ trần Precision thực tế |

---

## 4. Ưu điểm, rủi ro & Tiêu chí hoàn thành

- **Ưu điểm:** Thời gian triển khai rất nhanh (không train lại Wav2Vec2, không xử lý lại audio); tận dụng trọn vẹn công sức đã chạy trên 3.883 clip; câu chuyện Ablation 4 bậc rõ ràng cho báo cáo.
- **Rủi ro cần lưu ý:** Tầng 1B học theo phân phối nhãn *lỗi từ vựng* của S&I nên chỉ dùng để tối ưu lọc lỗi trên S&I / demo cảnh báo — không thay thế kiểm định chẩn đoán âm vị chi tiết (vốn đã đo riêng trên L2-ARCTIC Suitcase).
- **Tiêu chí hoàn thành (Done):** Xuất bảng kết quả đủ 4 bậc `B0 → B3` kèm Cluster Bootstrap 95% CI, bảng phân tích tầm quan trọng đặc trưng (*feature importance*) của Tầng 1B, và kết quả nghe kiểm tra 36 đoạn WAV.
