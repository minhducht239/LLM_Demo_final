# Bộ Chỉ số Đánh giá (Evaluation Metrics) — Project 2: IELTS Pronunciation AI Examiner

Tài liệu này tổng hợp chuẩn mực các chỉ số đánh giá dùng trong nghiên cứu **Automated Pronunciation Assessment (APA)**, **Mispronunciation Detection & Diagnosis (MDD)** và **LLM-as-a-Judge cho IELTS Speaking**, kèm công thức, ngưỡng tham chiếu từ các bài báo gốc và hàm Python cài đặt sẵn cho `src/eval/metrics.py`.

---

## 1. Nhóm 1 — Đánh giá Điểm số Phát âm (APA & IELTS Scoring Agreement)

Áp dụng trên **`speechocean762`** (thang 0–10 ở 5 khía cạnh: *Accuracy, Fluency, Prosody, Completeness, Total*) và **Mini IELTS Validation Set** (thang Band 0.0–9.0, bước 0.5).

| Metric | Công thức / Định nghĩa | Ý nghĩa & Lý do bắt buộc có | Thư viện Python |
| :--- | :--- | :--- | :--- |
| **PCC** *(Pearson Correlation)* | $r = \frac{\sum (y_i - \bar{y})(\hat{y}_i - \bar{\hat{y}})}{\sqrt{\sum (y_i - \bar{y})^2 \sum (\hat{y}_i - \bar{\hat{y}})^2}}$ | **Metric số 1** trong mọi bài báo APA (`GOPT`, `speechocean762`). Đo mức độ tương quan tuyến tính giữa điểm AI và chuyên gia. | `scipy.stats.pearsonr` |
| **SRCC** *(Spearman Rank)* | Pearson trên thứ hạng $\text{rank}(y), \text{rank}(\hat{y})$ | Đo khả năng **xếp hạng đúng thí sinh giỏi hơn vs. yếu hơn**, ít nhạy cảm với outlier và không đòi hỏi quan hệ tuyến tính tuyệt đối. | `scipy.stats.spearmanr` |
| **MAE / RMSE / MSE** | $\text{MAE} = \frac{1}{N}\sum \|y_i - \hat{y}_i\|$, $\text{RMSE} = \sqrt{\frac{1}{N}\sum (y_i - \hat{y}_i)^2}$ | PCC cao vẫn có thể sai thang điểm (ví dụ AI luôn chấm cao hơn người +1.5). MAE/MSE đo sai số thực tế theo đơn vị Band/điểm. | `sklearn.metrics.mean_absolute_error`, `root_mean_squared_error` |
| **QWK** *(Quadratic Weighted Kappa)* | $\kappa_w = 1 - \frac{\sum w_{ij} O_{ij}}{\sum w_{ij} E_{ij}},\; w_{ij} = \frac{(i-j)^2}{(K-1)^2}$ | **Chuẩn vàng của IELTS / Automated Scoring.** Phạt bậc 2 lỗi lệch xa: chấm 5.0 thay vì 7.0 bị phạt nặng gấp **16 lần** chấm 6.5 thay vì 7.0. *(Chuyển Band 0–9 bước 0.5 thành số nguyên 0–18 trước khi tính).* | `sklearn.metrics.cohen_kappa_score(..., weights="quadratic")` |
| **ICC** *(Intraclass Correlation)* | `ICC(2,1)` (Two-way random, **absolute agreement**) | Đo độ đồng thuận có tính đến **độ lệch hệ thống (systematic bias)**. Nếu AI luôn chấm lệch đều 0.5 band, PCC = 1.0 nhưng ICC sẽ giảm ngay. | `pingouin.intraclass_corr` |
| **Exact & Adjacent Agreement (%)** | Exact: $\|\hat{y}_i - y_i\| = 0$; Adjacent: $\|\hat{y}_i - y_i\| \le \delta$ ($\delta = 0.5$ IELTS band hoặc $1.0$ trên thang 10) | Chỉ số trực quan dễ hiểu nhất cho hội đồng & người dùng: tỷ lệ bài AI chấm nằm trong ngưỡng sai số chấp nhận được của giám khảo thật. | Tự viết (NumPy) |
| **Mean Signed Bias** | $\text{Bias} = \frac{1}{N}\sum (\hat{y}_i - y_i)$ | Phát hiện **Score Inflation (chấm quá tay)** — điểm yếu kinh điển của LLM với thí sinh nói kém (Parikh et al., 2026). `Bias > 0`: chấm lỏng; `Bias < 0`: chấm gắt. | `np.mean(y_pred - y_true)` |

### Ngưỡng tham chiếu từ các nghiên cứu chuẩn (trên `speechocean762`)

| Hệ thống tham chiếu | Utterance PCC (Total/Accuracy) | Nhận xét |
| :--- | :---: | :--- |
| **Text-Only LLM (`B0`)** | ~0.10 – 0.30 *(kỳ vọng rất thấp)* | Không nghe được âm thanh nên điểm gần như đoán theo độ mượt câu chữ |
| **Kaldi GOP Baseline** (Zhang et al., 2021) | ~0.45 – 0.55 | Chỉ dùng acoustic likelihood truyền thống |
| **GOPT Transformer** (Gong et al., 2022) | ~0.61 – 0.74 | Baseline neural mạnh chuẩn mực |
| **Fine-tuned SSL (`WavLM/HuBERT`) / LoRA Speech-LLM** (2022–2025) | ~0.70 – 0.81+ | Mục tiêu hướng tới cho **`P4` (LoRA RTX 4060)** và **`P5` (Calibrated Hybrid RAG)** |

---

## 2. Nhóm 2 — Đánh giá Bắt lỗi & Chẩn đoán Âm vị (MDD trên `L2-ARCTIC`)

Khi so khớp chuỗi âm vị **Chuẩn kỳ vọng (Canonical)**, **Nhãn người gán (Human Transcript)** và **Hệ thống nhận diện (System Predicted)**, mỗi âm vị rơi vào 4 trường hợp:

- **TA (True Acceptance):** Đọc đúng & Máy báo đúng.
- **TR (True Rejection):** Đọc sai & Máy bắt đúng lỗi *(Positive class trong MDD)*.
- **FR (False Rejection — Báo lỗi oan):** Đọc đúng nhưng Máy báo sai.
- **FA (False Acceptance — Bỏ sót lỗi):** Đọc sai nhưng Máy bỏ qua.

| Metric | Công thức | Ý nghĩa sư phạm |
| :--- | :--- | :--- |
| **FRR** *(False Rejection Rate)* | $\frac{\text{FR}}{\text{TA} + \text{FR}}$ | Tỷ lệ bắt lỗi oan. FRR cao khiến người học IELTS nản vì nói đúng vẫn bị bôi đỏ. |
| **FAR** *(False Acceptance Rate)* | $\frac{\text{FA}}{\text{FA} + \text{TR}}$ | Tỷ lệ bỏ sót lỗi thật. |
| **Precision (MDD)** | $\frac{\text{TR}}{\text{TR} + \text{FR}}$ | Trong các âm bị máy bôi đỏ, bao nhiêu % thực sự là lỗi sai? *(Rất quan trọng cho trải nghiệm Demo!)* |
| **Recall (MDD)** | $\frac{\text{TR}}{\text{TR} + \text{FA}}$ | Trong tổng số lỗi thật của thí sinh, máy tìm ra được bao nhiêu %? |
| **F1-Score (MDD)** | $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ | **Metric tổng hợp chính** của bài toán MDD trên `L2-ARCTIC`. |
| **PER** *(Phoneme Error Rate)* | $\frac{S + D + I}{N_{\text{ref}}}$ | Độ chính xác nhận diện chuỗi âm vị IPA của mô-đun `Wav2Vec2-IPA` (càng thấp càng tốt; SOTA $< 0.15$). |
| **DER** *(Diagnosis Error Rate)* | $\frac{\text{DE}}{\text{CD} + \text{DE}}$ *(tính trên tập TR)* | Khi đã bắt đúng lỗi (`TR`), máy có chẩn đoán đúng âm thực tế người nói phát ra không (ví dụ nói `/θ/` thành `/s/` hay `/t/`)? |

---

## 3. Nhóm 3 — Đánh giá Công bằng Đa L1 (L1-Agnostic Fairness)

Vì hệ thống thiết kế cho **mọi L1**, ta tính riêng các chỉ số **F1, FRR, FAR, PER** trên từng nhóm trong **6 L1 của `L2-ARCTIC`** (*Arabic, Chinese, Hindi, Korean, Spanish, Vietnamese*) và báo cáo 2 chỉ số tổng hợp:

- **Cross-L1 Standard Deviation ($\sigma_{\text{L1}}$):** Độ lệch chuẩn của `F1` và `FRR` giữa 6 nhóm L1 (càng gần 0 → hệ thống càng ít thiên vị giọng).
- **Worst-Group Gap ($\Delta_{\text{L1}} = \max_{g} \text{FRR}_g - \min_{g} \text{FRR}_g$):** Đảm bảo không có nhóm giọng nào (ví dụ Hindi hay Arabic) bị phạt oan vượt trội so với các nhóm khác.

---

## 4. Nhóm 4 — Đánh giá Chất lượng LLM Examiner (Faithfulness & Consistency)

Giải quyết trực diện **RQ3** (chống ảo giác nhận xét & ổn định điểm của LLM):

| Metric | Cách đo | Ý nghĩa |
| :--- | :--- | :--- |
| **Evidence Grounding Rate (%)** *(Faithfulness)* | $\frac{\text{Số từ/lỗi LLM trích dẫn có khớp trong AcousticEvidenceReport}}{\text{Tổng số lỗi LLM nêu ra}} \times 100\%$ | Đo trực tiếp tỷ lệ nhận xét có căn cứ âm học thực tế. Mục tiêu: **`P5` đạt > 95%**, vượt xa **`B0`** (thường tự bịa lỗi phát âm dựa trên suy đoán). |
| **Hallucination Rate (%)** | $100\% - \text{Evidence Grounding Rate}$ | Tỷ lệ lỗi bịa đặt (càng gần 0% càng tốt). |
| **Test-Retest Consistency** | Chạy lặp $K = 3$ lần cùng 1 audio (`temp = 0.2`) → tính **Mean Score Std ($\bar{\sigma}$)** và **Krippendorff's $\alpha$** | Chứng minh AI Examiner chấm ổn định giữa các lần gọi Groq API. |
| **Pedagogical Feedback Score (1–5)** | Audit 20–30 mẫu (LLM-as-a-Judge độc lập + 2 thành viên chấm chéo) trên 3 tiêu chí: *Đúng IELTS Rubric*, *Chỉ rõ nguyên nhân âm học*, *Bài tập sửa cụ thể* | Đánh giá giá trị sử dụng thực tế cho thí sinh ôn IELTS. |

---

## 5. Nhóm 5 — Chỉ số Kỹ thuật Hệ thống Demo (Engineering Metrics)

- **JSON Schema Validity Rate (%):** Tỷ lệ phản hồi từ Groq parse thành công ngay lần đầu theo Pydantic `ExaminerOutput` (mục tiêu $\ge 99\%$).
- **End-to-End Latency (giây):** Trung vị (`p50`) và `p95` tách rõ 4 chặng: `Groq Whisper` + `Wav2Vec2-IPA & Praat` + `LoRA Scorer` + `RAG & Groq Llama 70B` (mục tiêu Demo **< 4–5 giây / lượt nói**).

---

## 6. Bảng Chốt Công thức Python cho `src/eval/metrics.py`

```python
# Các gói cần cài đặt cho TV3:
# pip install numpy scipy scikit-learn pingouin jiwer krippendorff

# 1. APA Scoring:
#   pcc, _  = scipy.stats.pearsonr(y_true, y_pred)
#   srcc, _ = scipy.stats.spearmanr(y_true, y_pred)
#   mae     = sklearn.metrics.mean_absolute_error(y_true, y_pred)
#   rmse    = sklearn.metrics.root_mean_squared_error(y_true, y_pred)
#   qwk     = sklearn.metrics.cohen_kappa_score(y_true_int, y_pred_int, weights="quadratic")
#   icc     = pingouin.intraclass_corr(data=df, targets="id", raters="rater", ratings="score")
#   bias    = float(np.mean(y_pred - y_true))
#   adj_acc = float(np.mean(np.abs(y_pred - y_true) <= tolerance))
#
# 2. MDD (L2-ARCTIC):
#   frr = FR / (TA + FR); far = FA / (FA + TR)
#   precision = TR / (TR + FR); recall = TR / (TR + FA)
#   f1 = 2 * precision * recall / (precision + recall)
#   der = DE / (CD + DE)
#   per = jiwer.wer(ref_phoneme_str, hyp_phoneme_str)  # với mỗi phoneme cách nhau bởi dấu cách
```
