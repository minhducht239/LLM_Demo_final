# Template báo cáo và lưu ý khi viết

Đề tài: LLM giám khảo đánh giá phát âm tiếng Anh nói tự do (IT5421).

- **Phần A** là khung báo cáo. Chép từng mục vào `report/main.tex` rồi thay các chỗ `[ĐIỀN]`.
- **Phần B** là những điểm cần sửa hoặc cẩn thận, rút ra khi đối chiếu `report/main.tex` với code và dữ liệu ngày 22/12/2026.
- **Phần C** là danh sách kiểm tra trước khi nộp.

Các số trong Phần A lấy từ `report/main.tex` hoặc `pronunciation-experiments.md`. Số có dấu ⚠ cần đọc mục tương ứng ở Phần B trước khi dùng.

---

# Phần A. Khung báo cáo

Độ dài gợi ý cho báo cáo 13–16 trang, không tính bìa và mục lục.

| Mục | Trang | Người đọc cần biết gì sau khi đọc |
|---|---|---|
| Tóm tắt | 0,5 | Bài toán, cách làm, 3 kết quả chính, 1 giới hạn chính |
| 1. Giới thiệu | 1–1,5 | Vì sao cần làm và báo cáo trả lời câu hỏi nào |
| 2. Cơ sở lý thuyết và nghiên cứu liên quan | 2 | Kiến thức đủ để hiểu mục 3 |
| 3. Phương pháp đề xuất | 3–4 | Hệ thống hoạt động thế nào và vì sao thiết kế như vậy |
| 4. Thiết lập thực nghiệm | 1,5–2 | Đủ thông tin để người khác chạy lại |
| 5. Kết quả và phân tích | 3–4 | Câu trả lời cho từng câu hỏi nghiên cứu |
| 6. Thảo luận và hạn chế | 1–1,5 | Kết quả đáng tin tới đâu |
| 7. Kết luận | 0,5 | Trả lời ngắn từng câu hỏi, việc tiếp theo |

## Tóm tắt

> Viết cuối cùng, 150–200 từ, một đoạn. Mỗi ý một đến hai câu.

1. **Vấn đề:** LLM chỉ đọc transcript nên không có thông tin về âm thanh, và dễ bịa lỗi phát âm.
2. **Cách làm:** công cụ âm học tạo bằng chứng, LLM diễn giải theo tiêu chí IELTS Pronunciation, Python kiểm tra lại đầu ra.
3. **Thực nghiệm:** 4 cấu hình, 2 kích thước mô hình, 30 câu đọc và 17 bài nói tự do.
4. **Kết quả:** `[ĐIỀN 3 số, mỗi số trả lời một câu hỏi nghiên cứu]`
5. **Giới hạn:** khoảng band IELTS chưa được hiệu chỉnh với giám khảo người.

## 1. Giới thiệu

### 1.1. Bài toán
> Mở bằng một ví dụ thật. Nên dùng `suitcase_hqtv.wav`: ASR nghe "suitcase" thành "preschool", rồi LLM chỉ đọc chữ lại báo lỗi phát âm ở "preschool".

### 1.2. Vì sao LLM không tự làm được
> Ba lý do, mỗi lý do một câu: không nghe được âm thanh; ASR tự sửa từ bị phát âm sai; mô hình nhỏ so sánh ngưỡng số kém.

### 1.3. Câu hỏi nghiên cứu

| Mã | Câu hỏi | Trả lời ở |
|---|---|---|
| RQ1 | Bằng chứng âm học thay đổi điểm số và nhận xét của LLM ra sao so với chỉ đọc transcript? | 5.1 |
| RQ2 | Prompt có quy tắc và đầu ra bị ràng buộc giảm bịa lỗi và mâu thuẫn đến mức nào? | 5.2 |
| RQ3 | Bằng chứng do tầng âm học tạo ra đáng tin tới đâu trên lời nói tự do? | 5.3 |

### 1.4. Phạm vi và đóng góp
- **Trong phạm vi:** một tiêu chí (Pronunciation), một thang (IELTS band), người nói thuộc nhiều tiếng mẹ đẻ.
- **Ngoài phạm vi:** từ vựng, ngữ pháp, độ mạch lạc, thay thế giám khảo thật.
- **Đóng góp:** `[ĐIỀN tối đa 3 ý, mỗi ý phải có kết quả ở mục 5 chứng minh]`

## 2. Cơ sở lý thuyết và nghiên cứu liên quan

### 2.1. Tiêu chí IELTS Pronunciation
> Nêu 6 key indicators. Diễn đạt lại bằng lời của nhóm và trích nguồn, không dán nguyên văn band descriptors.

### 2.2. Đánh giá phát âm tự động
> Phân biệt hai bài toán: chấm điểm (APA) và phát hiện, chẩn đoán lỗi (MDD). Giới thiệu CTC, forced alignment, PER.

### 2.3. LLM trong chấm điểm
> Ảo giác, bám bằng chứng, structured output, RAG.

### 2.4. Nghiên cứu liên quan và khoảng trống

| Nghiên cứu | Đầu vào | Có chỉ ra từ/âm sai không | Có kiểm tra bịa lỗi không | Khác gì đề tài này |
|---|---|---|---|---|
| TextPA (Chen và cộng sự, 2025) | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| Parikh và cộng sự (2026) | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| OpenPA | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| **Đề tài này** | Audio qua công cụ âm học | Có | Có | — |

> Kết mục bằng một câu nêu khoảng trống mà RQ1–RQ3 nhắm tới.

## 3. Phương pháp đề xuất

### 3.1. Tổng quan kiến trúc
> Một hình, dùng lại Hình 1 hiện có. Dẫn người đọc qua hình bằng **một clip ví dụ duy nhất** xuyên suốt mục 3.

### 3.2. Tầng âm học (A1–A6)

| Bước | Công cụ | Đầu ra |
|---|---|---|
| A1–A2. Chuẩn hóa, ASR | FFmpeg, `faster-whisper base` | Transcript, mốc thời gian thô |
| A3. Căn chỉnh âm vị | `KoelLabs/xlsr-english-01`, CTC forced alignment | Biên từ, chuỗi âm quan sát được |
| A4. Chấm điểm | OpenPA | 4 điểm câu và điểm từng từ, thang 0–10 |
| A5. Nhịp và ngữ điệu | Praat | Tốc độ nói, khoảng dừng, F0 |
| A6. Lọc bằng chứng | Luật Python | Lỗi xác nhận và từ nên nghe lại |

> Với A6, đưa bảng luật lọc và giải thích lý do của từng luật. Nói rõ các ngưỡng do nhóm chọn.

### 3.3. Evidence Card (B1)
> Đưa một thẻ thật, rút gọn còn khoảng 10 dòng. Giải thích vì sao tách `CONFIRMED_PATTERNS` với `REVIEW_ONLY`.

### 3.4. Truy hồi tri thức (B2)
> Mô tả tra cứu theo khóa trên 4 file JSON. Nếu có dùng nhánh Qdrant thì mô tả thành mục riêng (xem B2.4).

### 3.5. LLM giám khảo (B3)
> Thứ tự các khối trong prompt, schema đầu ra. Prompt đầy đủ để ở phụ lục.

### 3.6. Kiểm tra hậu kỳ (B4)
> Bảng luật: kiểm tra gì, xử lý thế nào khi vi phạm. Kèm một ví dụ đầu ra bị chặn.

## 4. Thiết lập thực nghiệm

### 4.1. Dữ liệu

| Bộ dữ liệu | Phần đã dùng | Dùng để | Nhãn có sẵn | Nhãn không có |
|---|---|---|---|---|
| SpeechOcean762 | 30 câu (LLM), 250 câu (công cụ) | Chấm điểm | Điểm phát âm do người chấm | Band IELTS |
| L2-ARCTIC Suitcase | 17 bài (LLM), 22 người nói (công cụ) | Bám bằng chứng, phát hiện lỗi | Lỗi âm vị | Điểm tổng |
| Speak & Improve | 100 clip và 3.883 clip | Phát hiện từ có tag phát âm | Tag mức từ, điểm nói tổng hợp | Điểm phát âm riêng |

> Nêu tiêu chí loại mẫu và số mẫu bị loại ở mỗi bước.

### 4.2. Các cấu hình so sánh

| Mã | LLM nhận gì | Ai quyết định điểm | Ai chọn lỗi để trích dẫn |
|---|---|---|---|
| B0 | Transcript | LLM | LLM |
| P1 | Transcript và bằng chứng dạng JSON | LLM | LLM |
| P2 | Như P1, thêm quy tắc chặt | LLM, bị neo vào OpenPA | LLM |
| P3 | Danh sách phương án luyện tập | **Python** | **Python** |

> Giữ nguyên hai cột cuối. Thiếu chúng, người đọc sẽ hiểu sai kết quả của P3 (xem B1.1).

### 4.3. Độ đo
> Chỉ định nghĩa độ đo có số liệu ở mục 5. Mỗi độ đo cần: công thức, mẫu số, và "đúng" được so với cái gì.

### 4.4. Môi trường
> Phần cứng, phiên bản thư viện, seed, nhiệt độ, commit của code.

## 5. Kết quả và phân tích

> Mỗi mục con theo cùng một trình tự: **câu trả lời → bảng số → giải thích → một ví dụ → giới hạn của phép đo**.

### 5.1. RQ1: tác động của bằng chứng âm học
Track A, 30 câu đọc SpeechOcean762:

| Mô hình, cấu hình | PCC | MAE | Bias | Hallucination | Contradiction |
|---|---:|---:|---:|---:|---:|
| 1.5B, B0 | −0,040 | 1,867 | +0,733 | 100,0% | 53,3% |
| 1.5B, P1 | 0,894 | 0,728 | −0,051 | 33,3% | 100,0% |
| 3B, B0 | 0,462 | 1,633 | −0,300 | 100,0% | 46,7% |
| 3B, P1 | 0,874 | 0,787 | +0,035 | 69,2% | 23,3% |

> Kết luận nên viết: có bằng chứng thì điểm sát người chấm hơn nhiều, nhưng LLM vẫn thêm lỗi không có trong bằng chứng.

### 5.2. RQ2: tác động của ràng buộc
Track B, 17 bài nói tự do:

| Mô hình, cấu hình | JSON hợp lệ | Evidence F1 | Hallucination | Contradiction | Độ trễ p50 |
|---|---:|---:|---:|---:|---:|
| 1.5B, P1 | 52,9% | 0,684 | 0,0% | 70,6% | 12,32 s |
| 1.5B, P2 | 94,1% | 0,936 | 2,2% | 52,9% | 9,91 s |
| 3B, P1 | 58,8% | 0,734 | 0,0% | 70,6% | 15,26 s |
| 3B, P2 | 100,0% | 0,990 | 0,0% | 41,2% | 10,33 s |

> Trình bày P3 ở đoạn riêng ⚠ B1.1. Phần có giá trị nhất của RQ2 là từ P1 sang P2, vì ở đó LLM thật sự tự sinh nội dung.
>
> Nếu kịp chạy, thêm bảng cho examiner v2: tỷ lệ qua post-check ngay lần đầu, sau retry, và tỷ lệ phải dùng fallback. `[ĐIỀN]`

### 5.3. RQ3: độ tin cậy của bằng chứng

**a) Căn chỉnh biên từ (3 clip)** ⚠ B1.5

| | Từ bị gắn cờ | Mất âm cuối | Dính âm từ trước |
|---|---:|---:|---:|
| Mốc Whisper | 103 | 88 (85,4%) | 47 (45,6%) |
| CTC forced alignment | 19 | 3 (15,8%) | 0 (0,0%) |

**b) Phát hiện lỗi mức từ (Suitcase, 17 người, 806 từ)**

| | Precision | Recall | F1 | FRR |
|---|---:|---:|---:|---:|
| Trước hợp nhất | 52,0% | 2,8% | 0,053 | 3,5% |
| Sau hợp nhất, chỉ lỗi xác nhận | 66,9% | 18,7% | 0,292 | 12,7% |
| Sau hợp nhất, thêm từ nên nghe lại | 66,3% | 24,5% | 0,357 | 17,1% |
| Held-out, thêm từ nên nghe lại | 62,6% | 22,6% | 0,332 | 17,9% |

**c) Chuyển sang Speak & Improve (kết quả âm)**

| Lượt chạy | Precision theo tag | Recall | Average precision |
|---|---:|---:|---:|
| Epoch 9, căn chỉnh trực tiếp, 100 clip | 1,57% | 73,81% | 2,08% |
| Epoch 5, căn chỉnh trực tiếp, 3.883 clip | 1,63% | 70,30% | 1,87% |

> Nên đưa bảng này vào, báo cáo hiện tại chưa có. Mô hình ở đây là checkpoint L2-ARCTIC nhóm tự fine-tune, không phải KoelLabs. Kết quả này giải thích vì sao phải đổi mô hình và thêm tầng lọc. Ghi rõ từ không có tag vẫn có thể chứa lỗi chưa được đánh dấu.

### 5.4. Phân tích định tính
> Một clip, 4 cấu hình cạnh nhau, như Bảng 3 hiện tại ⚠ B1.6. Thêm một trường hợp hệ thống **làm sai**.

### 5.5. Ứng dụng demo
> Tối đa nửa trang: một ảnh chụp màn hình và một câu cho mỗi tab. Đây là minh họa, không phải bằng chứng cho RQ.

## 6. Thảo luận và hạn chế

> Mỗi hạn chế viết đủ ba ý: giới hạn là gì, ảnh hưởng tới kết luận nào, khắc phục ra sao.

| Hạn chế | Ảnh hưởng | Khắc phục |
|---|---|---|
| Chưa có nhãn giám khảo IELTS | Không được nói band là chính xác | Ít nhất 30 clip, 2 người chấm mỗi clip |
| Cỡ mẫu nhỏ (30, 17 và 3) | Khoảng tin cậy rộng | Tăng mẫu, báo cáo khoảng tin cậy |
| Recall khoảng 19–25% | Bỏ sót phần lớn từ có lỗi | `[ĐIỀN]` |
| Dữ liệu huấn luyện của công cụ trùng bộ đánh giá | Số có thể lạc quan | Đánh giá trên dữ liệu chưa thấy |
| Phân vị nhịp điệu tính từ 17 bài Suitcase | Không đại diện cho thí sinh IELTS | Tính lại trên Speak & Improve |
| Chưa ai chấm chất lượng nhận xét | Chưa biết người học có thấy hữu ích không | 2 giáo viên, thang 1–5 |

> Thêm một đoạn về cách dùng có trách nhiệm: công cụ để luyện tập, không dùng cho quyết định tuyển sinh hay thi cử. Giọng nói là dữ liệu cá nhân.

## 7. Kết luận

- **RQ1:** `[một câu trả lời, một số]`
- **RQ2:** `[một câu trả lời, một số]`
- **RQ3:** `[một câu trả lời, một số]`
- **Hướng phát triển:** tối đa 3 việc, mỗi việc gắn với một hạn chế ở mục 6.

## Tài liệu tham khảo và phụ lục

- Phụ lục A: system prompt và user prompt đầy đủ.
- Phụ lục B: một Evidence Card và một đầu ra JSON đầy đủ.
- Phụ lục C: bảng luật lọc và các ngưỡng.
- Phụ lục D: phân công công việc từng thành viên.

---

# Phần B. Những điểm cần lưu ý

## B1. Kết quả dễ bị phản biện

### B1.1. Điểm tuyệt đối của P3 là do thiết kế, không phải do LLM giỏi
Trong `src/eval/eval_llm_ablation.py`, hàm `_run_p3_constrained` để Python tự điền điểm OpenPA và danh sách lỗi, và trả `valid_json: True` cố định. LLM chỉ chọn "0" hoặc "1" cho câu luyện tập. Phần đo độ ổn định của P3 cũng lặp lại cùng một điểm OpenPA thay vì chạy LLM 3 lần.

Vì vậy JSON 100%, F1 = 1,000, hallucination 0% và α = 1,000 **không thể khác đi**. Độ trễ dưới 1 giây cũng do LLM sinh rất ít chữ.

- **Không viết:** "P3 giúp LLM triệt tiêu ảo giác".
- **Nên viết:** "P3 loại bỏ khả năng bịa lỗi bằng cách không giao việc trích dẫn cho LLM. Đổi lại, nhận xét kém linh hoạt hơn."
- **Nên báo cáo thêm:** `llm_enum_acceptance_rate`, chỉ số duy nhất của P3 phản ánh LLM.

### B1.2. Chưa có số liệu cho examiner v2 (B1–B4)
Ablation đo B0 đến P3. Hệ thống trong demo dùng Evidence Card, RAG, prompt XML và post-check, là một hệ khác. Tóm tắt và Kết luận hiện gộp hai hệ ("`B4` / `P3`"), nên phải tách ra.

Cách xử lý: chạy v2 trên 17 bài Suitcase, hoặc ghi rõ v2 mới được kiểm thử phần mềm và chưa được đánh giá định lượng.

### B1.3. Chưa có bằng chứng RAG có ích
Không cấu hình nào so sánh có RAG với không có RAG. Không được viết "khẳng định hiệu quả của Deterministic RAG". Hãy mô tả đây là một lựa chọn thiết kế, hoặc thêm một lượt chạy tắt RAG.

### B1.4. "Bám bằng chứng" khác "đúng"
Evidence F1 so nhận xét của LLM với **đầu ra của công cụ âm học**, không so với lỗi thật. Precision của công cụ là 66,9%, nên LLM trích dẫn trung thực vẫn có khoảng 1/3 lỗi báo sai. Nói rõ điều này ở 4.3 và 5.2.

Tương tự, độ ổn định cao không có nghĩa là đúng: B0 của mô hình 1.5B có α = 0,971 trong khi toàn bộ lỗi nó nêu đều là bịa.

### B1.5. Kết quả căn chỉnh biên từ
- Báo cáo cả số tuyệt đối. Số từ bị gắn cờ giảm từ 103 xuống 19, nên hai tỷ lệ có mẫu số rất khác nhau.
- Chỉ có 3 clip. Không viết "giải quyết triệt để" hay "dứt điểm", vì vẫn còn 3/19 từ mất âm cuối.
- `docs/llm-examiner-strategy.md` ghi 15/20 (75%), còn báo cáo ghi 88/103 (85,4%). Đây là hai tập từ khác nhau. Chỉ dùng một con số, hoặc giải thích cả hai.
- `data/demo/demo_results.json` dùng trong demo vẫn mang dấu hiệu lệch biên. Nếu demo khi bảo vệ dùng file này, hãy tạo lại nó bằng pipeline mới.

### B1.6. Hai "lỗi thật" trong ví dụ định tính
Bảng 3 gọi `recognize` và `that's` (clip hqtv) là "2 lỗi thật". Bộ lọc hiện tại chỉ xếp chúng vào "nên nghe lại" vì độ tin cậy ASR dưới 0,90. Hãy đối chiếu nhãn L2-ARCTIC. Nếu chưa đối chiếu, gọi là "2 lỗi được công cụ gắn cờ".

### B1.7. Điểm của P2 và P3 chủ yếu là điểm của OpenPA
P2 và P3 bị neo vào OpenPA, nên PCC bằng nhau (0,887) ở cả hai kích thước mô hình. Con số này đo OpenPA. P1 của 1.5B còn có PCC cao hơn (0,894). Đừng viết rằng ràng buộc làm LLM chấm điểm giỏi hơn.

### B1.8. Tuyên bố công bằng giữa các nhóm L1
σ = 0,0599 là độ lệch chuẩn của F1. Trong khi đó FRR chênh từ 4,0% (Arabic) đến 24,3% (Chinese), tức hơn 20 điểm phần trăm. Mỗi nhóm lại chỉ có vài người nói. Không viết "công bằng đồng đều". Hãy báo cáo cả khoảng chênh FRR và nói mẫu quá nhỏ để kết luận.

### B1.9. Trùng dữ liệu huấn luyện
- KoelLabs có dữ liệu huấn luyện trùng SpeechOcean762 (báo cáo đã ghi) và L2-ARCTIC (theo `docs/research/approach-2-koellabs-xlsr-english-01.md`). Kết quả trên Suitcase cũng cần ghi chú này.
- OpenPA được huấn luyện trên SpeechOcean762. Xác nhận các mẫu đánh giá đều nằm ở tập test và ghi rõ.
- Phân vị nhịp điệu lấy từ chính 17 bài Suitcase dùng ở Track B.

### B1.10. Cỡ mẫu và khoảng tin cậy
Ước lượng nhanh, dùng khi chưa kịp chạy bootstrap:

| Kết quả | Khoảng tin cậy 95% xấp xỉ |
|---|---|
| PCC = −0,040, n = 30 | −0,39 đến 0,32 |
| PCC = 0,462, n = 30 | 0,12 đến 0,70 |
| PCC = 0,887, n = 30 | 0,77 đến 0,95 |
| 0 mâu thuẫn trong 17 bài | tỷ lệ thật vẫn có thể tới khoảng 16% (cận trên một phía) |

Ba dòng đầu dùng biến đổi Fisher. Khoảng của PCC 0,462 rất rộng, nên chỉ nói "có xu hướng tăng" khi so 3B với 1.5B.

## B2. Chỗ báo cáo chưa khớp với repo

1. **Số người held-out:** mục 3.3 ghi 14, mục 4.3 ghi 9. Có vẻ 14 là trước khi loại 5 người và 9 là sau khi loại. Ghi rõ cả hai.
2. **Số kiểm thử:** báo cáo ghi 18/18. Bộ test hiện có 79 test. Lần chạy ngày 22/12 có 78 đạt và 1 lỗi do môi trường kiểm thử thiếu thư viện `pymupdf`. Chạy lại trước khi chốt số. Test chỉ chứng minh phần mềm chạy đúng thiết kế.
3. **Dữ liệu Speak & Improve:** phần Hạn chế viết máy trạm chưa có bộ này. Repo hiện có `S&I_dataset/` và kết quả trên 3.883 clip. Sửa lại câu này.
4. **RAG:** báo cáo viết không dùng vector DB. Code mới (`src/rag/retriever.py`) có thêm nhánh Qdrant tùy chọn, dùng khi có cấu hình. Ghi rõ thực nghiệm chạy nhánh nào.
5. **File kết quả gốc:** không thấy JSON đầu ra của ablation, OpenPA và benchmark căn chỉnh trong `outputs/`. Người giữ máy chạy cần bổ sung, vì hội đồng có thể hỏi nguồn số liệu.
6. **Độ đo thừa:** ICC, p95 và Prosody Grounding Accuracy được định nghĩa nhưng không có số liệu. Bổ sung hoặc xóa.
7. **Tài liệu tham khảo:** [5], [7], [8] và [16] có trong danh sách nhưng không được trích trong bài. [16] nên trích ở chỗ giới thiệu Qwen2.5.
8. **Tên tác giả OpenPA:** "Fu An et al." cần kiểm tra lại trên trang gốc.
9. **Lỗi LaTeX:** ở mục tiêu thứ hai (dòng 148) có dấu backtick kiểu Markdown quanh `B1--B4`. Đổi sang `\texttt{B1--B4}`.
10. **Phần mẫu số:** với P1 trên Track B, gần một nửa đầu ra vỡ JSON. Ghi rõ hallucination 0% chỉ tính trên các lỗi đọc được.

## B3. Cách diễn đạt

| Tránh | Dùng thay |
|---|---|
| "Hệ thống chấm band IELTS chính xác" | "Hệ thống gợi ý khoảng band, chưa hiệu chỉnh" |
| "Chứng minh", "khẳng định" | "Kết quả cho thấy", "trên 17 bài thử nghiệm" |
| "Triệt tiêu hoàn toàn", "vượt trội" | Con số cụ thể kèm cỡ mẫu |
| "Thí sinh phát âm sai từ X" | "Hệ thống gắn cờ từ X" |
| "LLM nghe bài nói" | "LLM đọc bằng chứng do công cụ âm học tạo ra" |

- Mã như B0, P1, A3 cần được giải thích ở lần đầu xuất hiện. Hiện `B1` vừa là một bước xử lý vừa dễ nhầm với `B0` của ablation và P1 trong Evidence Card. Nên đổi tên cấu hình thành C0–C3.
- Giảm tiếng Anh xen kẽ. Thuật ngữ không có từ Việt quen thuộc thì giữ, giải thích một lần.
- Không in đậm hoặc dùng font máy cho mọi con số. Chỉ nhấn số trả lời câu hỏi nghiên cứu.
- Mỗi bảng và hình phải được nhắc trong bài, kèm một câu nói người đọc nên nhìn vào đâu.
- Dùng dấu phẩy thập phân thống nhất.
- Kết quả viết ở mục 5, đánh giá ý nghĩa viết ở mục 6.

---

# Phần C. Kiểm tra trước khi nộp

`configs/config.yaml` ghi hạn 23/12/2026. Nếu còn ít thời gian, làm theo thứ tự này.

**Bắt buộc**
- [ ] Viết lại cách diễn giải P3 ở Tóm tắt, Kết quả và Kết luận (B1.1)
- [ ] Tách ablation khỏi examiner v2 (B1.2)
- [ ] Bỏ các tuyên bố về hiệu quả RAG và công bằng L1 (B1.3, B1.8)
- [ ] Sửa các chỗ chưa khớp: số người held-out, số test, Speak & Improve, RAG (B2.1–B2.4)
- [ ] Tìm lại file JSON gốc cho mọi bảng (B2.5)

**Nên làm**
- [ ] Thêm kết quả Speak & Improve vào 5.3
- [ ] Ghi chú trùng dữ liệu huấn luyện và cỡ mẫu (B1.9, B1.10)
- [ ] Kiểm tra lại hai từ trong ví dụ hqtv (B1.6)
- [ ] Thêm một ví dụ hệ thống làm sai

**Nếu còn thời gian**
- [ ] Chạy examiner v2 trên 17 bài, có và không có RAG
- [ ] Hai người nghe và chấm 36 đoạn WAV đã cắt sẵn trong `outputs/si_ctc_baseline/`
- [ ] Bootstrap khoảng tin cậy

**Lượt đọc cuối**
- [ ] Mỗi RQ ở mục 1 có câu trả lời ở mục 5 và mục 7
- [ ] Số ở Tóm tắt, bảng và Kết luận trùng nhau
- [ ] Mọi `[ĐIỀN]` đã được thay
- [ ] File PDF có mục lục, số trang, hình và tham chiếu đúng
