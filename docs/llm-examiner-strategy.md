# Chiến lược LLM Examiner cho phát âm IELTS (v2)

> Phiên bản thay thế chiến lược "Pretrained LLM + RAG 3 nguồn" trước đó. Viết ngày 22/12/2026 sau khi phân tích `demo_results.json` (3 clip: `suitcase_hjk.wav`, `suitcase_hqtv.wav`, `suitcase_pnv.wav`).

## 1. Quyết định

| Quyết định | Lựa chọn | Lý do |
|---|---|---|
| Có train lại LLM không | **Không.** Dùng LLM sinh văn bản có khả năng suy luận (GPT Luna 6 hoặc tương đương), gọi qua API, prompt độc lập với model | Điểm đã có mô hình chấm âm học (OpenPA). LLM chỉ đối chiếu bằng chứng với rubric và viết nhận xét. Hiệu chỉnh điểm nếu cần thì làm ở tầng scorer. |
| Thang điểm | **Chỉ dùng IELTS Pronunciation band (1–9)** | Có band descriptors công khai, có báo cáo nghiên cứu về cách giám khảo chấm, có tài liệu mẫu. CEFR bị bỏ khỏi output của examiner. |
| Nguồn mẫu nhận xét (anchor) | **Tự viết**, theo cấu trúc nhận xét công khai của IELTS, có ghi nguồn tham khảo | Chưa tìm thấy bộ nhận xét giám khảo theo tiêu chí Pronunciation được cấp phép tái sử dụng (xem §6). |
| RAG | **Tra cứu xác định (deterministic)**, không dùng vector DB ở giai đoạn này | KB nhỏ, nhét vừa prompt. Chỗ cần tra cứu thật là ghi chú dạy theo cặp âm, tra theo khóa chính xác. |
| Thứ tự làm | **Sửa tầng âm học trước, prompt sau** | Xem §2: phần lớn lỗi trong demo là lỗi đo. |

**Xung đột cần ghi ADR:** `GLOSSARY.md` và `README.md` đang định nghĩa output là "Mức phát âm tham chiếu CEFR". Chuyển sang IELTS band cần một ADR mới (`docs/adr/0003-ielts-band-for-examiner.md`) và cập nhật glossary.

## 2. Chẩn đoán từ `demo_results.json`

### 2.1 Lỗi khung thời gian có hệ thống

So `canonical_ipa` với `spoken_ipa` của 20 từ bị gắn cờ (`issues` + `review_words`), kèm từ đứng trước trong transcript:

| Từ | Ngữ cảnh | canonical | spoken | Dấu hiệu |
|---|---|---|---|---|
| suitcase | "his **own** suitcase" | s u t k eɪ s | **n** s k t s t k eɪ | dính /n/ của "own", mất /s/ cuối |
| suitcase. | "the **wrong** suitcase" | s u t k eɪ s | **ŋ** s ʊ t | dính /ŋ/, mất /k eɪ s/ |
| rushed | "**just** rushed" | ɹ ʌ ʃ t | **t** ɹ ɑ | dính /t/, mất /ʃ t/ |
| ways. | "**separate** ways" | w eɪ z | ʌ **t** w eɪ | dính /t/, mất /z/ |
| about | "**story** about" | ə b aʊ t | **ɹ i** ʌ b aʊ | dính /ɹi/, mất /t/ |
| male | "**one** male" | m eɪ l | **n** m eɪ | dính /n/, mất /l/ |
| similarly | "an**d** similarly" | s ɪ m ə l ɚ l i | **n** s i m ʌ l ʌ | dính /n/ |
| wrong / got / crossing | — | …ŋ / …t / …ŋ | thiếu âm cuối | mất âm cuối |

- **15/20 từ mất âm cuối**, phần lớn còn mang âm cuối của từ trước. Khung thời gian từng từ bị dịch sớm khoảng một âm vị. Nghi vấn chính: cắt audio theo timestamp từ của Whisper rồi nhận dạng âm vị trong từng khung.
- `rushed`: `phone_edit_ratio = 1.0`, `severity: high`, nhưng OpenPA chấm từ này **8.3/10**. Mức độ lỗi đang lấy theo tín hiệu bị nhiễu.
- Hệ quả: các kết luận kiểu "lỗi cụm phụ âm đầu ở `suitcase`" hay "nuốt âm cuối /t, z/" **không có cơ sở** cho tới khi sửa căn chỉnh.

### 2.2 Lỗi có khả năng là thật

| Mẫu | Từ | Ghi chú |
|---|---|---|
| /ʌ/ → /ɑ/ | rush 34.26s, rushed 41.60s | Lặp lại, đúng một kiểu. Vai trò phân biệt nghĩa trung bình (cut/cot). |
| /ə/ → /æ/ | woman 61.54s | Cần nghe lại; nguyên âm không nhấn. |
| /ə/ → /ʌ/ | actually, similarly, recognize | Gần như là khác biệt ký hiệu eSpeak cho nguyên âm giảm. **Không tính lỗi.** |

### 2.3 Chỉ số nhịp điệu và ngữ điệu

| Clip | OpenPA total | wpm | Số lần ngừng / TB (s) | F0 std (st) | nPVI | ASR conf |
|---|---|---|---|---|---|---|
| hjk | 7.14 | 131.9 | 9 / 0.58 | 4.17 | 59.96 | 0.91 |
| hqtv | 6.63 | 102.3 | 3 / 0.96 | 4.36 | 52.62 | 0.85 |
| pnv | 6.92 | 77.5 | 12 / 0.99 | 4.41 | 69.81 | 0.89 |

- Ngưỡng trong KB (`F0 std ≥ 2.5 st` cho band 9) không phân biệt được ai: cả ba đều ~4.2–4.4. Ngưỡng phải lấy từ **phân vị trên dữ liệu S&I**, không tự đặt.
- nPVI trên lời nói tự do có ngập ngừng rất nhiễu. Chỉ dùng làm thông tin phụ, không dùng làm căn cứ chấm.
- `pnv` nói chậm (77.5 wpm, articulation 2.33 âm tiết/s) và ngừng dài: đây là tín hiệu đáng tin nhất trong cả ba clip.
- `hqtv`: ASR conf 0.85, transcript có "wrong preschool" (nhiều khả năng là "suitcase"). Clip ngắn (27.6s, 32 từ chấm được), kết thúc bằng "sorry I'm not": dữ liệu không đủ để kết luận mạnh.

### 2.4 Điểm và mức

OpenPA 7.14 → B2, 6.92 → B1: lệch 0.2 là đổi mức. OpenPA được train trên giọng **đọc** (speechocean762), chưa hiệu chỉnh cho nói tự do. Mọi band đưa cho LLM phải đi kèm khoảng bất định.

## 3. Kiến trúc tổng thể

```
audio
 └─[A1] Chuẩn hóa audio (16 kHz mono, kiểm tra RMS/clipping)        src/pronunciation.py
 └─[A2] ASR + timestamp từ: Whisper large-v3-turbo                   src/asr/transcriber.py
 └─[A3] Nhận dạng âm vị + forced alignment CTC trên cả đoạn:
        facebook/wav2vec2-lv-60-espeak-cv-ft                         src/acoustic/segmental.py
 └─[A4] Điểm đa khía cạnh: OpenPA (Whisper-medium + LoRA, chia cụm ≤30s)
 └─[A5] Prosody: Praat/parselmouth                                    src/acoustic/prosody.py
 └─[A6] Hợp nhất & lọc bằng chứng  ──► demo_results.json (đã sửa)
 └─[B1] Evidence Card builder (Python, tất định)                      src/llm/evidence_card.py (mới)
 └─[B2] Retriever tất định: rubric IELTS + bảng chỉ số + ghi chú cặp âm + anchor   src/rag/retriever.py
 └─[B3] LLM Examiner (structured output)                              src/llm/examiner.py
 └─[B4] Post-check bám bằng chứng + retry                             src/llm/validate.py (mới)
```

## 4. Tầng âm học (A1–A6): sửa trước khi làm prompt

### A3. Sửa khung thời gian (ưu tiên số 1)

Thử ba phương án trên 3 clip demo, chọn theo số liệu:

1. **Forced alignment CTC trên cả utterance.** Chạy `wav2vec2-lv-60-espeak-cv-ft` một lần cho cả đoạn, căn chỉnh chuỗi âm vị chuẩn của toàn transcript (`torchaudio.functional.forced_align`), rồi lấy ranh giới từ từ kết quả căn chỉnh thay vì từ Whisper. Đây là phương án ưu tiên.
2. **Nới khung + cắt âm lân cận.** Nới mỗi khung ±60–80 ms, rồi bỏ các âm đầu khớp với âm cuối chuẩn của từ trước và các âm cuối khớp với âm đầu của từ sau.
3. **Bỏ qua lỗi tại ranh giới.** Không tính chèn ở âm đầu và xóa ở âm cuối khi nằm trong 1 âm vị sát ranh giới. Đây là phương án dự phòng.

**Tiêu chí chấp nhận:** tỷ lệ từ "mất âm cuối" giảm từ 15/20 xuống dưới 5/20, và các lỗi /ʌ/→/ɑ/ ở rush/rushed vẫn còn. Một người nghe lại 20 khung từ để xác nhận.

### A6. Hợp nhất và lọc bằng chứng

Quy tắc cho mỗi từ bị gắn cờ:

| Điều kiện | Xử lý |
|---|---|
| `asr_confidence < 0.90` | Không đưa vào `issues`; chỉ có thể vào `review_words` |
| OpenPA word score ≥ 8.0 nhưng `phone_edit_ratio` ≥ 0.5 | Tín hiệu mâu thuẫn → hạ xuống `review_words` |
| Cặp thay thế thuộc danh sách vai trò phân biệt thấp (ə↔ʌ, ə↔ɪ ở âm tiết không nhấn, ɚ↔ə) | Bỏ |
| Từ có ≤ 2 âm vị và lỗi chỉ là xóa âm cuối | Hạ xuống `review_words` |

Sau khi lọc, gắn cho mỗi lỗi một **`error_pattern`** (khóa tra cứu), ví dụ `sub:ʌ>ɑ`, `del_final:z`, `cluster_onset:st`, `del_final_cluster:ʃt`. Đây là trường mới trong schema `src/schemas.py`.

### Hiệu chỉnh ngưỡng prosody bằng S&I

Chạy `src/eval/si_baseline.py` / `si_manifest.py` để tính phân vị P10/P25/P50/P75/P90 của `speech_rate_wpm`, `articulation_rate_sps`, `avg_pause_sec`, `pause_count/phút`, `f0_std_st` theo từng mức điểm S&I. Lưu vào `data/rag_kb/prosody_norms.json`. Mỗi chỉ số trong Evidence Card được diễn đạt bằng phân vị, ví dụ "77.5 wpm ≈ P10 của nhóm điểm B1–B2 S&I".

> Lưu ý: điểm S&I là điểm nói tổng hợp, không phải điểm phát âm. Phân vị chỉ dùng để mô tả vị trí tương đối (nhanh/chậm, ngừng nhiều/ít), không suy ra band.

## 5. Evidence Card (B1)

LLM **không** nhận JSON thô. Python dựng một thẻ gọn, đã gom nhóm và đã gắn nhãn. Ví dụ cho `suitcase_hjk.wav` sau khi lọc:

```text
<candidate_report id="suitcase_hjk.wav" duration="68.7s" scored_words="128">
SCORE_ANCHOR
  OpenPA (0–10): total 7.1 | accuracy 7.9 | fluency 7.2 | prosodic 7.1
  Band IELTS gợi ý: 6.0–7.0 (chưa hiệu chỉnh trên nhãn giám khảo; không được lệch quá ±0.5 ngoài khoảng này)

CONFIRMED_PATTERNS  (chỉ được trích dẫn các mục ở đây)
  P1 sub:ʌ>ɑ  | rush [34.26–34.68] /ɹʌʃ/→[ɹɑʃ] ; rushed [41.60–42.40] | lặp 2 lần | functional_load=medium

REVIEW_ONLY  (tín hiệu mâu thuẫn; chỉ được gợi ý nghe lại, KHÔNG kết luận lỗi)
  suitcase ×3 [40.08, 67.66, …], wrong [54.18], got [45.82]

PROSODY  (đã quy đổi theo phân vị S&I)
  speech_rate 131.9 wpm → P60 | pauses 9 lần, TB 0.58s → P40 | f0_std 4.17 st → P50
  Kết luận tất định: không có dấu hiệu ngập ngừng kéo dài; biến thiên cao độ ở mức trung bình

DATA_QUALITY
  asr_conf 0.91 | coverage OK | KHÔNG đánh giá từ vựng/ngữ pháp
</candidate_report>
```

Quy tắc dựng thẻ:
- Tối đa 5 pattern xác nhận, xếp theo functional load rồi số lần lặp.
- Mỗi pattern có ID (`P1`, `P2`…). LLM chỉ được tham chiếu bằng ID, giúp post-check dễ.
- Band gợi ý tính bằng một bảng ánh xạ tạm từ OpenPA total → khoảng band (ghi rõ chưa hiệu chỉnh). Khi có nhãn giám khảo thì thay bằng hồi quy.

## 6. Knowledge base (B2)

Thay `data/rag_kb/ielts_pronunciation_rubric.json` bằng 4 file, cùng một thang IELTS:

| File | Nội dung | Cách tra |
|---|---|---|
| `ielts_band_descriptors.json` | Pronunciation band 1–9, diễn đạt lại (paraphrase) từ bản public, kèm "key indicators" tách thành các ý: range of features, control, rhythm/stress/intonation, chunking, intelligibility, L1 accent effect | Lấy band trung tâm của khoảng gợi ý ± 1 band |
| `prosody_norms.json` | Phân vị từ S&I (§4) và câu mô tả cho từng vùng phân vị | Tra theo chỉ số và giá trị |
| `pattern_notes.json` | Mỗi `error_pattern`: mô tả, functional load, cặp từ tối thiểu, cách đặt lưỡi/môi, 3 câu luyện | Tra theo khóa `error_pattern` chính xác |
| `anchors.json` | 6–9 nhận xét mẫu tự viết (band 5, 6, 7; mỗi band 2–3 hồ sơ lỗi khác nhau). Metadata: `band`, `dominant_patterns`, `prosody_profile`, `source_note` | Lọc theo band gần nhất, rồi theo số pattern trùng; lấy 2 mẫu |

### Nguồn tham khảo đã kiểm tra

| Nguồn | Dùng để làm gì | Hạn chế |
|---|---|---|
| [IELTS Speaking Band Descriptors (public)](https://ielts.org/cdn/ielts-downloadable-assets/ielts-guidance-and-support/ielts-guides/ielts-speaking-band-descriptors.pdf) | Nội dung rubric | Có bản quyền; diễn đạt lại, ghi nguồn, không dán nguyên văn số lượng lớn |
| [IELTS Speaking Key Assessment Criteria](https://ielts.org/cdn/ielts-downloadable-assets/ielts-guidance-and-support/ielts-guides/ielts-speaking-key-assessment-criteria.pdf) | Định nghĩa tiêu chí Pronunciation | — |
| [Yates et al. 2011 — IELTS Pronunciation scale](https://ielts.org/cdn/Research/assessment-of-pronunciation-and-new-ielts-pronunciation-scale-yates-et-al-2011.pdf) | Giám khảo thực sự chú ý đặc điểm nào; ranh giới band 6/7 khó phân biệt và có xu hướng chấm 6 cho người band 7 | Báo cáo nghiên cứu, không phải bộ mẫu |
| [Isaacs et al. 2015](https://ielts.org/cdn/Research/examining-linguistic-aspects-of-speech-isaacs-et-al-2015.pdf), [Seedhouse et al. 2014](https://ielts.org/cdn/Research/relationship-between-speaking-features-and-band-descriptors-seedhouse-et-al-2014.pdf) | Liên hệ đặc trưng lời nói đo được với band | Như trên |
| [IELTS Australia — Band 6 vs Band 7](https://ielts.com.au/australia/about/news-and-articles/article-speaking-band-6-vs-band-7) | Văn phong so sánh hai band | Bài viết hướng dẫn, không phải nhận xét chấm thật |
| [IDP — IELTS Focus: Speaking](https://info.ielts.idp.com/rs/561-EIU-022/images/IELTS%20Focus%20-%20Speaking%20-%20Student%20-%20Updated.pdf) | Có feedback chart theo band descriptors cho một thí sinh band 5.5 | Một ví dụ duy nhất |
| [Cambridge — The Official Cambridge Guide to IELTS (trích)](https://assets.cambridge.org/97811076/20698/excerpt/9781107620698_excerpt2.pdf) | Có nhận xét giám khảo theo từng tiêu chí cho bài thi mẫu | Sách có bản quyền; chỉ học cấu trúc |

**Kết luận:** không có bộ nhận xét Pronunciation công khai đủ lớn và được phép tái sử dụng. Anchor sẽ **tự viết**, theo cấu trúc: *nhận định tổng → đối chiếu từng key indicator → 1–2 bằng chứng cụ thể → tác động tới intelligibility → hướng cải thiện*. Mỗi anchor ghi `source_note: "authored by team, structure modeled on IELTS public descriptors"`. Các bài mẫu trên blog/Scribd bên thứ ba không dùng làm anchor.

## 7. Chiến lược prompt (B3)

### System prompt (cố định)

1. Vai trò: giám khảo IELTS, **chỉ** tiêu chí Pronunciation. L1-agnostic: accent không bị trừ nếu không ảnh hưởng intelligibility.
2. **Quy tắc bằng chứng:** chỉ được kết luận lỗi từ `CONFIRMED_PATTERNS`, tham chiếu bằng ID. Mục `REVIEW_ONLY` chỉ được nhắc là "nên nghe lại". Không suy ra lỗi phát âm từ transcript.
3. **Quy tắc anchor:** `<anchor_examples>` chỉ để học cấu trúc và độ khắt khe. Cấm dùng từ, timestamp, IPA xuất hiện trong anchor.
4. **Quy tắc điểm:** band cuối cùng nằm trong khoảng gợi ý ±0.5. Nếu lệch khỏi tâm khoảng, phải nêu key indicator nào gây ra.
5. Ngôn ngữ: nhận xét tiếng Việt, thuật ngữ IPA giữ nguyên.

### User prompt (thứ tự cố định, thẻ XML)

```text
<rubric>             band descriptors của 3 band liền kề (diễn đạt lại)
<prosody_guide>      các câu mô tả vùng phân vị liên quan
<pattern_notes>      ghi chú cho đúng các error_pattern có trong thẻ
<anchor_examples>    2 mẫu, kèm cảnh báo "KHÔNG PHẢI THÍ SINH NÀY"
<candidate_report>   Evidence Card (§5)
<task>               các bước suy luận + schema output
```

Đặt `<candidate_report>` **sau** anchor và ngay trước `<task>` để model tập trung vào nó. Phần cố định (system + rubric + anchor) đặt đầu để tận dụng prompt caching nếu API hỗ trợ.

### Các bước suy luận yêu cầu trong `<task>`

1. Với mỗi key indicator (range, control, stress/rhythm/intonation, chunking, intelligibility, accent effect): nêu bằng chứng (ID hoặc chỉ số prosody) hoặc ghi "không đủ dữ liệu".
2. So với 3 band descriptors, chọn band phù hợp nhất trong khoảng gợi ý.
3. Chọn 1–3 pattern ưu tiên luyện, theo functional load.
4. Viết nhận xét và bài luyện từ `pattern_notes`.

Với model có chế độ suy luận, để phần suy luận ở kênh reasoning; output chỉ chứa JSON.

### Output schema

```json
{
  "pronunciation_band": 6.5,
  "band_range_used": [6.0, 7.0],
  "indicator_assessment": [
    {"indicator": "control", "evidence_ids": ["P1"], "judgement": "…", "status": "assessed|insufficient_data"}
  ],
  "rubric_justification": "2–3 câu nối bằng chứng với band descriptors",
  "priority_patterns": [{"id": "P1", "why": "…"}],
  "review_suggestions": ["suitcase 40.08s"],
  "feedback_vi": "Nhận xét kiểu giám khảo, 120–200 từ",
  "practice_drills": ["…"]
}
```

`sub_scores` cũ (segmental/stress/intonation/intelligibility) bị bỏ vì không có trong band descriptors và không có dữ liệu để kiểm định.

## 8. Post-check (B4)

Kiểm tra bằng Python, không dùng LLM:

| Kiểm tra | Hành động khi sai |
|---|---|
| JSON đúng schema | Retry với `temperature=0` |
| Mọi `evidence_ids` nằm trong `CONFIRMED_PATTERNS` | Retry; lần 2 vẫn sai → xóa mục đó |
| Mọi từ/timestamp xuất hiện trong `feedback_vi` có trong card | Retry |
| Không chứa từ đặc trưng của anchor (so khớp n-gram) | Retry |
| `pronunciation_band` ∈ khoảng ±0.5 | Kẹp lại và ghi log |
| `review_suggestions` không được diễn đạt như lỗi đã xác nhận | Retry |

## 9. Đánh giá

| Chỉ số | Cách đo | Mục tiêu |
|---|---|---|
| Lỗi ranh giới | % từ bị gắn cờ có xóa âm cuối / chèn âm đầu | < 25% (hiện 75%) |
| Độ chính xác lỗi | Người nghe lại khung từ, ~100 từ | Precision ≥ 0.7 |
| Faithfulness | % claim trong output qua được post-check, không cần retry | ≥ 95% |
| Ổn định | Chạy 3 lần, độ lệch band | ≤ 0.5 |
| Hữu ích | 2 người đánh giá nhận xét trên ~30 clip, thang 1–5 | ≥ 4 |
| Độ trễ | Tổng thời gian/clip 60s | Theo dõi; hiện A-stage ~34s cho clip 68s |

Không báo cáo "độ chính xác band" cho tới khi có ít nhất ~30 clip được ≥2 người chấm theo rubric IELTS Pronunciation.

## 10. Lộ trình

| # | Việc | Phụ thuộc | Đầu ra |
|---|---|---|---|
| T0 | ADR 0003: chuyển sang IELTS band; cập nhật `GLOSSARY.md` | — | ADR |
| T1 | Sửa căn chỉnh (A3), so 3 phương án trên 3 clip demo | — | `segmental.py`, báo cáo so sánh |
| T2 | Bộ lọc + `error_pattern` (A6), cập nhật `schemas.py` | T1 | `demo_results.json` mới |
| T3 | Phân vị prosody từ S&I | — | `prosody_norms.json` |
| T4 | KB 4 file + anchor tự viết | T0, T2 | `data/rag_kb/*` |
| T5 | Evidence Card builder + unit test trên 3 clip | T2, T3 | `evidence_card.py` |
| T6 | Retriever tất định | T4 | `retriever.py` |
| T7 | Prompt + examiner + post-check | T5, T6 | `examiner.py`, `validate.py` |
| T8 | Đánh giá §9, tích hợp Streamlit | T7 | báo cáo, demo |

T1 và T3 làm song song được. **Không bắt đầu T7 trước khi T1 đạt tiêu chí chấp nhận.**

## 11. Rủi ro còn mở

- Mã OpenPA chưa nằm trong `src/` (chỉ có trong notebook/script ngoài). Cần đưa vào repo để tái tạo được `demo_results.json`.
- Khoảng band gợi ý từ OpenPA là ánh xạ tạm, chưa hiệu chỉnh. Band 6/7 vốn khó phân biệt ngay cả với giám khảo người (Yates et al. 2011).
- Whisper có xu hướng "sửa" từ phát âm sai thành từ hợp ngữ cảnh, khiến âm chuẩn dùng để so sánh có thể sai mục tiêu. Từ có ASR confidence thấp phải bị loại.
- Tên và năng lực cụ thể của "GPT Luna 6" chưa được xác minh. Prompt được thiết kế độc lập với model; cần kiểm tra model có hỗ trợ structured output (ép JSON schema) không. Nếu không, post-check §8 là bắt buộc.
