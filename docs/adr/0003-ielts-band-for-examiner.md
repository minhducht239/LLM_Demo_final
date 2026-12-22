# Chuyển đầu ra LLM Examiner sang thang điểm IELTS Pronunciation Band (1–9)

Ngày 2026-12-22, nhóm thống nhất chuyển thang điểm đầu ra của **LLM Examiner** từ *Mức phát âm tham chiếu CEFR A2–C1* (theo [ADR-0002](0002-local-pronunciation-evolution.md)) sang **IELTS Pronunciation Band (1–9)** theo chiến lược [llm-examiner-strategy.md](../../llm-examiner-strategy.md).

## Bối cảnh và lý do

1. **Bộ tiêu chí công khai đầy đủ và rõ ràng:** IELTS Speaking Band Descriptors (bản công khai) phân tách tường minh 6 *key indicators* của riêng tiêu chí Pronunciation (*range of phonological features*, *control*, *stress/rhythm/intonation*, *chunking*, *intelligibility*, *L1 accent effect*), kèm các nghiên cứu thực nghiệm về hành vi chấm điểm của giám khảo (Yates et al. 2011; Isaacs et al. 2015; Seedhouse et al. 2014).
2. **Tách bạch vai trò chấm điểm âm học và diễn giải LLM:** `OpenPA` (Whisper-medium + LoRA) đảm nhiệm điểm âm học gốc thang 0–10 và ánh xạ tạm sang một **khoảng IELTS Band gợi ý** (ví dụ `6.0–7.0`, luôn gắn cảnh báo *chưa hiệu chỉnh trên nhãn giám khảo người*); LLM không được phép lệch quá `±0.5` band ngoài khoảng này và phải viện dẫn đúng các *key indicators* và mã bằng chứng (`P1, P2, ...`) trong **Evidence Card**.
3. **Loại bỏ thang phụ chưa kiểm định:** Các điểm phụ `sub_scores` cũ (`segmental`, `stress_and_rhythm`, `intonation`, `intelligibility`) bị loại khỏi output chính của examiner vì không tồn tại trong band descriptors chính thức và chưa có nhãn chấm để kiểm định.
4. **Hạn chế minh bạch:** Hệ thống **không** báo cáo "độ chính xác band IELTS" cho tới khi có ít nhất ~30 clip nói tự do được $\ge 2$ người chấm độc lập theo rubric IELTS Pronunciation.

## Hệ quả kỹ thuật

- `GLOSSARY.md` cập nhật thuật ngữ sang **Khoảng IELTS Band gợi ý**, **Thẻ bằng chứng (Evidence Card)**, **Mẫu lỗi (`error_pattern`)**, và giữ **Điểm nói tổng hợp S&I** làm dữ liệu phân vị *prosody* tham chiếu.
- `data/rag_kb/` tổ chức lại thành 4 kho tri thức tất định theo thang IELTS (`ielts_band_descriptors.json`, `prosody_norms.json`, `pattern_notes.json`, `anchors.json`).
- Tầng âm học (`src/pronunciation.py`) tiếp tục giữ cổng Selective Prediction (trả về `None` khi thiếu bằng chứng) và sửa lỗi dịch biên (A3) + lọc bằng chứng (A6) trước khi đưa vào LLM Examiner (`B1–B4`).
