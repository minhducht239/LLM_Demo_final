# Mở rộng luồng đánh giá phát âm local theo 5 trụ cột CEFR

Trạng thái: đầu ra thang CEFR trong tài liệu này đã bị thay thế bởi [ADR-0003](0003-ielts-band-for-examiner.md) (IELTS Pronunciation Band).

Ngày 2026-12-21, nhóm chốt tiếp tục phát triển trên luồng demo **chạy local theo mức phát âm tham chiếu CEFR A2–C1** (tiếp nối [ADR-0001](0001-acoustic-evidence-for-pronunciation.md)) thay vì duy trì song song hai kiến trúc Cloud IELTS và Local CEFR.

Bản demo đầu mới dùng khoảng cách âm vị trung bình (`phone_edit_ratio`) và khóa chặt nhận diện lỗi ở 1 phụ âm thay thế, dẫn đến bỏ sót lỗi lược phụ âm cuối, rút gọn cụm phụ âm và chưa đưa trọng âm, nhịp, ngữ điệu vào đánh giá. Giai đoạn cải tiến mở rộng luồng local theo 5 quyết định:

1. **Đo đủ 5 trụ cột CEFR Phonological Control:** bổ sung trọng âm từ (giữ nhãn trọng âm từ điển `0/1/2`), nhịp điệu theo nguyên âm/âm tiết (`nPVI`), hướng ngữ điệu $F_0$ và độ dễ hiểu từ nội dung, đồng thời nối trực tiếp `ProsodySummary` vào `PronunciationAssessor`.
2. **Mở khóa lỗi đặc trưng người Việt & chấp nhận đa biến thể giọng:** hỗ trợ phát âm chuẩn Anh-Mỹ (US), Anh-Anh (UK) và dạng yếu (*weak forms*); bổ sung nhánh phát hiện lược phụ âm cuối và rút gọn cụm phụ âm có gắn trọng số tải chức năng (*Functional Load*), đối chiếu `wav2vec2-lv-60` vs `wav2vec2-xlsr-53` và khảo sát GOP-SF.
3. **Hỗ trợ gộp cấp phiên nói Part 1 & giữ Selective Prediction:** cho phép gộp nhiều clip trả lời của cùng một thí sinh trước khi ước lượng mức CEFR tổng, vẫn giữ nguyên nguyên tắc báo chưa đủ dữ liệu (`level = None`) khi tín hiệu hoặc độ phủ không đạt ngưỡng.
4. **Chuẩn hóa đo lường trước khi tối ưu mô hình:** khắc phục các lỗ hổng trong `src/eval/metrics.py` (thêm `Evidence Recall/F1`, kiểm tra chặt IPA/timestamp, tách grounding `intonation` vs `rhythm`, thêm CEFR ordinal, Selective Prediction `AURC`, phân tách lỗi S/D/I và kiểm định bootstrap).
5. **Tách bạch benchmark và lộ trình hiệu chỉnh người chấm:** giữ `si_baseline.py` (S&I holistic) và `notebooks/04` (SpeechOcean762 read speech) là thực nghiệm tham chiếu độc lập; hướng tới tập kiểm chứng Part 1 người Việt (2 giáo viên chấm riêng Pronunciation) để hiệu chỉnh ngưỡng CEFR A2–C1 và huấn luyện bộ chấm Bậc 1 (Ridge / GBDT).

Chi tiết phân tích và kế hoạch triển khai nằm tại [Báo cáo nghiên cứu và lộ trình cải tiến](../research/pronunciation-research-report.md).
