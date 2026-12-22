# Đánh giá phát âm tiếng Anh

Phạm vi của demo là một đoạn trả lời nói tự do bằng tiếng Anh, tương tự IELTS Speaking Part 1.

## Ngôn ngữ dự án

**Clip nói tự do**  
Một đoạn ghi âm lời trả lời tiếng Anh không có văn bản đọc cho trước. Điểm và nhận xét trong demo mô tả phần thể hiện trong clip đó.

**Điểm nói tổng hợp S&I**  
Điểm nói tổng hợp do Speak & Improve cung cấp cho phần thi hoặc cả bài nộp. Điểm bao gồm nhiều khía cạnh của năng lực nói.

**Khoảng IELTS Band gợi ý (IELTS Pronunciation Band 1–9)**  
Thang điểm đầu ra duy nhất của LLM Examiner theo 6 *key indicators* của IELTS Speaking Pronunciation (thay thế thang tham chiếu cũ theo [ADR-0003](docs/adr/0003-ielts-band-for-examiner.md)). Khoảng band gợi ý được ánh xạ tạm từ điểm `OpenPA (0–10)` và luôn đi kèm khoảng bất định `±0.5` cho tới khi được hiệu chỉnh trên nhãn giám khảo người.

**Thẻ bằng chứng (Evidence Card)**  
Bản tóm tắt ngắn gọn, tất định do Python dựng từ tầng âm học (`SCORE_ANCHOR`, `CONFIRMED_PATTERNS` gắn ID `P1, P2...`, `REVIEW_ONLY`, `PROSODY` theo phân vị, `DATA_QUALITY`) làm đầu vào duy nhất cho LLM Examiner thay vì JSON thô.

**Mẫu lỗi (`error_pattern`)**  
Khóa chuẩn hóa cho từng kiểu sai khác âm vị đã xác nhận (ví dụ `sub:ʌ>ɑ`, `del_final:t`, `del_final:z`), dùng để gom các lần lặp trong Evidence Card và tra cứu tất định ghi chú sư phạm + bài luyện tập trong `pattern_notes.json`.

**Nhãn lỗi phát âm mức từ S&I**  
Đánh dấu của người chú thích cho một từ có lỗi phát âm từ vựng trong transcript Speak & Improve. Đơn vị của nhãn là từ.

**Bằng chứng phát âm**  
Đoạn âm thanh đi kèm nhận định về cách phát âm, chẳng hạn một từ có dấu hiệu thay âm hoặc lược âm cuối, với mốc thời gian để người học nghe lại.

**Từ nên nghe lại**  
Từ xuất hiện chênh lệch âm học đáng kể giữa âm vị quan sát và từ điển nhưng chưa đủ điều kiện khẳng định một lỗi cụ thể; người học có thể phát riêng đoạn ghi âm của từ đó để tự kiểm tra.

**Phiên nói Part 1**  
Tập hợp nhiều **Clip nói tự do** (thường 3–6 câu trả lời) của cùng một thí sinh trong phần thi Part 1, được gộp lại trước khi ước lượng mức phát âm tổng để giảm nhiễu so với một câu đơn lẻ.

**Độ tải chức năng (Functional Load)**  
Mức độ ảnh hưởng của một sai khác âm vị đến khả năng người nghe hiểu đúng từ; lỗi làm lẫn nghĩa hoặc mất âm cuối quan trọng bị xếp mức cao hơn biến thể giọng vùng miền (*accent*).

**Khoảng band (`band_range`)**  
Khoảng IELTS Band gợi ý (ví dụ `[6.0, 7.0]`) do Examiner trả về. Đây là ước lượng tạm từ bằng chứng âm học, chưa hiệu chỉnh với nhãn giám khảo người. Trường này thay cho `level` của thang cũ, và `band_range = None` khi bằng chứng không đủ.

**Đánh giá chọn lọc (Selective Prediction)**  
Cơ chế chủ động từ chối gán khoảng band (`band_range = None`) khi đoạn thu quá ngắn, nhiễu hoặc độ phủ bằng chứng thấp, được đo đồng thời bằng tỷ lệ phủ (*Coverage*) và sai số trên phần được chấm (*Selective MAE / AURC*).

**Chẩn đoán lỗi âm vị**

Nhận định về một âm bị thay, thiếu hoặc chèn so với cách đọc kỳ vọng của từ.

**Phản hồi phát âm**

Lời giải thích cho người học dựa trên bằng chứng phát âm đã chọn, có thể kèm gợi ý luyện tập.

