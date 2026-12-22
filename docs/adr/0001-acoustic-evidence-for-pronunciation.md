# Dùng bằng chứng âm học để chấm phát âm

Trạng thái: đầu ra thang CEFR trong tài liệu này đã bị thay thế bởi [ADR-0003](0003-ielts-band-for-examiner.md) (IELTS Pronunciation Band).

Demo đánh giá một clip tiếng Anh nói tự do và hiển thị mức phát âm tham chiếu CEFR từ A2 đến C1. Nhánh âm học chịu trách nhiệm tạo bằng chứng và phát hiện lỗi, còn LLM chạy local diễn giải các bằng chứng đã chọn thành phản hồi tiếng Việt.

Lời nói tự do cần ASR để ước đoán từ và mốc thời gian. Scorer phân tích audio theo từ và kiểm tra các cách đọc hợp lệ để mỗi lỗi được hiển thị có đoạn âm thanh đối chiếu. Cách tổ chức này cho phép đo chất lượng chấm điểm và chất lượng phản hồi độc lập với nhau.

Bản đầu tham chiếu tiêu chí phát âm rõ trong CEFR Phonological Control. Mức hiển thị là một ước lượng thử nghiệm từ bằng chứng âm vị. Điểm nói tổng hợp của Speak & Improve là nhãn cho thực nghiệm phụ về năng lực nói.

Nếu clip không có đủ bằng chứng để chấm, demo hiển thị trạng thái chưa đủ dữ liệu và vẫn có thể trình bày từng lỗi đã xác định được.
