# Phạm vi demo và nguồn tham chiếu

Ngày 2026-12-20, nhóm chọn một clip nói tự do tiếng Anh tương tự IELTS Speaking Part 1. Demo ưu tiên một luồng Streamlit chạy local. Mô hình âm học tính điểm và tạo bằng chứng theo từ, còn LLM local viết giải thích tiếng Việt dựa trên bằng chứng. [Quyết định kiến trúc](../adr/0001-acoustic-evidence-for-pronunciation.md) · [Thuật ngữ](../../GLOSSARY.md)

Ngày 2026-12-20, nhóm chọn CEFR làm nguồn tham chiếu cho bản đầu vì chưa có tập clip được chấm IELTS Pronunciation riêng. Điểm nói tổng hợp S&I có thể làm nhãn cho thực nghiệm dự đoán năng lực nói. Để mô tả phát âm, CEFR Phonological Control cung cấp tiêu chí về độ dễ hiểu, phát âm từng âm và ngữ điệu, nhịp, trọng âm. Bảng đối chiếu IELTS–CEFR do IELTS công bố áp dụng cho điểm IELTS Overall. Sau khi xem xét các thang hiển thị, nhóm chọn mức phát âm tham chiếu CEFR A2–C1. [Council of Europe](https://www.coe.int/en/web/common-european-framework-reference-languages/phonological-competence) · [IELTS và CEFR](https://ielts.org/organisations/ielts-for-organisations/compare-ielts/ielts-and-the-cefr)

Ngày 2026-12-20, kiểm kê local xác nhận 1.400 clip Train Part 1 ghép đủ audio với transcript thủ công. Có 392 lượt xuất hiện của nhãn lỗi phát âm mức từ, nằm trong 279 clip. Hai file khác chứa tag phát âm có mã clip chưa khớp audio local. Đơn vị chia train và validation nội bộ là bài nộp. [Kết quả kiểm kê](t3-thread://v2/f6266fb4-8718-4271-9e94-b62f67baa52d/thread:delegated-task:command%3Amcp%3A111c6cf1-9002-436e-98d8-3fe0f4bd9e24%3Adelegate-task%3A695a4f07-3ef0-4e88-ba95-177b346f3988)

Ngày 2026-12-20, nhóm đồng ý demo chỉ hiện điểm tổng khi đoạn thu đủ bằng chứng. Với clip quá ngắn, quá nhiễu hoặc căn chỉnh kém, demo báo chưa đủ dữ liệu để chấm và vẫn trình bày được các lỗi có bằng chứng riêng.

Ngày 2026-12-20, lượt huấn luyện Ridge trên dữ liệu S&I Train dùng 292 bài nộp để fit và 73 bài nộp để đánh giá. Kết quả dự đoán điểm nói tổng hợp Part 1 đạt MAE 0,457 và RMSE 0,545. Kết quả này đo khả năng dự đoán điểm tổng hợp. [Báo cáo lượt chạy](../../outputs/si_baseline/report.json)

Ngày 2026-12-20, bản demo dùng khoảng cách âm vị trung bình trên các từ có đủ bằng chứng để ước lượng mức phát âm tham chiếu. Lỗi hiển thị cho người học cần thêm kiểm tra âm học ở từng từ. Các ngưỡng A2–C1 là ngưỡng thử nghiệm vì nhóm chưa có nhãn phát âm CEFR do người chấm.

Ngày 2026-12-20, lượt kiểm tra 10 clip S&I Train Part 1 thu được phép đo có ngữ cảnh ở 231 trong 337 từ ASR nhận diện. Không có lỗi thay âm nào vượt ngưỡng hiển thị trong lượt này. Một clip khác được tải qua Streamlit khi tắt truy cập Hugging Face và hiển thị kết quả tham chiếu từ 33 từ có bằng chứng. [Kiểm thử và cải thiện độ phủ âm vị trên clip thật](t3-thread://v2/f6266fb4-8718-4271-9e94-b62f67baa52d/thread:delegated-task:command%3Amcp%3A90ba5c4b-aeea-4122-b9fc-ed86896fbbdd%3Adelegate-task%3A9d94e0f5-1144-4dec-83d2-06bd6868f73b)

Ngày 2026-12-20, lượt kiểm tra bổ sung trên 12 clip có tổng cộng 50 lượt đánh dấu lỗi mức từ trả được mức tham chiếu cho 9 clip. Không có lỗi thay âm nào vượt ngưỡng hiển thị. Demo bổ sung mục **Từ nên nghe lại**, cho phép nghe đoạn chứa khác biệt âm học khi bằng chứng chưa đủ để xác định một lỗi cụ thể.
