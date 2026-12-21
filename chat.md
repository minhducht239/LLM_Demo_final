Nếu sử dụng chấm riêng phần pronounciation trong tài liệu này thì bài báo đang sử dụng mô hình, train và xử lý như thế nào

Mình sẽ mở các bài báo trong project để xem bài nào thực sự chấm riêng Pronunciation, và họ train, xử lý ra sao.

Trong các bài báo về dữ liệu và chấm điểm, chỉ Zhou & Yu (CISAI 2025) có nhánh chấm Pronunciation riêng. Tuy nhiên bài này mô tả quá sơ sài để làm lại được.

Cách Zhou & Yu làm

Dữ liệu

10.000 mẫu 16 kHz, 6 giọng (accent), tuổi 18–45, 3 mức trình độ
Gồm 4.000 mẫu mức từ (2–5 s), 4.000 mức câu (5–15 s), 2.000 mức đoạn (15–30 s)
5 giáo viên chấm độ chính xác phát âm, độ trôi chảy và ngữ điệu
Chia train/val/test 7:2:1

Xử lý audio

Giảm nhiễu (giữ đặc điểm accent) và cắt đầu cuối thích nghi
Pre-emphasis dựa trên wavelet, MFCC đa độ phân giải
F0 bằng autocorrelation, năng lượng ngắn hạn, đặc trưng nhịp, trọng âm và ngữ điệu

Mô hình

Đa nhiệm với 3 nhánh: phát âm, độ trôi chảy, ngữ điệu
Kiến trúc song song CNN-LSTM (4 lớp tích chập có residual) và Transformer
Nhánh phát âm dùng ma trận điểm mức phoneme, so khớp phoneme có tính đến accent, ngưỡng thay đổi theo trình độ
Ba nhánh được trộn bằng lớp fusion, trọng số phát âm 0,3–0,5, trôi chảy 0,3–0,45, ngữ điệu 0,2–0,4

Kết quả báo cáo

Phát âm: 92,3% (nhận dạng thích nghi accent) và 87,6% (nhận dạng âm theo ngữ cảnh)
Toàn hệ thống: Pearson 0,87 so với người chấm
Những gì bài không nói
Loss, optimizer, learning rate, batch size, số epoch
Có dùng mô hình pretrained không, căn phoneme bằng công cụ gì
Thang điểm, cách gộp điểm của 5 người chấm, độ đồng thuận giữa họ
"Accuracy" được tính thế nào, và tương quan riêng cho phát âm

Độ trễ cũng được ghi không thống nhất (dưới 200 ms, dưới 150 ms, 180 ms). Vì vậy chỉ nên tham khảo ý tưởng kiến trúc, đúng như PIPELINE.md đã ghi, và không nên lấy các con số làm mốc so sánh.

Các bài còn lại
S&I Corpus: chỉ có điểm holistic, trong đó phát âm được tính gộp. Có nhãn pronunciation mức từ, nhưng người gán được yêu cầu bỏ qua lỗi accent và chỉ đánh lỗi từ vựng.
LearnerVoice: fine-tune Whisper cho ASR, không chấm phát âm.
Ảnh hưởng tới pipeline của bạn

S10 yêu cầu "pronunciation/holistic scorer lệch ≤ 0.5 band", nhưng S&I không có điểm phát âm riêng để train scorer đó. Đề xuất của mình (không lấy từ các bài trên):

Căn phoneme, rồi tính GOP từ một mô hình âm học wav2vec2.
Train một mô hình hồi quy nhỏ, hoặc GOPT, trên speechocean762, bộ này có điểm phát âm mức phoneme, từ và câu.
Kiểm tra lại trên một tập nhỏ câu trả lời Part 1 do giáo viên chấm riêng Pronunciation.

Bước 3 cần thiết vì speechocean762 là giọng đọc của người nói tiếng Trung, khác với nói tự do và khác với người Việt.

Tôi đang chia một nhánh mới tập trung chủ yếu vào pronounciation và quy trình để chấm điểm thì cần chú ý đến mô hình và sử dụng để chấm điểm như thế nào

Điều quan trọng nhất là câu trả lời Part 1 không có văn bản chuẩn cho trước, trong khi nhiều mô hình chấm phát âm được thiết kế cho bài đọc.

1. Chốt xem "điểm phát âm" gồm những gì

GOP chỉ đo âm đơn lẻ. Tiêu chí Pronunciation của IELTS rộng hơn, nên cần đo đủ:

Thành phần	Cách đo
Phụ âm, nguyên âm	GOP, tỉ lệ thay/xoá/chèn âm
Trọng âm từ	độ dài, F0, cường độ so với từ điển
Nhịp và chia cụm	nPVI, vị trí ngắt nghỉ
Ngữ điệu	biên độ và hướng F0
Độ dễ hiểu	ASR nhận đúng từ nội dung đến đâu
2. Chọn mô hình theo từng bậc
Bậc	Mô hình	Khi nào dùng
1	GOP và đặc trưng ở bảng trên, đưa vào Ridge hoặc gradient boosting	Làm trước, dễ giải thích, cần ít dữ liệu
2	GOPT: Transformer trên đặc trưng GOP, học đa nhiệm	Khi cần điểm ở mức phoneme, từ và câu
3	Fine-tune wav2vec2/WavLM ra thẳng điểm	Khi đã có nhiều dữ liệu được giáo viên chấm

Cho bước nhận dạng phoneme, có thể thử facebook/wav2vec2-xlsr-53-espeak-cv-ft. Với bài nói tự do, nên đọc thêm HiPPO, một mô hình được thiết kế cho đầu vào không có kịch bản. arxiv arxiv

3. Quy trình chấm
Lấy transcript bằng ASR giữ nguyên ấp úng và lỗi. ASR tự "sửa" từ sẽ làm sai chuỗi phoneme chuẩn.
Tạo phoneme chuẩn, chấp nhận cả biến thể Anh, Mỹ và dạng yếu.
Căn thời gian rồi trích đặc trưng. Cách GOP truyền thống phải cắt sẵn đoạn phoneme, còn GOP-SF trong cùng bài đó bỏ được bước này. arxiv
Gộp mọi câu trả lời của một người rồi mới ra band, vì một câu Part 1 quá ngắn.
Hiệu chỉnh theo điểm giáo viên. GOP thô không phải là band.
4. Những bẫy cần tránh
Kỳ vọng quá cao từ benchmark: trên speechocean762, tương quan mức phoneme chỉ khoảng 0,59–0,70.
Lệch đối tượng: bộ này gồm 250 người nói tiếng Trung, có cả trẻ em. Người Việt hay bỏ âm cuối và cụm phụ âm, nên phải kiểm tra riêng. arxiv
Accent không đồng nghĩa với lỗi: phạt nặng những lỗi làm người nghe hiểu sai.
Lẫn với fluency: nói chậm không nên tự động bị điểm phát âm thấp.
Tự xác nhận: mô hình dùng để lọc audio tổng hợp ở S10 không nên là mô hình dùng để đánh giá cuối.
5. Đánh giá

Test trên audio thật, chia theo người nói. Báo cáo Pearson, RMSE và tỉ lệ lệch trong ±0,5 band cho từng band, rồi so với độ đồng thuận giữa hai giáo viên.

Việc nên chuẩn bị sớm nhất là một tập Part 1 của người Việt, khoảng 100–200 người, mỗi bài hai giáo viên chấm riêng Pronunciation. Con số này là ước lượng khởi điểm của mình.

Bạn có muốn mình đưa kế hoạch nhánh này lên Whiteboard không?