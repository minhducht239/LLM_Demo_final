# Thực nghiệm phát hiện lỗi phát âm tiếng Anh

Mục tiêu của dự án là tìm từ cần nghe lại trong một đoạn nói tự do dài, kèm mốc thời gian và lỗi âm vị nghi ngờ khi có đủ bằng chứng. Hai phép đo chính là **chẩn đoán lỗi âm vị trên L2-ARCTIC** và **tìm đúng từ có tag phát âm trên Speak & Improve (S&I)**.

## 1. Fine-tune nhận diện âm vị trên L2-ARCTIC

Notebook khởi tạo encoder từ `facebook/wav2vec2-base` và train Wav2Vec2-CTC với một đầu dự đoán ARPAbet mới. WAV và TextGrid thủ công của câu đọc cung cấp chuỗi âm nghe được. Khi đánh giá, chuỗi mô hình dự đoán được so với âm kỳ vọng để chẩn đoán lỗi thay, thiếu hoặc chèn âm.

Cả hai lượt chạy dùng 2.241 câu đọc train của 16 người, 583 câu đọc validation của 4 người, và 22 đoạn kể chuyện Suitcase của 4 người khác. Suitcase dùng các cụm khoảng 10 giây cắt theo TextGrid thủ công. Phép thử này sử dụng biên đoạn tham chiếu.

| Lượt train | Epoch được lưu | PER validation | PER Suitcase | F1 chẩn đoán Suitcase | Khớp nhãn / ngoài nhãn / bỏ sót |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 epoch | 5 | 16,15% | 21,55% | 33,16% | 97 / 239 / 152 |
| 10 epoch | 9 | 15,48% | 20,83% | 38,05% | 117 / 249 / 132 |

PER đo số phép chỉnh sửa chuỗi âm chia cho số âm tham chiếu. F1 chẩn đoán yêu cầu khớp vị trí, loại phép chỉnh sửa và âm dự đoán khi có thể đối chiếu. Notebook chọn checkpoint theo PER validation. Epoch 9 cũng có F1 validation cao nhất trong lượt 10 epoch, đạt 45,38%. Checkpoint epoch 9 hiện là ứng viên để kiểm thử chuyển miền.

[Notebook Kaggle](../../notebooks/05_l2_arctic_wav2vec2_ctc_kaggle.ipynb) · [Báo cáo lượt 5 epoch](../../outputs/results/outputs/l2_arctic_ctc/report.json) · [Báo cáo lượt 10 epoch](../../outputs/results2/outputs/l2_arctic_ctc/report.json) · [Log lượt 10 epoch](../../outputs/results2/outputs/l2_arctic_ctc/training_history.jsonl)

## 2. Chuyển miền zero-shot sang Speak & Improve

Checkpoint L2-ARCTIC được dùng để suy luận trên S&I, với trọng số giữ cố định. Transcript thủ công xác định từ tham chiếu. CMUdict cung cấp chuỗi âm kỳ vọng, và khoảng cách chỉnh sửa âm vị chuẩn hóa được dùng để xếp hạng từ nghi lỗi. Tag `pronunciation` chỉ dùng khi đối chiếu kết quả. Test S&I đo **vị trí từ được đánh dấu**, vì tag không mô tả cặp âm sai.

Thử nghiệm nhỏ lấy cùng 100 clip `seed=42` từ Train có transcript thủ công. Có 42 lượt từ được gắn tag và 2 clip trên 60 giây bị bỏ qua. Nhánh A lấy mốc Whisper ở các từ khớp với transcript. Nhánh B căn chỉnh trực tiếp transcript thủ công với audio bằng mô hình CTC tiếng Anh riêng, rồi dùng checkpoint L2-ARCTIC để nhận diện âm vị.

| Lượt suy luận | Từ chấm được | Từ có tag chấm được | Khớp tag ở ngưỡng 0,50 | Cảnh báo ngoài tag | Precision theo tag | Recall gồm từ chưa chấm | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 5, mốc Whisper, 100 clip | 3.382 | 20 | 18 | 2.894 | 0,62% | 42,86% | 0,52% |
| Epoch 5, căn chỉnh trực tiếp, 100 clip | 3.202 | 34 | 28 | 1.862 | 1,48% | 66,67% | 1,68% |
| Epoch 9, căn chỉnh trực tiếp, 100 clip | 3.292 | 35 | 31 | 1.940 | 1,57% | 73,81% | 2,08% |
| Epoch 5, căn chỉnh trực tiếp, 3.883 clip | 135.769 | 1.652 | 1.340 | 80.714 | 1,63% | 70,30% | 1,87% |

Lượt 3.883 clip có 182.340 lượt từ tham chiếu và 1.906 lượt được gắn tag. Pipeline xử lý 3.797 clip và bỏ qua 86 clip trên 60 giây. Lượt epoch 9 mới có kết quả trên mẫu 100 clip. Average precision được tính trên các từ chấm được, nên độ phủ khác nhau cũng ảnh hưởng khi so sánh. Các từ ngoài tag được tính là âm theo cách đánh giá này. Chúng vẫn có thể chứa lỗi chưa được người chú thích đánh dấu.

[Script đánh giá](../../src/eval/si_ctc_baseline.py) · [S&I index](../../S&I_dataset/index.json) · [Whisper 100 clip](../../outputs/si_ctc_baseline/report.json) · [Căn chỉnh 100 clip](../../outputs/si_ctc_baseline/forced_report.json) · [Căn chỉnh toàn bộ](../../outputs/si_ctc_baseline/forced_full_report.json) · [Epoch 9 trên S&I](../../outputs/si_ctc_baseline/forced_epoch9_report.json)

## 3. Kiểm tra chất lượng cảnh báo

Căn chỉnh trực tiếp đã giúp chấm được thêm từ có tag trong phép thử A/B. Tuy nhiên, ở ngưỡng 0,50, checkpoint epoch 9 vẫn báo nhiều từ ngoài tag trên S&I. Các khả năng cần phân biệt là biên từ lệch, biến thể phát âm chấp nhận được, âm vị bị mô hình nhận diện sai và lỗi thật chưa có tag.

Đã cắt **36 WAV cho lượt nghe chẩn đoán** từ nhánh căn chỉnh epoch 5, gồm 24 cảnh báo ngoài tag và 12 từ có tag. Bảng chấm để trống để người nghe tự đánh giá trước khi tham khảo dự đoán. Mẫu lấy có chủ đích và chưa được chấm, nên chưa dùng để ước lượng precision độc lập.

[Bảng nghe kiểm tra](../../outputs/si_ctc_baseline/listening_checklist.csv) · [Audio](../../outputs/si_ctc_baseline/listening_audio) · [Dữ liệu đối chiếu](../../outputs/si_ctc_baseline/listening_sample.json)

## 4. Phạm vi và bước tiếp theo

- **Bắt lỗi âm vị:** Suitcase đã kiểm tra lời nói tự do với biên đoạn thủ công. Phép thử nhận một bản thu dài, tự chia đoạn và trả mốc lỗi vẫn cần đánh giá riêng.
- **Phát hiện từ trên S&I:** nghe mẫu 36 đoạn, sau đó quyết định sửa căn chỉnh, chuẩn hóa biến thể hay huấn luyện đầu phân loại mức từ. Nếu train bằng tag S&I, chia theo bài nộp và giữ tập test riêng. Lượt epoch 9 trên toàn bộ 3.883 clip chưa chạy.
- **Điểm phát âm cả đoạn:** cần nhãn người chấm riêng để hiệu chỉnh. Baseline Ridge của S&I dự đoán điểm nói tổng hợp Part 1. Notebook WavLM trên SpeechOcean762 là thực nghiệm hồi quy độ chính xác phát âm cấp câu đọc. Các kết quả đó phục vụ những mục tiêu khác với phát hiện lỗi âm vị.

[Baseline Ridge](../../outputs/si_baseline/report.json) · [Notebook SpeechOcean762](../../notebooks/04_pytorch_wavlm_pronunciation.ipynb) · [Nghiên cứu về điểm phát âm riêng](ielts-pronunciation-band.md)
