# Tái lập MultiPA trên Kaggle và thích nghi với L2-ARCTIC

Huấn luyện baseline trên **speechocean762** để tái lập MultiPA, sau đó dùng **L2-ARCTIC** để thử nghiệm phát hiện lỗi âm vị. MultiPA kết hợp HuBERT, RoBERTa và đặc trưng căn chỉnh Charsiu với hai nguồn văn bản. Bắt đầu từ đầu theo nghĩa của upstream là huấn luyện bộ chấm từ checkpoint HuBERT và các mô hình trích xuất đã tiền huấn luyện. Checkpoint bộ chấm do tác giả phát hành có thể dùng để kiểm tra suy luận độc lập. Các lệnh dưới đây được đối chiếu với mã tại commit `a8d83ec1d80f9db60e6d32227cb1c562ee5e6022`. Chưa chạy huấn luyện hoặc notebook Kaggle trong lần nghiên cứu này. [Bài báo Interspeech 2024](https://www.isca-archive.org/interspeech_2024/chen24c_interspeech.pdf) · [README tại commit đã kiểm tra](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/README.md) · [Checkpoint và dữ liệu pilot](https://huggingface.co/yuwchen/multipa/tree/main).

## 1. Chuẩn bị Kaggle

### Cell ngay sau khi clone

Tạo một code cell mới trên Kaggle và chạy đoạn dưới để kiểm tra môi trường đang dùng. Thư mục clone cung cấp mã nguồn. Trọng số pretrained và corpus cần được tải hoặc gắn riêng ở các bước tiếp theo.

```python
import sys
import shutil
import subprocess
from pathlib import Path
import torch

repo = Path('/kaggle/working/MultiPA')
assert (repo / 'model_assessment.py').is_file(), f'Không tìm thấy repo ở {repo}'
print('Python:', sys.version)
print('Interpreter:', sys.executable)
print('PyTorch:', torch.__version__)
print('CUDA của PyTorch:', torch.version.cuda)
print('GPU khả dụng:', torch.cuda.is_available())
for index in range(torch.cuda.device_count()):
    print('GPU', index, torch.cuda.get_device_name(index))
for executable in ['conda', 'micromamba', 'uv', 'ffmpeg']:
    print(executable, shutil.which(executable))
subprocess.run(['git', '-C', str(repo), 'rev-parse', '--short', 'HEAD'], check=True)
print('Input đã gắn:')
for entry in sorted(Path('/kaggle/input').iterdir()):
    print(entry)
```

Nếu GPU khả dụng là `False`, chọn GPU trong Settings → Accelerator rồi chạy lại. Dùng kết quả Python, CUDA và trình quản lý môi trường ở trên để dựng môi trường Python 3.9 cho recipe gốc. Các lệnh cài ở phần tiếp theo là recipe nguồn, cần chạy bằng interpreter của môi trường đó.

### Phạm vi đã chốt

- Chạy thử MultiPA gốc từ tiền xử lý đến đánh giá trên một tập nhỏ SpeechOcean762 ở cả chế độ closed và open. Xác nhận cache đầy đủ, loss hữu hạn, checkpoint tải lại được và evaluator đọc được kết quả.
- Sau lượt chạy thử, huấn luyện MultiPA gốc trên SpeechOcean762 từ HuBERT Base pretrained và lưu checkpoint để đối chiếu.
- Khởi tạo MultiPA mở rộng từ checkpoint đó. Các đầu chấm điểm gốc và đầu chẩn đoán lỗi âm vị, lỗi từ dùng chung encoder HuBERT trong một checkpoint triển khai. SpeechOcean762 cung cấp nhãn điểm gốc. TextGrid thủ công của L2-ARCTIC cung cấp nhãn cho các đầu chẩn đoán. Mỗi mẫu chỉ đóng góp loss cho các đầu có nhãn phù hợp.
- Đợt đầu trên L2-ARCTIC chạy ở chế độ closed: dùng câu đọc có sẵn làm văn bản tham chiếu khi suy luận, rồi đối chiếu lỗi dự đoán với TextGrid thủ công trên tập test tách theo người nói. Chế độ open là thí nghiệm mở rộng sau đợt đầu.
- Mô hình phát âm cung cấp bằng chứng có mốc thời gian cho clip nói tự do. LLM diễn giải bằng chứng thành phản hồi cho người học.

1. Tạo Python Notebook, chọn một GPU khả dụng trong **Settings → Accelerator** và bật **Internet** khi cần tải mã, gói và trọng số. Gắn kho dữ liệu được phép sử dụng qua **Add Input**, kiểm tra đường dẫn thực tế dưới `/kaggle/input`, rồi clone và giải nén vào `/kaggle/working` để các script có thể ghi. Nếu tắt Internet, cần chuẩn bị trước mã, wheel, dữ liệu, trọng số và cache phụ thuộc được phép gắn. Dùng **Save Version** để lưu checkpoint, log và kết quả dưới dạng Notebook Output, rồi gắn output vào notebook tiếp theo khi tiếp tục công việc. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [Kaggle GPU](https://www.kaggle.com/docs/efficient-gpu-usage).
2. Dùng Python 3.9 theo README. Nếu kernel Kaggle dùng bản khác, tạo môi trường Python 3.9 riêng (ví dụ dùng Conda nếu có) và gọi interpreter đó từ cell shell. Trong notebook, dùng `%cd` để đổi thư mục cho các cell sau hoặc đặt toàn bộ lệnh trong một cell `%%bash`. Kích hoạt môi trường trong mỗi cell shell hoặc gọi Python qua đường dẫn tuyệt đối. Chọn cặp PyTorch/torchaudio cùng bản phát hành và CUDA tương thích với GPU. Lệnh kiểm tra bên dưới cần chạy bằng đúng interpreter huấn luyện. [README MultiPA](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/README.md#requirement) · [PyTorch và torchaudio theo phiên bản](https://pytorch.org/get-started/previous-versions/).
3. Cài các gói theo README bằng Python trong môi trường riêng. Nếu bộ giải của pip báo metadata `omegaconf` không hợp lệ với fairseq, thử `python -m pip install 'pip<24.1'` trong môi trường đó. Kiểm tra `ffmpeg` có trong PATH. Ghi lại `pip freeze` sau khi import và load được các mô hình. Nếu gặp lỗi `weights_only` trên PyTorch 2.6+ khi đọc checkpoint fairseq hoặc cache NumPy do chính lần chạy tạo, kiểm tra nguồn tệp và tương thích bộ nạp trước khi thay đổi cách deserialize. [README MultiPA](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/README.md#requirement) · [Issue fairseq #5511](https://github.com/facebookresearch/fairseq/issues/5511) · [Whisper Setup](https://github.com/openai/whisper#setup) · [PyTorch Serialization](https://docs.pytorch.org/docs/stable/notes/serialization.html).

```bash
%%bash
cd /kaggle/working
git clone https://github.com/yuwchen/MultiPA.git
cd MultiPA
git checkout a8d83ec1d80f9db60e6d32227cb1c562ee5e6022
nvidia-smi
python --version
ffmpeg -version
python -m pip install fairseq soundfile
python -m pip install -U openai-whisper
python -m pip install transformers num2words pyctcdecode
python -m pip install https://github.com/kpu/kenlm/archive/master.zip
python -m pip install spacy==2.3.0 levenshtein nltk praatio g2pM librosa g2p-en pandas
python -m pip check
python -c 'import torch, torchaudio, fairseq, whisper, transformers; assert torch.cuda.is_available(); print(torch.__version__, torchaudio.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

Đặt HuBERT Base LS-960 tại `fairseq_hubert/hubert_base_ls960.pt` và `model.pt` cùng `dict.txt` của RoBERTa Base tại `fairseq_roberta/`. Lần chạy đầu còn cần tải Charsiu `charsiu/en_w2v2_fc_10ms`, tokenizer `charsiu/tokenizer_en_cmu`, Whisper `base.en` và `medium.en` cho các bước tương ứng, cùng tài nguyên NLTK cho từ điển và G2P. Thử nạp từng mô hình và trích đặc trưng một câu trước khi xử lý toàn bộ. Nếu chạy thử bộ chấm công bố, giải nén `model_assessment_val9_r1.zip` và trỏ `--ckptdir` vào thư mục thực tế chứa `PRO/best`. [HuBERT](https://github.com/facebookresearch/fairseq/tree/main/examples/hubert) · [RoBERTa](https://github.com/facebookresearch/fairseq/tree/main/examples/roberta) · [Bộ trích đặc trưng](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/get_training_features.py) · [Tokenizer Charsiu](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/processors.py) · [Tài nguyên NLTK](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/utils_assessment.py) · [Checkpoint tác giả](https://huggingface.co/yuwchen/multipa/tree/main).

## 2. Tái lập trên speechocean762

Tải SLR101 từ OpenSLR. Corpus gồm 5.000 câu tiếng Anh do người nói tiếng Quan thoại đọc, với năm người chấm độc lập. Gộp các thư mục `resource/`, `test/`, `train/` và `WAVE/` vào thư mục `speechocean762/` của checkout. Kiểm tra có `resource/scores-detail.json`, `resource/scores.json` và hai tệp `wav.scp`. Chạy từ thư mục gốc MultiPA, trừ hai script chuẩn bị dùng đường dẫn tương đối bên trong `speechocean762/`. [OpenSLR SLR101](https://www.openslr.org/101) · [README MultiPA](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/README.md).

```bash
# Từ /kaggle/working/MultiPA
(cd speechocean762 && python convert_wavfile.py && python create_training_and_testing_list.py)
python whisper_asr_all.py
python get_training_features.py
python model_assessment.py --outdir model_assessment
python test_closed.py --ckptdir model_assessment
python test_open.py --ckptdir model_assessment
mkdir -p gt_alignment_test
python get_gt_alignment.py
```

| Bước | Đầu ra và điểm kiểm tra |
| --- | --- |
| Chuẩn hóa và tạo danh sách | `WAVE/**/*.WAV` thành `wav/<id>.wav` mono 16 kHz. Danh sách train có năm dòng mỗi clip, một dòng mỗi người chấm. Định dạng `wav;A;F;P;T;word_accuracy_csv;word_stress_csv;word_total_csv;n_words`. Danh sách test có một tên WAV mỗi dòng. [Chuyển WAV](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/speechocean762/convert_wavfile.py) · [Tạo danh sách](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/speechocean762/create_training_and_testing_list.py) |
| ASR và cache | Whisper `base.en` ghi `whisper_results/speechocean_whisper_all_base_eng.csv` với `wavname,transcript`. Script bỏ qua tên đã có trong CSV khi chạy lại. Bộ trích dùng từ tham chiếu trong `scores.json` và transcript ASR để tạo bảy tệp `.pt` mỗi clip train, trong các thư mục con `pred_words_gt`, `features_p`, `features_w`, `phone_vector`, `gt_word_embed`, `asr_word_embed`, `word_phone_map` của `feature_base`. So khớp ID, số từ và đủ bảy tệp trước khi train. Xem `error_list.txt` vì script bắt lỗi từng mẫu và có thể chạy xong khi cache thiếu. [Whisper](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/whisper_asr_all.py) · [Đặc trưng](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/get_training_features.py) · [Dataset](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/dataloader.py) |
| Train | Batch 2, SGD với learning rate 0,00005 và momentum 0,7, tổng bảy MSE, tối đa 9 epoch, patience 2. Checkpoint tốt nhất là `model_assessment/PRO/best`. Dùng thư mục output mới cho từng lần chạy. `--finetune_from_checkpoint` nạp trọng số từ `PRO/best` và khởi tạo SGD mới. Script gọi CUDA trực tiếp trong forward và validation. [Training](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/model_assessment.py) |
| Suy luận | Closed lấy transcript tham chiếu và ASR `base.en`. Open dùng `medium.en` làm transcript căn chỉnh và `base.en` cho nhánh ASR còn lại. Kết quả ở `Results/model_assessment_speechocean762_test_gtb.txt` và `Results/model_assessment_speechocean762_test_mb.txt`. Đếm `Valid` và kiểm tra số từ khớp số điểm trước khi tính metric. [Closed](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/test_closed.py) · [Open](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/test_open.py) |

Trước khi chạy `python evaluation_speechocean_closed.py` và `python evaluation_speechocean_open.py`, sửa đối số của lời gọi `get_prediction(...)` cuối mỗi file thành đường dẫn kết quả tương ứng. Trong evaluator open, đặt `gt_alignment_dir = './gt_alignment_test'` khớp với nơi `get_gt_alignment.py` ghi. Mã tạo alignment cần thư mục tồn tại trước. Đánh giá cấp từ ở chế độ open phải ghép từ ASR với từ tham chiếu. Completeness ở chế độ closed là tỷ lệ từ có đoạn căn chỉnh dài hơn 0,07 giây, tính ngoài mô hình. Ghi cả tỷ lệ mẫu hợp lệ vì evaluator có quy tắc thế điểm khi suy luận lỗi. [Tạo alignment](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/get_gt_alignment.py) · [Đánh giá closed](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/evaluation_speechocean_closed.py) · [Đánh giá open](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/evaluation_speechocean_open.py).

Mốc PCC trong README, theo thứ tự accuracy/fluency/prosody/total cấp câu và accuracy/stress/total cấp từ, là **0,73/0,79/0,78/0,76 và 0,52/0,19/0,53** cho closed, **0,70/0,77/0,76/0,73 và 0,42/0,24/0,44** cho open. README ghi kết quả bài báo được lấy trung bình từ năm mô hình với seed khác nhau. Script đặt seed Python 1984 và chia train/validation 90/10 theo dòng sau shuffle. Vì các dòng cùng clip có thể rơi vào hai tập, và loader dùng tên WAV làm khóa nhãn khiến dòng sau ghi đè nhãn của dòng trước trong cùng split, hãy ghi rõ khi báo cáo recipe nguyên bản. Với thí nghiệm thích nghi, chia theo người nói trước khi tạo các dòng và quy định rõ cách gộp nhãn chấm. [README MultiPA](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/README.md) · [Chia tập](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/model_assessment.py) · [Loader](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/dataloader.py).

**Kiểm tra trước khi dùng phiên GPU dài.** Chạy thử trong checkout Kaggle riêng với một nhóm nhỏ clip train, test và cả câu có từ lặp. Xác nhận cache hoàn chỉnh, loss hữu hạn, tạo được `PRO/best`, reload cho cả closed và open và evaluator đọc đúng đường dẫn. Theo dõi GPU và dung lượng bằng `nvidia-smi` và `df -h /kaggle/working`. Lưu commit, phiên bản môi trường, manifest split, CSV ASR, log lỗi, checkpoint và kết quả trước khi hết phiên. Một lượt chạy đủ tập test mới đủ để đối chiếu mốc PCC. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [Training](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/model_assessment.py).

## 3. Đề xuất adapter L2-ARCTIC

Lượt mở rộng đầu tiên có thể giữ cố định HuBERT và các thành phần chấm điểm hiện có trong khi huấn luyện các đầu chẩn đoán mới. Nếu cần cải thiện kết quả L2-ARCTIC bằng cách fine-tune encoder chung, thử xen kẽ batch từ hai corpus, sau đó đối chiếu PCC SpeechOcean762 với checkpoint gốc và F1 chẩn đoán trên L2-ARCTIC.

### Thứ tự cell cho notebook L2-ARCTIC closed

| Cell | Việc thực hiện | Kiểm tra trước khi chuyển bước |
| --- | --- | --- |
| 1. Môi trường | Dùng GPU và checkout đã ghim ở mục 1. Gắn corpus và output của lượt SpeechOcean762 qua Add Input. Đọc input từ `/kaggle/input`, ghi cache và kết quả vào `/kaggle/working`. | PyTorch nhận CUDA. Nạp được HuBERT, các thành phần trích đặc trưng và checkpoint MultiPA. |
| 2. Manifest | Ghép WAV, câu đọc và TextGrid thủ công theo người nói và ID câu. Chuẩn hóa audio, tạo ba manifest train/dev/test theo người nói và lưu danh sách speaker. | Ba nhóm speaker không giao nhau. Đếm clip, từ, âm vị và lỗi theo từng split. |
| 3. Đặc trưng | Tạo chuỗi âm vị kỳ vọng từ câu đọc. Căn chỉnh bằng audio và câu đọc. Giữ các nhánh đặc trưng nguồn của MultiPA, gồm transcript ASR cho nhánh dùng ASR. Lưu cache theo ID clip. | Xem thử câu có từ lặp, lỗi thiếu âm và lỗi chèn âm. Đối chiếu số từ, mốc thời gian và số nhãn hợp lệ. |
| 4. Nhãn và đầu dự đoán | Dùng TextGrid để ghép nhãn thủ công vào vị trí từ và âm vị đích. Lấy biểu diễn theo khung từ cùng encoder HuBERT cho đầu âm vị. Dùng biểu diễn theo từ của MultiPA cho đầu phát hiện từ nghi lỗi. | Các vị trí thiếu nhãn hoặc ghép mơ hồ được loại khỏi loss. TextGrid thủ công chỉ dùng tạo nhãn và đối chiếu kết quả. |
| 5. Huấn luyện | Nạp checkpoint MultiPA gốc, đóng băng các tham số hiện có ở lượt đầu và tối ưu các đầu mới. Chạy thử vài batch trước khi chạy train/dev đầy đủ. | Loss hữu hạn, đầu mới nhận gradient, checkpoint tải lại được. Chọn epoch và ngưỡng trên dev. |
| 6. Đánh giá và lưu | Suy luận closed trên test với audio và câu đọc. Ghi precision, recall, F1 cấp từ và cấp âm vị, số mẫu theo loại lỗi và tỷ lệ vị trí căn chỉnh được. Lưu checkpoint mở rộng, manifest, cấu hình, lịch sử train và dự đoán qua Save Version. | Đối chiếu điểm bộ chấm gốc trên cùng mẫu SpeechOcean762 trước và sau khi mở rộng. Kiểm tra một số cảnh báo có mốc nghe lại. |

Đầu chẩn đoán âm vị cần biểu diễn từng vị trí âm đích và khoảng xen giữa. Lỗi thiếu âm gắn với vị trí âm đích và có thể không có đoạn âm thanh riêng. Lỗi chèn gắn với khoảng xen giữa các âm. Đầu từ có thể học nhãn dương khi ít nhất một lỗi được gán chắc chắn cho từ đó. Các đầu này cần được triển khai trong adapter trước khi có thể chạy cell 4–6. Script `model_assessment.py` upstream đọc nhãn SpeechOcean762 và tính bảy loss hồi quy. [Forward và training upstream](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/model_assessment.py) · [Chú giải thủ công L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/) · [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks).

Lấy corpus từ biểu mẫu của PSI Lab và ghi phiên bản. Bộ đọc gồm 24 người nói, 26.867 bản ghi và 3.599 bản ghi có chú giải thủ công. WAV gốc 44,1 kHz, kèm transcript, TextGrid căn chỉnh tự động trong `textgrid/` và TextGrid thủ công trong `annotation/`. Bản 5.0 có thêm `suitcase_corpus`, khoảng 26 phút kể chuyện tự phát từ 22 người nói đã xuất hiện trong bộ đọc. Corpus có giấy phép CC BY-NC 4.0. Trên Kaggle, dùng input hạn chế truy cập cho thí nghiệm phi thương mại và giữ thông tin ghi công. [Trang tải và giấy phép PSI Lab](https://psi.engr.tamu.edu/l2-arctic-corpus/) · [Tài liệu corpus](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/).

| Nhãn MultiPA | Tín hiệu L2-ARCTIC và cách dùng đề xuất |
| --- | --- |
| Accuracy cấp từ và câu | Dẫn xuất nhãn phụ từ lỗi âm vị thủ công. Ví dụ gắn cờ từ có ít nhất một lỗi được ánh xạ rõ. Có thể tổng hợp tỷ lệ lỗi trên số âm vị đích ở câu, ghi rõ quy tắc đếm insertion và denominator. Các chỉ số này có ý nghĩa riêng, khác thang điểm người chấm speechocean762. |
| Fluency, prosody, total cấp câu và stress, total cấp từ | Giữ nhãn thiếu. Timing có thể dùng cho nghiên cứu proxy được đặt tên riêng. Các head hồi quy cùng thang MultiPA cần nhãn người chấm theo rubric hoặc các batch speechocean762 để tiếp tục giám sát. |
| Completeness cấp từ | Dùng prompt cho thí nghiệm closed. Xóa âm vị `d` không đủ chứng minh bỏ cả một từ. Cần nhãn bỏ từ riêng nếu muốn đánh giá heuristic thời lượng. |

Nguồn nhãn và các đầu ra đối chiếu. [Tài liệu TextGrid PSI Lab](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/) · [Các head và loss MultiPA](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/model_assessment.py).

1. **Manifest và split.** Tạo `clip_id` gồm speaker ID và ID utterance để tránh đụng tên prompt. Ghi đường dẫn audio, prompt, L1, transcript ASR, phạm vi annotation, split và phiên bản chuẩn hóa. Resample 16 kHz mono. Chia theo speaker, cân đối L1 khi có thể. Nếu dùng suitcase làm test open, loại các speaker test đó khỏi train/dev bộ đọc. Khi cần đo khả năng tổng quát sang prompt mới, thêm thí nghiệm tách prompt riêng. [Cấu trúc và danh sách speaker](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/) · [Loader upstream](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/dataloader.py).
2. **Phân tích annotation.** Đọc tier `words` và `phones`. Lưu cặp âm vị đích và âm được nghe cùng mã `s` (thay), `a` (thêm), `d` (xóa), giữ dấu `*` và `err` để truy vết. Phân biệt im lặng và vùng thiếu nhãn. Ghép với token bằng thứ tự và khoảng thời gian, đặt quy tắc biên cho insertion giữa hai từ, đánh dấu trường hợp mơ hồ. Clip chỉ có forced alignment dùng được cho ASR hoặc đánh giá độ phủ, với mask tắt cho nhãn lỗi thủ công. [Quy ước chú giải PSI Lab](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/).
3. **Thay hợp đồng loader và training.** Cho bộ trích nhận audio, transcript căn chỉnh và transcript ASR từ manifest thay cho JSON/CSV gắn cứng của speechocean762. Giữ cache tách theo corpus, cấu hình và chế độ closed/open. Trả nhãn theo task cùng mask cho nhãn thiếu, alignment mơ hồ và padding. Chuẩn hóa loss theo số phần tử hợp lệ và bỏ qua task trong batch với mask rỗng. Trước tiên có thể cố định encoder và huấn luyện head nhị phân riêng cho lỗi từ. Nếu mục tiêu là giữ bộ chấm gốc, so sánh đóng băng các head gốc với huấn luyện xen kẽ batch speechocean762 và L2-ARCTIC. Thêm head âm vị cần biểu diễn theo khoảng phone và evaluator tương ứng. [Bộ trích](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/get_training_features.py) · [Loader và padding](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/dataloader.py) · [Loss upstream](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/model_assessment.py).
4. **Đánh giá.** So sánh với baseline chưa thích nghi trên cùng split. Báo precision/recall/F1 cho lỗi từ hoặc âm vị, số mẫu theo nhóm lỗi, WER của ASR và tỷ lệ từ ghép được. Báo PCC trên speechocean762 riêng để đo thay đổi năng lực chấm theo rubric gốc. Nếu kiểm tra open trên bộ đọc, ẩn prompt lúc suy luận và chỉ dùng khi tính metric. Với suitcase, dùng transcript thủ công làm tham chiếu đánh giá khi có. So kết quả có transcript tham chiếu với kết quả chỉ có ASR để thấy ảnh hưởng của nhận dạng. [Đánh giá open upstream](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/evaluation_speechocean_open.py) · [Suitcase corpus](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/).

## 4. Speak & Improve và triển khai với LLM

**Speak & Improve Corpus 2025** bổ sung khoảng 315 giờ lời nói tự phát có mức CEFR tổng thể mang tính chỉ báo, với khoảng 55 giờ được chép tay, đánh dấu disfluency và sửa lỗi ngôn ngữ. Dùng split train/dev/eval chính thức cho đề xuất đo WER trên phần có transcript hoặc huấn luyện head CEFR thứ bậc riêng. Điểm CEFR tổng thể không cung cấp giám sát trực tiếp cho bảy head phát âm. Với bản ghi dài, nếu thử head CEFR thì tổng hợp các đoạn về đúng đơn vị gán nhãn theo corpus trước khi tính loss và metric. Giấy phép giới hạn vào nghiên cứu và giáo dục phi thương mại, cấm lưu trữ corpus trực tuyến và yêu cầu chấp thuận trước bằng văn bản để công bố hoặc phân phối sản phẩm dẫn xuất. Vì vậy chạy nhánh này cục bộ theo điều khoản Cambridge. Dùng dữ liệu demo khác có quyền triển khai phù hợp. [Trang corpus và điều khoản Cambridge, mục 3–9](https://researchdatasets.cambridge.org/datasets/speak-and-improve-corpus-2025) · [Bài báo corpus](https://doi.org/10.17863/CAM.114333).

**Luồng triển khai đề xuất.** Dịch vụ nhận audio và chế độ bài nói, chuẩn hóa rồi chạy ASR, căn chỉnh và bộ chấm. Trả kết quả có cấu trúc gồm phiên bản mô hình, chế độ, nguồn transcript, điểm theo từng head, từ kèm khoảng thời gian, trạng thái hợp lệ và phạm vi từ ghép được. LLM nhận các bằng chứng đó để viết phản hồi tiếng Việt, trích dẫn từ và thời điểm nếu có. Điểm số lấy trực tiếp từ bộ chấm. Khi căn chỉnh thất bại hoặc âm thanh thiếu, phản hồi nêu phần cần thu lại. Chỉ đưa chẩn đoán lỗi âm vị khi có đầu ra phù hợp từ head đã được đánh giá, và chỉ hiển thị mức CEFR nếu có mô hình CEFR đã kiểm định cho ngữ cảnh đó. [Bài báo MultiPA](https://www.isca-archive.org/interspeech_2024/chen24c_interspeech.pdf) · [CLI suy luận](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/api.py).

Kiểm tra nhanh bằng `python api.py --inputdir /path/to/wav --ckptdir model_assessment`. CLI mặc định dùng open, in kết quả ra stdout và chia đoạn theo Whisper khi audio dài từ 15 giây rồi lấy trung bình điểm câu theo đoạn. Khi chuyển thành dịch vụ, kiểm thử audio rỗng, câu lặp từ, lệch độ dài mảng điểm, và các mốc thời gian tuyệt đối qua ranh giới đoạn. Mã ghép nhiều đoạn hiện dùng `w_acc` khi nối `w_total`, nên cần sửa và xác minh độ dài các mảng trước khi dùng kết quả dài. Với API LLM bên ngoài, chỉ gửi dữ liệu người dùng đã cho phép và đáp ứng điều khoản của nguồn tương ứng. Cambridge giới hạn việc sử dụng corpus với LLM theo hướng dẫn bảo mật trên trang phát hành. [CLI và nhánh ghép đoạn](https://github.com/yuwchen/MultiPA/blob/a8d83ec1d80f9db60e6d32227cb1c562ee5e6022/api.py) · [Hướng dẫn bảo mật dữ liệu Cambridge](https://researchdatasets.cambridge.org/datasets/speak-and-improve-corpus-2025).
