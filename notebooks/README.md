# Notebooks Thực nghiệm trên Google Colab & Kaggle GPU

## Chạy thử PyTorch với SpeechOcean762

[Notebook 04](04_pytorch_wavlm_pronunciation.ipynb) chạy độc lập với repo Python. Dùng notebook này để so sánh WavLM đóng băng và WavLM + LoRA trên điểm độ chính xác phát âm cấp câu đọc. Bắt đầu với `SMOKE = True`, sau đó chạy lại với `SMOKE = False` nếu muốn đánh giá đầy đủ. Chạy cùng seed cho cả hai giá trị `USE_LORA`; điểm validation chọn checkpoint, tập test dùng ở cuối lượt chạy.

Trên Colab, tải notebook qua menu File rồi chọn GPU trong Runtime. Trên Kaggle, import notebook, chọn GPU trong Accelerator và bật Internet để tải dữ liệu cùng checkpoint công khai. File kết quả nằm trong `outputs/wavlm_so762_*`. Bộ Speak & Improve của dự án được xử lý local.

Nếu đã chạy cell cài đặt của bản Notebook 04 cũ, hãy bắt đầu phiên Colab/Kaggle mới và chạy cell cài đặt trong bản cập nhật trước khi import. Bản cập nhật dùng Transformers 5 và đọc trực tiếp SpeechOcean762 từ file Parquet với PyArrow để tránh giới hạn phiên bản Hub và fsspec của thư viện cũ.

## Notebook thực nghiệm cũ

Thư mục này chứa 3 notebook chuẩn hóa để đẩy toàn bộ khối lượng huấn luyện & benchmark quy mô lớn lên **Kaggle GPU (`P100 16GB` / `T4 x2` — 30 giờ/tuần miễn phí)** hoặc **Google Colab (`T4 16GB`)**, giải phóng máy cục bộ và mở rộng quy mô test lên **500–2,500 mẫu**.

## Thứ tự chạy chuẩn (Pipeline 3 bước)

| Thứ tự | Notebook | Phụ trách | Quy mô & Phần cứng | Đầu ra chính |
| :---: | :--- | :---: | :--- | :--- |
| **1** | `01_train_eval_lora_speechocean762.ipynb` | **TV3** | Train 2,500 / **Full Test 2,500 câu** `speechocean762` (Kaggle P100/T4, ~15–20 phút) | `checkpoints/wavlm_lora_so762`, `lora_predictions_so762_test.jsonl`, `p4_lora_so762_metrics.csv`, `p4_lora_scatter.png` |
| **2** | `02_extract_acoustic_and_mdd_l2arctic.ipynb` | **TV1** | **500–2,500 câu** `speechocean762` + **6 nhóm L1 `L2-ARCTIC`** (GPU T4/P100) | `so762_test_evidence.jsonl` (Contract 1 cache), bảng MDD (`F1/FAR/FRR/PER/DER`) & Multi-L1 Fairness |
| **3** | `03_ablation_groq_and_speech_llm.ipynb` | **TV2 + TV3** | **500–1,000 câu stratified** (`B0..P5` xoay vòng 4 key Groq) + **Bonus `P6: Qwen2-Audio-7B` 4-bit** | `ablation_summary.csv`, bảng Evidence Grounding/Hallucination, biểu đồ nạp vào **Tab 4 Streamlit** |

## Mẹo chạy ổn định không mất dữ liệu
1. **Kaggle Secrets / Colab Secrets:** Lưu biến môi trường `GROQ_API_KEYS_POOL` chứa 4 API key của 4 thành viên cách nhau bằng dấu phẩy (`key1,key2,key3,key4`) để tăng gấp 4 lần thông lượng và tránh rate-limit.
2. **Checkpoint tự nối tiếp (Resume):** Mọi file `.jsonl` đều ghi từng dòng và tự bỏ qua các `sample_id` đã chạy xong nếu phiên Colab/Kaggle bị ngắt kết nối.
3. **Đồng bộ kết quả về Demo cục bộ:** Tải file `outputs/nb03_ablation/ablation_summary.csv`, `p4_lora_scatter.png` và thư mục trọng số `checkpoints/wavlm_lora_so762` về `d:\LLM_Demo_final\` (không commit file `.pt`/`.bin` nặng lên Git).
