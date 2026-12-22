# Wiki dự án

## Pronunciation (Định hướng Local CEFR hiện hành)

- [Phạm vi demo và nguồn tham chiếu](pronunciation-demo-2026-12-20.md) — Quyết định ngày 2026-12-20 về đầu vào, dữ liệu, phản hồi local và cách xử lý clip thiếu bằng chứng.
- [ADR-0001: Dùng bằng chứng âm học để chấm phát âm](../adr/0001-acoustic-evidence-for-pronunciation.md) — Tách bạch tầng tạo bằng chứng âm học và tầng diễn giải tiếng Việt bằng LLM local.
- [ADR-0002: Mở rộng luồng local theo 5 trụ cột CEFR](../adr/0002-local-pronunciation-evolution.md) — Chốt định hướng cải tiến ngày 2026-12-21 (5 trụ cột phát âm, lỗi deletion/cluster, gộp phiên Part 1, chuẩn hóa metrics và lộ trình hiệu chỉnh).
- [Báo cáo nghiên cứu, bộ chỉ số đánh giá & backlog cải tiến](../research/pronunciation-research-report.md) — Đối chiếu toàn diện mã nguồn, khung đánh giá 7 tầng (Audio + LLM) và checklist triển khai theo thứ tự ưu tiên.
- [Hướng xử lý 1: Hậu xử lý GOP & Bộ hiệu chỉnh mức từ cho `l2_arctic_ctc`](../research/approach-1-ctc-gop-word-calibrator.md) — Nâng cấp bước tính điểm S&I (lọc content words, biến thể UK, GOP Margin và Logistic/GBDT calibrator tách `submission`) không cần xử lý lại audio.
- [Hướng nghiên cứu 2: Tích hợp & đối chứng `KoelLabs/xlsr-english-01`](../research/approach-2-koellabs-xlsr-english-01.md) — Kế hoạch khảo sát 79 ký hiệu IPA, benchmark zero-shot sạch trên S&I (tránh data leakage L2-ARCTIC) và tích hợp vào `SegmentalAnalyzer`.
- [Hướng nghiên cứu 3: Checkpoint công khai chấm phát âm nói tự do (`OpenPA`, `SSL fine-tuning`, `OpenPronounce`)](../research/approach-3-pretrained-free-speech-scorers.md) — Phân tích tương thích môi trường, kế hoạch đối chứng Audio-Only vs. ASR/Cross-Attention và kiến trúc hợp nhất Hướng 2 + Hướng 3 cho Demo Local.
- [Khảo sát nguồn checkpoint công khai cho nói tự do](../research/pretrained-pronunciation-free-speech.md) — Tổng hợp thông số artifact, header Safetensors và benchmark gốc từ các repo/paper công khai.
