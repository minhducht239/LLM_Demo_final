# Dùng chung HuBERT cho bộ chấm và chẩn đoán MultiPA

Huấn luyện MultiPA gốc trên SpeechOcean762 từ HuBERT Base pretrained, rồi dùng checkpoint thu được để thêm các đầu chẩn đoán lỗi âm vị và lỗi từ trên L2-ARCTIC. Các đầu dự đoán dùng chung một encoder HuBERT và được triển khai trong cùng một checkpoint. Cách này cho phép tái sử dụng biểu diễn âm thanh của MultiPA và đánh giá độc lập các điểm gốc trên SpeechOcean762 cùng kết quả chẩn đoán trên L2-ARCTIC.
