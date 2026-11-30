# Lộ trình ôn và chiến thuật 5 giờ

Bạn đã học attention, MHA/MQA/GQA, RoPE, FFN, KV cache và decoding. Giá trị của bộ này là nối kiến thức đó vào **target → loss → output → metric → failure mode**, rồi chọn một thay đổi có lý do. Kiến trúc lớn hơn không tự tạo lợi thế nếu formulation sai hoặc không đủ thời gian hội tụ.

## Cách đọc một chương

1. Đọc hợp đồng dữ liệu và tự nói được shape input, target và logits.
2. Che bảng nâng cấp, tự giải thích vì sao baseline có thể thất bại.
3. Theo sơ đồ để chỉ ra chỗ tính feature chung, chỗ phụ thuộc task và đường loss đi qua.
4. Chạy ví dụ thư viện. Đổi một shape/target có chủ đích rồi đoán lỗi trước khi chạy.
5. Trả lời câu tự kiểm tra; chọn một ablation có thể kiểm chứng trên dữ liệu thật.

Ví dụ dùng tensor tổng hợp là **API smoke test**, không phải solution full dataset và không chứng minh chất lượng. Chương nào lược phần matcher, target builder hoặc autoregressive loop đã ghi rõ.

## Thứ tự học đề xuất cho bạn

| Buổi | Vision | NLP | Sản phẩm phải tự làm được |
| --- | --- | --- | --- |
| 1 | 01–06: backbone, target, imbalance | 01–08: tokenization, encoder, heads | Tạo model scratch, chọn CE/BCE/MSE đúng |
| 2 | 08–14: localization, detector, AP | 09–12: BIO, CRF, span, relation | Vẽ bbox/NER targets và debug mapping |
| 3 | 15–19: semantic, U-Net, FPN, topology | 13–18: ABSA và DimABSA | Giải thích Dice vs PQ, pair F1 vs cF1 |
| 4 | 20–22: instance/panoptic | 19–21: QA, candidates, graphs | Chọn đúng output formulation, đo oracle recall |
| 5 | 24–26: OCR detection/recognition | 24–28: seq2seq, T5, decoder, cipher | Viết input shift, masks, stopping đúng |
| 6 | 23,27–32: keypoint/video/SSL/robot | 22–23,29–32: retrieval, hierarchy, long text | Phân tích errors và lập run tiếp có hypothesis |

Ưu tiên A là có ích trực tiếp cho pipeline thi. Ưu tiên B là nên hiểu và chọn lọc thực nghiệm; không phải dự đoán xác suất đề ra hoặc thứ hạng kiến trúc.

## Kịch bản thi 5 giờ cho hai task

Đây là kế hoạch khởi đầu, cần chỉnh theo GPU và độ khó. Không coi các con số là benchmark runtime H100/MIG.

| Phút | Việc làm | Tiêu chí kết thúc |
| --- | --- | --- |
| 0–20 | Đọc metric/rules; inspect samples, labels, split, sample submission | Có data contract và formatter chạy được |
| 20–50 | Baseline nhỏ; overfit 16–32 samples; submit/check local format | Loss hữu hạn, output schema đúng, baseline end-to-end |
| 50–110 | Train baseline thật; trong lúc chờ phân tích data/errors task còn lại | Có validation độc lập và checkpoint an toàn |
| 110–190 | 2–3 ablations theo bottleneck lớn nhất | Mỗi run chỉ có một giả thuyết chính |
| 190–240 | Train cấu hình tốt; cân nhắc seed/model bổ sung nếu có lợi validation | Tổng inference nằm trong giới hạn |
| 240–275 | Ensemble/threshold/postprocess trên predictions đã lưu | Điểm tăng trên val và class/sample alignment đúng |
| 275–300 | Freeze pipeline, chạy inference clean, kiểm submission và code tái chạy | Có output cuối và phương án fallback |

Nếu GPU train chậm, giảm số trials và ưu tiên model hội tụ. Nếu metric scoring/inference chậm, profile sớm và giữ thời gian nhiều hơn ở cuối.

## Chọn run tiếp theo bằng evidence

| Triệu chứng | Kiểm tra trước | Thử nghiệm có động cơ |
| --- | --- | --- |
| Không overfit nổi 32 samples | Target, mask, gradient, LR, transform | Sửa pipeline trước tăng model |
| Train rất tốt, val kém | Leakage, domain shift, augment, capacity | Regularize/split phù hợp, không mặc định tăng depth |
| Dice tốt, PQ thấp | Merge/split, threshold, min_area | Instance targets/postprocess, boundary head |
| NER token accuracy cao, entity F1 thấp | O dominance, subword offsets, boundaries | Alignment, CRF/span head theo lỗi |
| QA chọn vật kém, yes/no tốt | Candidate recall và mapping | Candidate-conditioned head rồi reasoning |
| OCR toàn blank | CTC lengths, repeated chars, resize width | Giữ width, sửa target/blank rồi decoder |
| DimABSA MSE giảm, cF1 đứng | Pair extraction, category, format | Tách oracle VA và end-to-end evaluation |

## Giới hạn thực tế

Bộ tài liệu giúp luyện cách chọn và kiểm chứng phương án. Không có bằng chứng nào cho phép bảo đảm Top 1 từ số chương đã đọc. Mục tiêu thực hành là rút ngắn thời gian từ lỗi quan sát được tới một thử nghiệm đúng, giữ baseline có thể nộp và tránh tự đánh lừa bằng validation rò rỉ.
