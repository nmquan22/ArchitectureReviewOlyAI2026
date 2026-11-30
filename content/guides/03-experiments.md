# Sổ thí nghiệm: từ lỗi tới ablation có thể kiểm chứng

## Một run phải trả lời một câu hỏi

Ghi trước khi chạy: giả thuyết, thay đổi, nhóm mẫu kỳ vọng tốt hơn, rủi ro và stop rule. Ví dụ “vật mảnh bị mất sau resize” dẫn tới tăng crop resolution; “hai vật dính thành một” dẫn tới boundary/instance representation. Hai lỗi đó không cùng giải pháp dù đều làm PQ thấp.

| Run | Giả thuyết | Thay đổi duy nhất | Theo dõi bổ sung |
| --- | --- | --- | --- |
| 0 | Pipeline có thể học | Model nhỏ, overfit32 | Loss, predictions vẽ trực tiếp |
| 1 | Baseline tổng quát được | Full train/val split | Metric chính, phút, VRAM |
| 2 | Bottleneck A đúng | Targeted change A | Nhóm lỗi A và nhóm đối chứng |
| 3 | Bổ sung tín hiệu khác | Change B | Error overlap với baseline |
| 4 | A và B tương thích | A+B | Điểm gain so từng phần |
| 5 | Model diversity giúp | Seed/model khác | Ensemble gain trên frozen preds |
| 6 | Decision rule còn yếu | Threshold/postprocess/beam | Inference time và held-out score |

Bảy run là ví dụ ngân sách luyện tập, không phải requirement cuộc thi. Nếu run2 đã chỉ ra formulation sai, sửa đúng formulation trước khi tiêu hết danh sách.

## Những con số nên lưu

- Git commit, seed, split checksum, số train/val samples và class map.
- Model config, tokenizer config/vocab, augment, optimizer và LR schedule.
- Train time, inference time, peak VRAM và metric chính.
- Predictions theo original sample ID, raw logits/probabilities, output schema version.
- Một danh sách ví dụ sai đại diện, không chỉ score tổng.

Mẫu CSV ở `experiments/template.csv` là trống có header, để bạn ghi số thật. Không có score ablation được bịa sẵn.

## Các ablations sát những bài bạn đang luyện

| Bài | Baseline giữ cố định | Ablation1 | Ablation2 | Điều cần tránh |
| --- | --- | --- | --- | --- |
| Robot Chasing | Bản60đ, không rotation | Target-token readout | Stage/state readout | Stage giả từ future/GT test |
| Solar filament | U-Net + BCE/Dice | Threshold/min_area/merge | Boundary/topology hoặc instance head | Chỉ báo Dice khi chấm PQ |
| Brain Tumor | Supervised ResNet18 | BYOL cùng tổng budget | Pseudo-label soft/filtered | Aug phá lesion, fold leakage |
| SpartQA | Scratch encoder | Candidate head | Pair relation / graph2steps | Gold graph inference, order leak |
| DimABSA | Target/pair aware encoder | Boundary/link refinement | VA calibration/category constraint | Đánh giá MSE thay cF1 |
| OCR | CRNN+CTC | Width/length handling | Decoder/beam có constraint | Flip làm sai transcript |
| Cipher | Character baseline | Seen/unseen-agent splits | Constraint theo invariants thật | Giả định cipher trước khi đọc data |

## Khi nào dừng một hướng?

Dừng khi thay đổi không cải thiện nhóm lỗi dự kiến, khi gain nhỏ hơn dao động validation hoặc khi runtime làm mất budget cần thiết để nộp. Giữ checkpoint baseline và code inference hoạt động. Một mô hình mạnh nhưng không chạy kịp inference không phải solution cuối.

## Đọc paper/top solution theo sáu câu

1. Target, metric và split có giống bài của mình không?
2. Gain đến từ architecture, pretrained data, augment, ensemble hay compute?
3. Có dùng thông tin mà đề thi của mình không cho phép không?
4. Thành phần nhỏ nhất có thể chuyển sang scratch là gì?
5. Ablation trong paper chứng minh chính xác điều gì và trên dataset nào?
6. Thử nghiệm nào của mình có thể bác bỏ giả thuyết đó trong20–30phút?

Các paper gốc đã được tra nguồn trong từng chương. Khuyến nghị thực nghiệm trong tài liệu là phân tích thiết kế, chưa phải benchmark trên dataset thực của bạn.
