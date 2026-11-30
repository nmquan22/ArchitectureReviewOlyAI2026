# Học representation với dữ liệu chưa nhãn

## Mục tiêu và phạm vi

Project luyện một pipeline hoàn chỉnh trên **dữ liệu thật do bạn chuẩn bị**, từ manifest tới model/algorithm, đánh giá và prediction. Baseline được đặt tên theo cơ chế thực sự có code; các paper trong chương liên quan là tuyến nâng cấp cần nghiên cứu, không được mặc định là đã tái hiện trong baseline này.

## Lịch sử và động cơ

Supervised ít nhãn → two-view contrastive → EMA teacher → variance/covariance constraints.

Mỗi bước giải một giới hạn: trước khi chọn phương pháp sau, xác định lỗi của phương pháp trước trên validation. Đọc chương liên quan bên dưới để xem phương trình, giả định, hình paper và phần mini-lab riêng của cơ chế đó. Giữ cả baseline đơn giản làm đối chứng.

## Pipeline, tensor và supervision

Có SimCLR, BYOL và VICReg ở mức CNN ảnh hoàn chỉnh. Hai views hiện dùng nhiễu nhẹ và horizontal flip; đây là baseline view pipeline cần chỉnh theo semantics. Lưu encoder để làm linear probe, không chọn kết luận theo SSL loss.

Implementation cần đọc: [data.py](../../olympic/data.py), [vision.py](../../olympic/vision.py), [nlp.py](../../olympic/nlp.py), [tasks.py](../../olympic/tasks.py), [engine.py](../../olympic/engine.py), [inference.py](../../olympic/inference.py). Tìm theo task `ssl` trong make_model và step để theo đường forward/target/loss/decoder, rồi đọc nhánh predict độc lập không cần test labels.

## Dataset và hợp đồng dữ liệu

Nguồn luyện phù hợp: **Ảnh train chưa nhãn được phép sử dụng; downstream split của đề**. Dùng split chính thức hoặc tách patient/video/document/identity theo task. Dataset lớn cần tải trước và kiểm tra điều kiện sử dụng của nguồn; project không tự tải dữ liệu hoặc checkpoint khi import/train.

Mỗi dòng JSONL là một mẫu:

```json
{"id": "sample-0001", "x": "images/a.png"}
```

Paths tương đối được giải từ thư mục manifest; `.npy` giữ nguyên thứ tự trục ghi trong schema. RGB images thành CHW float [0,1]. Dense targets và input cùng geometry; flow/disparity giữ units pixel. Nếu các ảnh khác kích thước, dùng batch_size=1 hoặc chuẩn bị resize/crop/buckets có target transform đúng. Text dùng whitespace words; spans/heads/tags phải giữ indexing này. Train-only vocabulary được lưu cùng checkpoint.

File train/valid cần supervision của task. Test bỏ target labels, giữ input cần thiết như given entities, question/candidates hoặc first mask hợp lệ. Với few-shot, support manifest giữ nhãn và test/query bỏ nhãn. Split checker từ chối ID hoặc group trùng nếu field group có mặt.

## Chạy

Từ repository root sau khi cài [requirements-projects.txt](../../requirements-projects.txt):

```bash
python -m olympic.run train --config projects/cv-ssl/config.json --train data/cv-ssl/train.jsonl --valid data/cv-ssl/valid.jsonl --output runs/cv-ssl
python -m olympic.run predict --checkpoint runs/cv-ssl/best.pt --data data/cv-ssl/test.jsonl --output runs/cv-ssl/predictions.json
```

Mở [practice.ipynb](practice.ipynb) để chạy lần lượt các bước và sửa paths. Config nằm trong [config.json](config.json). Một GPU tự được chọn khi có CUDA; CPU phù hợp kiểm tra nhỏ. Không có cam kết runtime 5 giờ trên dataset/GPU chưa đo.

Configs ablation đã có: simclr, byol, vicreg. Chạy cùng train/validation manifests và khác output directory để giữ kết quả đối chứng.

## Loss, đánh giá và artifacts

Runner chọn checkpoint bằng **loss** trên validation. Loss và decoder được triển khai theo nhánh task, không suy metric từ training loss. Dataset/evaluator cụ thể có thể yêu cầu adaptation: AP nội bộ không hỗ trợ COCO crowd/area/maxDets; QA word-span exact chưa phải SQuAD EM/F1; coreference dùng pair-F1; relation baseline dùng given entities; generation/SSL loss chỉ là diagnostic. Khi nộp bài, dùng official evaluator và output schema của BTC.

Training lưu best.pt, last.pt, vocabulary, history, split hashes và runtime/VRAM. Resume kiểm tra config/vocabulary/data. Inference xuất mỗi record theo ID gốc; dense outputs là `.npy` với JSON index. JSON index là interchange format để viết formatter theo đề, không được coi là submission universal. Không có score benchmark điền sẵn.

## Ablation trong 5 giờ

So supervised và SSL + supervised dưới cùng tổng thời gian. Kiểm tra feature variance, linear probe và độ nhạy với crop/noise.

0–30 phút: inspect schema/metric, overlay và overfit tiny subset. 30–90 phút: baseline thật và frozen validation predictions. 90–210 phút: 2–3 thay đổi có hypothesis riêng, ghi seconds và VRAM. 210–270 phút: train cấu hình tốt và kiểm inference từ checkpoint mới load. 270–300 phút: chạy formatter/evaluator, kiểm IDs, shape và giữ baseline fallback. Điều chỉnh theo thời gian đo thật.

## Debug và bài tập

1. Tự viết input/target/logit shape của một mẫu và một batch; xác định label IDs, mask và units.
2. Làm model overfit một nhóm nhỏ, xem prediction trực tiếp thay vì chỉ xem scalar loss.
3. Chọn một lỗi validation có tính hệ thống; đề xuất đúng một thay đổi và một đối chứng.
4. Chạy inference khi đã xóa toàn bộ test targets; kiểm tra output count/order.
5. Tái hiện baseline độc lập trước khi thêm cơ chế paper. Ghi rõ phần nào đã implement, phần nào đang là extension và nguồn supervision nào được phép.

## Chương và nguồn gốc liên quan

- [vision-29: Self-supervised learning: SimCLR → BYOL và EMA teacher](../../content/vision/29-ssl-byol.md)
- [vision-30: Semi-supervised: pseudo-label, OOF teacher và consistency](../../content/vision/30-pseudo-labeling.md)
- [cvv2-001: Masked modeling: visible-only encoder và mục tiêu tái dựng](../../content/cvv2/001-mae.md)
- [cvv2-002: Self-distillation không nhãn: centering, sharpening và teacher dynamics](../../content/cvv2/002-dino.md)
- [cvv2-003: Chống collapse bằng variance–invariance–covariance](../../content/cvv2/003-vicreg.md)
- [cvv2-004: Online clustering và optimal transport cho representation](../../content/cvv2/004-swav.md)
- [cvv2-005: Distillation ở mức patch và semantic tokenizer](../../content/cvv2/005-ibot.md)
- [cvv2-006: Curated data và dense features trong visual foundation encoders](../../content/cvv2/006-dinov2.md)
- [cvv2-007: Predictive representation trong latent space thay pixel reconstruction](../../content/cvv2/007-ijepa.md)

## Đánh giá downstream bằng linear probe

Encoder đã học được freeze; LogisticRegression fit trên labeled training features rồi chấm labeled validation. Bước này phân biệt representation hữu ích với objective SSL giảm đơn thuần:

```bash
python -m olympic.run linear-probe --checkpoint runs/cv-ssl/best.pt --train data/cv-ssl/labeled_train.jsonl --valid data/cv-ssl/labeled_valid.jsonl --test data/cv-ssl/labeled_test.jsonl --output runs/cv-ssl/probe
```

Các manifests probe có schema ảnh/classification; test không cần labels. So với encoder random và supervised baseline cùng tổng ngân sách.
