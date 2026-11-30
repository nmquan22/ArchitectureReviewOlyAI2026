# Phân loại ảnh và backbone

## Mục tiêu và phạm vi

Project luyện một pipeline hoàn chỉnh trên **dữ liệu thật do bạn chuẩn bị**, từ manifest tới model/algorithm, đánh giá và prediction. Baseline được đặt tên theo cơ chế thực sự có code; các paper trong chương liên quan là tuyến nâng cấp cần nghiên cứu, không được mặc định là đã tái hiện trong baseline này.

## Lịch sử và động cơ

CNN nhỏ → residual learning → backbone hiện đại → kiểm tra resolution và data efficiency.

Mỗi bước giải một giới hạn: trước khi chọn phương pháp sau, xác định lỗi của phương pháp trước trên validation. Đọc chương liên quan bên dưới để xem phương trình, giả định, hình paper và phần mini-lab riêng của cơ chế đó. Giữ cả baseline đơn giản làm đối chứng.

## Pipeline, tensor và supervision

Encoder stride 4 → global average pooling → linear classifier. Có lựa chọn ResNet18, EfficientNet-B0, ConvNeXt-Tiny, Swin-T và ViT-B/16 bằng torchvision; tất cả weights=None.

Implementation cần đọc: [data.py](../../olympic/data.py), [vision.py](../../olympic/vision.py), [nlp.py](../../olympic/nlp.py), [tasks.py](../../olympic/tasks.py), [engine.py](../../olympic/engine.py), [inference.py](../../olympic/inference.py). Tìm theo task `classification` trong make_model và step để theo đường forward/target/loss/decoder, rồi đọc nhánh predict độc lập không cần test labels.

## Dataset và hợp đồng dữ liệu

Nguồn luyện phù hợp: **CIFAR-10/100, Oxford Flowers hoặc dữ liệu ImageFolder của đề**. Dùng split chính thức hoặc tách patient/video/document/identity theo task. Dataset lớn cần tải trước và kiểm tra điều kiện sử dụng của nguồn; project không tự tải dữ liệu hoặc checkpoint khi import/train.

Mỗi dòng JSONL là một mẫu:

```json
{"id": "sample-0001", "x": "images/a.png", "y": 0}
```

Paths tương đối được giải từ thư mục manifest; `.npy` giữ nguyên thứ tự trục ghi trong schema. RGB images thành CHW float [0,1]. Dense targets và input cùng geometry; flow/disparity giữ units pixel. Nếu các ảnh khác kích thước, dùng batch_size=1 hoặc chuẩn bị resize/crop/buckets có target transform đúng. Text dùng whitespace words; spans/heads/tags phải giữ indexing này. Train-only vocabulary được lưu cùng checkpoint.

File train/valid cần supervision của task. Test bỏ target labels, giữ input cần thiết như given entities, question/candidates hoặc first mask hợp lệ. Với few-shot, support manifest giữ nhãn và test/query bỏ nhãn. Split checker từ chối ID hoặc group trùng nếu field group có mặt.

## Chạy

Từ repository root sau khi cài [requirements-projects.txt](../../requirements-projects.txt):

```bash
python -m olympic.run train --config projects/cv-classification/config.json --train data/cv-classification/train.jsonl --valid data/cv-classification/valid.jsonl --output runs/cv-classification
python -m olympic.run predict --checkpoint runs/cv-classification/best.pt --data data/cv-classification/test.jsonl --output runs/cv-classification/predictions.json
```

Mở [practice.ipynb](practice.ipynb) để chạy lần lượt các bước và sửa paths. Config nằm trong [config.json](config.json). Một GPU tự được chọn khi có CUDA; CPU phù hợp kiểm tra nhỏ. Không có cam kết runtime 5 giờ trên dataset/GPU chưa đo.

Configs ablation đã có: digits, resnet18. Chạy cùng train/validation manifests và khác output directory để giữ kết quả đối chứng.

## Loss, đánh giá và artifacts

Runner chọn checkpoint bằng **macro_f1** trên validation. Loss và decoder được triển khai theo nhánh task, không suy metric từ training loss. Dataset/evaluator cụ thể có thể yêu cầu adaptation: AP nội bộ không hỗ trợ COCO crowd/area/maxDets; QA word-span exact chưa phải SQuAD EM/F1; coreference dùng pair-F1; relation baseline dùng given entities; generation/SSL loss chỉ là diagnostic. Khi nộp bài, dùng official evaluator và output schema của BTC.

Training lưu best.pt, last.pt, vocabulary, history, split hashes và runtime/VRAM. Resume kiểm tra config/vocabulary/data. Inference xuất mỗi record theo ID gốc; dense outputs là `.npy` với JSON index. JSON index là interchange format để viết formatter theo đề, không được coi là submission universal. Không có score benchmark điền sẵn.

## Ablation trong 5 giờ

Giữ split/augmentation; so CNN nhỏ và ResNet18 cùng thời gian, rồi mới đổi resolution.

0–30 phút: inspect schema/metric, overlay và overfit tiny subset. 30–90 phút: baseline thật và frozen validation predictions. 90–210 phút: 2–3 thay đổi có hypothesis riêng, ghi seconds và VRAM. 210–270 phút: train cấu hình tốt và kiểm inference từ checkpoint mới load. 270–300 phút: chạy formatter/evaluator, kiểm IDs, shape và giữ baseline fallback. Điều chỉnh theo thời gian đo thật.

## Debug và bài tập

1. Tự viết input/target/logit shape của một mẫu và một batch; xác định label IDs, mask và units.
2. Làm model overfit một nhóm nhỏ, xem prediction trực tiếp thay vì chỉ xem scalar loss.
3. Chọn một lỗi validation có tính hệ thống; đề xuất đúng một thay đổi và một đối chứng.
4. Chạy inference khi đã xóa toàn bộ test targets; kiểm tra output count/order.
5. Tái hiện baseline độc lập trước khi thêm cơ chế paper. Ghi rõ phần nào đã implement, phần nào đang là extension và nguồn supervision nào được phép.

## Chương và nguồn gốc liên quan

- [vision-01: Phân loại ảnh: CNN nhỏ, receptive field và pooling](../../content/vision/01-classification-cnn.md)
- [vision-02: Residual learning: từ CNN sâu tới ResNet](../../content/vision/02-resnet.md)
- [vision-03: EfficientNet và ConvNeXt: dùng compute vào đâu?](../../content/vision/03-efficientnet-convnext.md)
- [vision-04: Vision Transformer: patch token, attention và data efficiency](../../content/vision/04-vit.md)
- [vision-05: Swin và feature pyramid: feature toàn cục cần nhiều scale](../../content/vision/05-swin-fpn.md)
- [cvv2-008: Group-equivariant convolution và symmetry có cấu trúc](../../content/cvv2/008-group-equivariance.md)
- [cvv2-009: Token merging: correspondence, mass và attention efficiency](../../content/cvv2/009-token-merging.md)
- [cvv2-010: Scaling vision backbones: continuous position bias và normalization](../../content/cvv2/010-swin-v2.md)
- [cvv2-013: Class-incremental recognition với exemplars và distillation](../../content/cvv2/013-icarl.md)
- [cvv2-014: Continual learning: Fisher information và stability–plasticity](../../content/cvv2/014-ewc.md)
- [cvv2-019: Long-tailed recognition: prior correction và balanced softmax](../../content/cvv2/019-balanced-softmax.md)
- [cvv2-059: Synthetic-image forensics và generalization sang generator mới](../../content/cvv2/059-synthetic-detection.md)
- [cvv2-097: Hyperspectral representation: spectral neighborhoods và cross-layer fusion](../../content/cvv2/097-spectralformer.md)
