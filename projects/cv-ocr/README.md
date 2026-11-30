# OCR recognition

## Mục tiêu và phạm vi

Project luyện một pipeline hoàn chỉnh trên **dữ liệu thật do bạn chuẩn bị**, từ manifest tới model/algorithm, đánh giá và prediction. Baseline được đặt tên theo cơ chế thực sự có code; các paper trong chương liên quan là tuyến nâng cấp cần nghiên cứu, không được mặc định là đã tái hiện trong baseline này.

## Lịch sử và động cơ

Feature theo cột → CRNN/CTC alignment → attention decoder → rectification và language refinement.

Mỗi bước giải một giới hạn: trước khi chọn phương pháp sau, xác định lỗi của phương pháp trước trên validation. Đọc chương liên quan bên dưới để xem phương trình, giả định, hình paper và phần mini-lab riêng của cơ chế đó. Giữ cả baseline đơn giản làm đối chứng.

## Pipeline, tensor và supervision

Shared CNN giữ width thành time steps, pooling theo chiều cao, BiLSTM và CTC. Vocabulary ký tự fit train; blank=0. Kiểm tra T phải đủ cho cả repeated characters. Crop cùng kích thước trong mỗi batch, ưu tiên width buckets.

Implementation cần đọc: [data.py](../../olympic/data.py), [vision.py](../../olympic/vision.py), [nlp.py](../../olympic/nlp.py), [tasks.py](../../olympic/tasks.py), [engine.py](../../olympic/engine.py), [inference.py](../../olympic/inference.py). Tìm theo task `ocr` trong make_model và step để theo đường forward/target/loss/decoder, rồi đọc nhánh predict độc lập không cần test labels.

## Dataset và hợp đồng dữ liệu

Nguồn luyện phù hợp: **IAM, IIIT5K, SVT hoặc text crops của đề**. Dùng split chính thức hoặc tách patient/video/document/identity theo task. Dataset lớn cần tải trước và kiểm tra điều kiện sử dụng của nguồn; project không tự tải dữ liệu hoặc checkpoint khi import/train.

Mỗi dòng JSONL là một mẫu:

```json
{"id": "sample-0001", "x": "crops/a.png", "transcript": "hello"}
```

Paths tương đối được giải từ thư mục manifest; `.npy` giữ nguyên thứ tự trục ghi trong schema. RGB images thành CHW float [0,1]. Dense targets và input cùng geometry; flow/disparity giữ units pixel. Nếu các ảnh khác kích thước, dùng batch_size=1 hoặc chuẩn bị resize/crop/buckets có target transform đúng. Text dùng whitespace words; spans/heads/tags phải giữ indexing này. Train-only vocabulary được lưu cùng checkpoint.

File train/valid cần supervision của task. Test bỏ target labels, giữ input cần thiết như given entities, question/candidates hoặc first mask hợp lệ. Với few-shot, support manifest giữ nhãn và test/query bỏ nhãn. Split checker từ chối ID hoặc group trùng nếu field group có mặt.

## Chạy

Từ repository root sau khi cài [requirements-projects.txt](../../requirements-projects.txt):

```bash
python -m olympic.run train --config projects/cv-ocr/config.json --train data/cv-ocr/train.jsonl --valid data/cv-ocr/valid.jsonl --output runs/cv-ocr
python -m olympic.run predict --checkpoint runs/cv-ocr/best.pt --data data/cv-ocr/test.jsonl --output runs/cv-ocr/predictions.json
```

Mở [practice.ipynb](practice.ipynb) để chạy lần lượt các bước và sửa paths. Config nằm trong [config.json](config.json). Một GPU tự được chọn khi có CUDA; CPU phù hợp kiểm tra nhỏ. Không có cam kết runtime 5 giờ trên dataset/GPU chưa đo.

Configs ablation đã có: attention. Chạy cùng train/validation manifests và khác output directory để giữ kết quả đối chứng.

## Loss, đánh giá và artifacts

Runner chọn checkpoint bằng **cer** trên validation. Loss và decoder được triển khai theo nhánh task, không suy metric từ training loss. Dataset/evaluator cụ thể có thể yêu cầu adaptation: AP nội bộ không hỗ trợ COCO crowd/area/maxDets; QA word-span exact chưa phải SQuAD EM/F1; coreference dùng pair-F1; relation baseline dùng given entities; generation/SSL loss chỉ là diagnostic. Khi nộp bài, dùng official evaluator và output schema của BTC.

Training lưu best.pt, last.pt, vocabulary, history, split hashes và runtime/VRAM. Resume kiểm tra config/vocabulary/data. Inference xuất mỗi record theo ID gốc; dense outputs là `.npy` với JSON index. JSON index là interchange format để viết formatter theo đề, không được coi là submission universal. Không có score benchmark điền sẵn.

## Ablation trong 5 giờ

Giữ aspect ratio/width trước tăng decoder. So CTC greedy và decoder mạnh hơn bằng CER, word exact match và runtime.

0–30 phút: inspect schema/metric, overlay và overfit tiny subset. 30–90 phút: baseline thật và frozen validation predictions. 90–210 phút: 2–3 thay đổi có hypothesis riêng, ghi seconds và VRAM. 210–270 phút: train cấu hình tốt và kiểm inference từ checkpoint mới load. 270–300 phút: chạy formatter/evaluator, kiểm IDs, shape và giữ baseline fallback. Điều chỉnh theo thời gian đo thật.

## Debug và bài tập

1. Tự viết input/target/logit shape của một mẫu và một batch; xác định label IDs, mask và units.
2. Làm model overfit một nhóm nhỏ, xem prediction trực tiếp thay vì chỉ xem scalar loss.
3. Chọn một lỗi validation có tính hệ thống; đề xuất đúng một thay đổi và một đối chứng.
4. Chạy inference khi đã xóa toàn bộ test targets; kiểm tra output count/order.
5. Tái hiện baseline độc lập trước khi thêm cơ chế paper. Ghi rõ phần nào đã implement, phần nào đang là extension và nguồn supervision nào được phép.

## Chương và nguồn gốc liên quan

- [vision-24: OCR detection: tìm vùng chữ trước khi đọc chữ](../../content/vision/24-ocr-text-detection.md)
- [vision-25: OCR recognition: CNN → BiLSTM → CTC](../../content/vision/25-ocr-crnn-ctc.md)
- [vision-26: OCR attention decoder: nhìn lại ảnh khi sinh từng ký tự](../../content/vision/26-ocr-attention.md)
- [cvv2-081: Arbitrarily shaped text: progressive scale expansion](../../content/cvv2/081-psenet.md)
- [cvv2-082: Scene text rectification RARE→ASTER: thin-plate splines và recognition gradients](../../content/cvv2/082-aster.md)
- [cvv2-083: Permuted autoregressive scene-text recognition](../../content/cvv2/083-parseq.md)
- [cvv2-084: Iterative vision–language correction cho text recognition](../../content/cvv2/084-abinet.md)
- [cvv2-085: Scene text recognition qua visual mixing không recurrent encoder](../../content/cvv2/085-svtr.md)
- [cvv2-086: Image-to-text pretraining: vision encoder và causal text decoder](../../content/cvv2/086-trocr.md)
- [cvv2-087: OCR-free document parsing và serialized structure](../../content/cvv2/087-donut.md)
- [cvv2-088: Document understanding: text, layout và patch alignment](../../content/cvv2/088-layoutlmv3.md)
- [cvv2-089: Table structure recognition và canonical cell topology](../../content/cvv2/089-table-transformer.md)
- [cvv2-090: Handwritten mathematical expressions: bidirectional sequence decoding](../../content/cvv2/090-bttr.md)
