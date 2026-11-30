# Relation và structured extraction

## Mục tiêu và phạm vi

Project luyện một pipeline hoàn chỉnh trên **dữ liệu thật do bạn chuẩn bị**, từ manifest tới model/algorithm, đánh giá và prediction. Baseline được đặt tên theo cơ chế thực sự có code; các paper trong chương liên quan là tuyến nâng cấp cần nghiên cứu, không được mặc định là đã tái hiện trong baseline này.

## Lịch sử và động cơ

Given entities → ordered pair classifier → cascade extraction → token-pair/grid linking.

Mỗi bước giải một giới hạn: trước khi chọn phương pháp sau, xác định lỗi của phương pháp trước trên validation. Đọc chương liên quan bên dưới để xem phương trình, giả định, hình paper và phần mini-lab riêng của cơ chế đó. Giữ cả baseline đơn giản làm đối chứng.

## Pipeline, tensor và supervision

Shared contextual encoder, endpoint/interior entity vectors, ordered pair MLP và multi-label BCE. Input entities là GIVEN ở baseline này. Muốn đo end-to-end extraction phải feed entities dự đoán từ project span và dùng scorer triple/quadruple của đề.

Implementation cần đọc: [data.py](../../olympic/data.py), [vision.py](../../olympic/vision.py), [nlp.py](../../olympic/nlp.py), [tasks.py](../../olympic/tasks.py), [engine.py](../../olympic/engine.py), [inference.py](../../olympic/inference.py). Tìm theo task `relation` trong make_model và step để theo đường forward/target/loss/decoder, rồi đọc nhánh predict độc lập không cần test labels.

## Dataset và hợp đồng dữ liệu

Nguồn luyện phù hợp: **SemEval relation extraction, DocRED given mentions hoặc cặp aspect/opinion**. Dùng split chính thức hoặc tách patient/video/document/identity theo task. Dataset lớn cần tải trước và kiểm tra điều kiện sử dụng của nguồn; project không tự tải dữ liệu hoặc checkpoint khi import/train.

Mỗi dòng JSONL là một mẫu:

```json
{"id": "sample-0001", "text": "John visits Hanoi", "entities": [[0, 0], [2, 2]], "relations": [[0, 1, 0]]}
```

Paths tương đối được giải từ thư mục manifest; `.npy` giữ nguyên thứ tự trục ghi trong schema. RGB images thành CHW float [0,1]. Dense targets và input cùng geometry; flow/disparity giữ units pixel. Nếu các ảnh khác kích thước, dùng batch_size=1 hoặc chuẩn bị resize/crop/buckets có target transform đúng. Text dùng whitespace words; spans/heads/tags phải giữ indexing này. Train-only vocabulary được lưu cùng checkpoint.

File train/valid cần supervision của task. Test bỏ target labels, giữ input cần thiết như given entities, question/candidates hoặc first mask hợp lệ. Với few-shot, support manifest giữ nhãn và test/query bỏ nhãn. Split checker từ chối ID hoặc group trùng nếu field group có mặt.

## Chạy

Từ repository root sau khi cài [requirements-projects.txt](../../requirements-projects.txt):

```bash
python -m olympic.run train --config projects/nlp-relation/config.json --train data/nlp-relation/train.jsonl --valid data/nlp-relation/valid.jsonl --output runs/nlp-relation
python -m olympic.run predict --checkpoint runs/nlp-relation/best.pt --data data/nlp-relation/test.jsonl --output runs/nlp-relation/predictions.json
```

Mở [practice.ipynb](practice.ipynb) để chạy lần lượt các bước và sửa paths. Config nằm trong [config.json](config.json). Một GPU tự được chọn khi có CUDA; CPU phù hợp kiểm tra nhỏ. Không có cam kết runtime 5 giờ trên dataset/GPU chưa đo.

Configs ablation đã có: đổi từng tham số trong config.json và lưu thành file mới. Chạy cùng train/validation manifests và khác output directory để giữ kết quả đối chứng.

## Loss, đánh giá và artifacts

Runner chọn checkpoint bằng **f1** trên validation. Loss và decoder được triển khai theo nhánh task, không suy metric từ training loss. Dataset/evaluator cụ thể có thể yêu cầu adaptation: AP nội bộ không hỗ trợ COCO crowd/area/maxDets; QA word-span exact chưa phải SQuAD EM/F1; coreference dùng pair-F1; relation baseline dùng given entities; generation/SSL loss chỉ là diagnostic. Khi nộp bài, dùng official evaluator và output schema của BTC.

Training lưu best.pt, last.pt, vocabulary, history, split hashes và runtime/VRAM. Resume kiểm tra config/vocabulary/data. Inference xuất mỗi record theo ID gốc; dense outputs là `.npy` với JSON index. JSON index là interchange format để viết formatter theo đề, không được coi là submission universal. Không có score benchmark điền sẵn.

## Ablation trong 5 giờ

Oracle entities vs predicted entities; direction, NONE imbalance, candidate recall. VA/category heads là extension riêng, không có benchmark DimASQP được bịa sẵn.

0–30 phút: inspect schema/metric, overlay và overfit tiny subset. 30–90 phút: baseline thật và frozen validation predictions. 90–210 phút: 2–3 thay đổi có hypothesis riêng, ghi seconds và VRAM. 210–270 phút: train cấu hình tốt và kiểm inference từ checkpoint mới load. 270–300 phút: chạy formatter/evaluator, kiểm IDs, shape và giữ baseline fallback. Điều chỉnh theo thời gian đo thật.

## Debug và bài tập

1. Tự viết input/target/logit shape của một mẫu và một batch; xác định label IDs, mask và units.
2. Làm model overfit một nhóm nhỏ, xem prediction trực tiếp thay vì chỉ xem scalar loss.
3. Chọn một lỗi validation có tính hệ thống; đề xuất đúng một thay đổi và một đối chứng.
4. Chạy inference khi đã xóa toàn bộ test targets; kiểm tra output count/order.
5. Tái hiện baseline độc lập trước khi thêm cơ chế paper. Ghi rõ phần nào đã implement, phần nào đang là extension và nguồn supervision nào được phép.

## Chương và nguồn gốc liên quan

- [nlp-12: Relation extraction: entity markers, span pairs và biaffine heads](../../content/nlp/12-relation-extraction.md)
- [nlp-15: ASTE: span-pair và grid tagging cho triplet sentiment](../../content/nlp/15-aste-table.md)
- [nlp-17: DimABSA II — DimASTE: trích cặp aspect–opinion rồi hồi quy VA](../../content/nlp/17-dim-aste.md)
- [nlp-18: DimABSA III — DimASQP: thêm category và structured decoding](../../content/nlp/18-dim-asqp.md)
- [nlpv2-009: Document-level joint extraction với dynamic span graphs](../../content/nlpv2/009-dygie.md)
- [nlpv2-010: Unified information extraction và schema-conditioned structure](../../content/nlpv2/010-uie.md)
- [nlpv2-011: Cascade relation extraction và overlapping triples](../../content/nlpv2/011-casrel.md)
- [nlpv2-012: Token-pair linking và handshaking representation](../../content/nlpv2/012-tplinker.md)
- [nlpv2-013: Global features cho joint entity, relation và event extraction](../../content/nlpv2/013-oneie.md)
- [nlpv2-014: Document-level relations như semantic segmentation](../../content/nlpv2/014-docunet.md)
- [nlpv2-015: Distant supervision: bag-level selective attention và label noise](../../content/nlpv2/015-distant-re.md)
- [nlpv2-016: Entity linking: bi-encoder retrieval và cross-encoder disambiguation](../../content/nlpv2/016-blink.md)
- [nlpv2-017: Collective entity disambiguation và global coherence](../../content/nlpv2/017-global-entity.md)
- [nlpv2-019: Document event extraction với entity-based directed acyclic graphs](../../content/nlpv2/019-doc2edag.md)
- [nlpv2-020: Temporal relation extraction và multi-axis event ordering](../../content/nlpv2/020-temporal.md)
