# Scratch text classification và sentence pairs

## Mục tiêu và phạm vi

Project luyện một pipeline hoàn chỉnh trên **dữ liệu thật do bạn chuẩn bị**, từ manifest tới model/algorithm, đánh giá và prediction. Baseline được đặt tên theo cơ chế thực sự có code; các paper trong chương liên quan là tuyến nâng cấp cần nghiên cứu, không được mặc định là đã tái hiện trong baseline này.

## Lịch sử và động cơ

TF-IDF → word embeddings/pooling → BiLSTM attention → small Transformer và pair interaction.

Mỗi bước giải một giới hạn: trước khi chọn phương pháp sau, xác định lỗi của phương pháp trước trên validation. Đọc chương liên quan bên dưới để xem phương trình, giả định, hình paper và phần mini-lab riêng của cơ chế đó. Giữ cả baseline đơn giản làm đối chứng.

## Pipeline, tensor và supervision

Train-only word vocabulary; packed BiLSTM/LSTM attention pooling hoặc pre-norm Transformer; pair inputs có SEP và cân bằng truncation hai phía. Không tải pretrained weights.

Implementation cần đọc: [data.py](../../olympic/data.py), [vision.py](../../olympic/vision.py), [nlp.py](../../olympic/nlp.py), [tasks.py](../../olympic/tasks.py), [engine.py](../../olympic/engine.py), [inference.py](../../olympic/inference.py). Tìm theo task `text` trong make_model và step để theo đường forward/target/loss/decoder, rồi đọc nhánh predict độc lập không cần test labels.

## Dataset và hợp đồng dữ liệu

Nguồn luyện phù hợp: **GLUE MRPC/SST-2, AG News hoặc classification của đề**. Dùng split chính thức hoặc tách patient/video/document/identity theo task. Dataset lớn cần tải trước và kiểm tra điều kiện sử dụng của nguồn; project không tự tải dữ liệu hoặc checkpoint khi import/train.

Mỗi dòng JSONL là một mẫu:

```json
{"id": "sample-0001", "text": "The service is slow", "text2": "service", "y": 0}
```

Paths tương đối được giải từ thư mục manifest; `.npy` giữ nguyên thứ tự trục ghi trong schema. RGB images thành CHW float [0,1]. Dense targets và input cùng geometry; flow/disparity giữ units pixel. Nếu các ảnh khác kích thước, dùng batch_size=1 hoặc chuẩn bị resize/crop/buckets có target transform đúng. Text dùng whitespace words; spans/heads/tags phải giữ indexing này. Train-only vocabulary được lưu cùng checkpoint.

File train/valid cần supervision của task. Test bỏ target labels, giữ input cần thiết như given entities, question/candidates hoặc first mask hợp lệ. Với few-shot, support manifest giữ nhãn và test/query bỏ nhãn. Split checker từ chối ID hoặc group trùng nếu field group có mặt.

## Chạy

Từ repository root sau khi cài [requirements-projects.txt](../../requirements-projects.txt):

```bash
python -m olympic.run train --config projects/nlp-classification/config.json --train data/nlp-classification/train.jsonl --valid data/nlp-classification/valid.jsonl --output runs/nlp-classification
python -m olympic.run predict --checkpoint runs/nlp-classification/best.pt --data data/nlp-classification/test.jsonl --output runs/nlp-classification/predictions.json
```

Mở [practice.ipynb](practice.ipynb) để chạy lần lượt các bước và sửa paths. Config nằm trong [config.json](config.json). Một GPU tự được chọn khi có CUDA; CPU phù hợp kiểm tra nhỏ. Không có cam kết runtime 5 giờ trên dataset/GPU chưa đo.

Configs ablation đã có: bilstm, lstm, transformer. Chạy cùng train/validation manifests và khác output directory để giữ kết quả đối chứng.

## Loss, đánh giá và artifacts

Runner chọn checkpoint bằng **macro_f1** trên validation. Loss và decoder được triển khai theo nhánh task, không suy metric từ training loss. Dataset/evaluator cụ thể có thể yêu cầu adaptation: AP nội bộ không hỗ trợ COCO crowd/area/maxDets; QA word-span exact chưa phải SQuAD EM/F1; coreference dùng pair-F1; relation baseline dùng given entities; generation/SSL loss chỉ là diagnostic. Khi nộp bài, dùng official evaluator và output schema của BTC.

Training lưu best.pt, last.pt, vocabulary, history, split hashes và runtime/VRAM. Resume kiểm tra config/vocabulary/data. Inference xuất mỗi record theo ID gốc; dense outputs là `.npy` với JSON index. JSON index là interchange format để viết formatter theo đề, không được coi là submission universal. Không có score benchmark điền sẵn.

## Ablation trong 5 giờ

bilstm, lstm và transformer cùng vocab/split/time; lưu probabilities để ensemble và tune threshold bằng validation.

0–30 phút: inspect schema/metric, overlay và overfit tiny subset. 30–90 phút: baseline thật và frozen validation predictions. 90–210 phút: 2–3 thay đổi có hypothesis riêng, ghi seconds và VRAM. 210–270 phút: train cấu hình tốt và kiểm inference từ checkpoint mới load. 270–300 phút: chạy formatter/evaluator, kiểm IDs, shape và giữ baseline fallback. Điều chỉnh theo thời gian đo thật.

## Debug và bài tập

1. Tự viết input/target/logit shape của một mẫu và một batch; xác định label IDs, mask và units.
2. Làm model overfit một nhóm nhỏ, xem prediction trực tiếp thay vì chỉ xem scalar loss.
3. Chọn một lỗi validation có tính hệ thống; đề xuất đúng một thay đổi và một đối chứng.
4. Chạy inference khi đã xóa toàn bộ test targets; kiểm tra output count/order.
5. Tái hiện baseline độc lập trước khi thêm cơ chế paper. Ghi rõ phần nào đã implement, phần nào đang là extension và nguồn supervision nào được phép.

## Chương và nguồn gốc liên quan

- [nlp-02: Tokenizer từ đầu: word → BPE/Unigram → byte/character](../../content/nlp/02-tokenization.md)
- [nlp-03: Embedding và pooling: baseline neural rẻ, padding đúng](../../content/nlp/03-embedding-pooling.md)
- [nlp-04: TextCNN: học n-gram bằng convolution](../../content/nlp/04-textcnn.md)
- [nlp-05: RNN → LSTM/GRU → BiLSTM + attention pooling](../../content/nlp/05-bilstm-attention.md)
- [nlp-06: Transformer encoder từ đầu: cấu hình nhỏ và mask đúng](../../content/nlp/06-transformer-scratch.md)
- [nlp-07: Encoder gắn head: sentence, multi-label, regression và token](../../content/nlp/07-encoder-heads.md)
- [nlp-08: Sentence pair: NLI, paraphrase và input boundaries](../../content/nlp/08-sentence-pair-nli.md)
- [nlp-13: ABSA sentiment cho aspect đã biết: target-aware encoder](../../content/nlp/13-absa-target.md)
- [nlp-29: Hierarchical và multi-task classification: food–hazard như ví dụ](../../content/nlp/29-hierarchical-food-hazard.md)
- [nlp-30: Văn bản dài: truncation → sliding windows → hierarchical encoder](../../content/nlp/30-long-documents.md)
- [nlp-31: MLM trong domain: dùng unlabeled text có đáng ngân sách?](../../content/nlp/31-mlm-domain-pretraining.md)
- [nlp-32: Validation, calibration và ensemble: tối ưu quyết định có bằng chứng](../../content/nlp/32-evaluation-calibration.md)
- [nlpv2-051: Segment recurrence và relative positional attention](../../content/nlpv2/051-transformer-xl.md)
- [nlpv2-054: Linear attention qua positive random features](../../content/nlpv2/054-performer.md)
- [nlpv2-056: Structured state-space sequence models và convolution kernels](../../content/nlpv2/056-s4.md)
- [nlpv2-057: Selective state spaces và input-dependent recurrence](../../content/nlpv2/057-mamba.md)
- [nlpv2-071: Pattern-exploiting training và label verbalizers](../../content/nlpv2/071-pet.md)
- [nlpv2-072: Few-shot task adaptation và meta-learned classifiers](../../content/nlpv2/072-leopard.md)
- [nlpv2-073: Sentence contrastive learning, dropout views và anisotropy](../../content/nlpv2/073-simcse.md)
- [nlpv2-074: Data-efficient task learning bằng contrastive sentence pairs](../../content/nlpv2/074-setfit.md)
- [nlpv2-075: Data selection qua importance resampling trong feature space](../../content/nlpv2/075-dsir.md)
- [nlpv2-076: Multi-task gradient conflict và projection methods](../../content/nlpv2/076-pcgrad.md)
- [nlpv2-077: Intermediate-layer distillation và task-specific compression](../../content/nlpv2/077-tinybert.md)
- [nlpv2-078: Low-rank adaptation và effective update subspaces](../../content/nlpv2/078-lora.md)
- [nlpv2-080: Selective prediction: answerability, abstention và domain shift](../../content/nlpv2/080-selective-qa.md)
- [nlpv2-082: AI-text detection qua curvature của log-probability](../../content/nlpv2/082-detectgpt.md)
- [nlpv2-083: Text watermarking qua keyed token partitions và hypothesis testing](../../content/nlpv2/083-watermark.md)
- [nlpv2-087: Text adversarial attacks qua directional derivative](../../content/nlpv2/087-hotflip.md)
- [nlpv2-088: Rationale extraction và faithfulness của explanations](../../content/nlpv2/088-eraser.md)
- [nlpv2-089: Causal localization trong network qua corruption và restoration](../../content/nlpv2/089-causal-tracing.md)
- [nlpv2-090: Sparse feature dictionaries và mechanistic interpretability](../../content/nlpv2/090-sparse-autoencoder.md)
