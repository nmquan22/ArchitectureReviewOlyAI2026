# Conditional sequence generation

## Mục tiêu và phạm vi

Project luyện một pipeline hoàn chỉnh trên **dữ liệu thật do bạn chuẩn bị**, từ manifest tới model/algorithm, đánh giá và prediction. Baseline được đặt tên theo cơ chế thực sự có code; các paper trong chương liên quan là tuyến nâng cấp cần nghiên cứu, không được mặc định là đã tái hiện trong baseline này.

## Lịch sử và động cơ

RNN attention → encoder/decoder Transformer → subword regularization → copy/edit/constrained generation.

Mỗi bước giải một giới hạn: trước khi chọn phương pháp sau, xác định lỗi của phương pháp trước trên validation. Đọc chương liên quan bên dưới để xem phương trình, giả định, hình paper và phần mini-lab riêng của cơ chế đó. Giữ cả baseline đơn giản làm đối chứng.

## Pipeline, tensor và supervision

Scratch pre-norm Transformer; train-only word/char vocabulary; BOS/EOS/PAD; target shift một lần, causal/padding masks rõ ràng. Có greedy autoregressive generation. Beam/copy/parser constraints chưa được ghép vào runner baseline.

Implementation cần đọc: [data.py](../../olympic/data.py), [vision.py](../../olympic/vision.py), [nlp.py](../../olympic/nlp.py), [tasks.py](../../olympic/tasks.py), [engine.py](../../olympic/engine.py), [inference.py](../../olympic/inference.py). Tìm theo task `seq2seq` trong make_model và step để theo đường forward/target/loss/decoder, rồi đọc nhánh predict độc lập không cần test labels.

## Dataset và hợp đồng dữ liệu

Nguồn luyện phù hợp: **IWSLT14/paired correction/cipher hoặc parallel text của đề**. Dùng split chính thức hoặc tách patient/video/document/identity theo task. Dataset lớn cần tải trước và kiểm tra điều kiện sử dụng của nguồn; project không tự tải dữ liệu hoặc checkpoint khi import/train.

Mỗi dòng JSONL là một mẫu:

```json
{"id": "sample-0001", "text": "hello world", "target_text": "xin chào"}
```

Paths tương đối được giải từ thư mục manifest; `.npy` giữ nguyên thứ tự trục ghi trong schema. RGB images thành CHW float [0,1]. Dense targets và input cùng geometry; flow/disparity giữ units pixel. Nếu các ảnh khác kích thước, dùng batch_size=1 hoặc chuẩn bị resize/crop/buckets có target transform đúng. Text dùng whitespace words; spans/heads/tags phải giữ indexing này. Train-only vocabulary được lưu cùng checkpoint.

File train/valid cần supervision của task. Test bỏ target labels, giữ input cần thiết như given entities, question/candidates hoặc first mask hợp lệ. Với few-shot, support manifest giữ nhãn và test/query bỏ nhãn. Split checker từ chối ID hoặc group trùng nếu field group có mặt.

## Chạy

Từ repository root sau khi cài [requirements-projects.txt](../../requirements-projects.txt):

```bash
python -m olympic.run train --config projects/nlp-seq2seq/config.json --train data/nlp-seq2seq/train.jsonl --valid data/nlp-seq2seq/valid.jsonl --output runs/nlp-seq2seq
python -m olympic.run predict --checkpoint runs/nlp-seq2seq/best.pt --data data/nlp-seq2seq/test.jsonl --output runs/nlp-seq2seq/predictions.json
```

Mở [practice.ipynb](practice.ipynb) để chạy lần lượt các bước và sửa paths. Config nằm trong [config.json](config.json). Một GPU tự được chọn khi có CUDA; CPU phù hợp kiểm tra nhỏ. Không có cam kết runtime 5 giờ trên dataset/GPU chưa đo.

Configs ablation đã có: đổi từng tham số trong config.json và lưu thành file mới. Chạy cùng train/validation manifests và khác output directory để giữ kết quả đối chứng.

## Loss, đánh giá và artifacts

Runner chọn checkpoint bằng **cer** trên validation. Loss và decoder được triển khai theo nhánh task, không suy metric từ training loss. Dataset/evaluator cụ thể có thể yêu cầu adaptation: AP nội bộ không hỗ trợ COCO crowd/area/maxDets; QA word-span exact chưa phải SQuAD EM/F1; coreference dùng pair-F1; relation baseline dùng given entities; generation/SSL loss chỉ là diagnostic. Khi nộp bài, dùng official evaluator và output schema của BTC.

Training lưu best.pt, last.pt, vocabulary, history, split hashes và runtime/VRAM. Resume kiểm tra config/vocabulary/data. Inference xuất mỗi record theo ID gốc; dense outputs là `.npy` với JSON index. JSON index là interchange format để viết formatter theo đề, không được coi là submission universal. Không có score benchmark điền sẵn.

## Ablation trong 5 giờ

Tokenizer unit, label smoothing, max length và architecture thử riêng; BLEU/chrF dùng official evaluator khi task translation, CER ở đây chỉ chấm transduction.

0–30 phút: inspect schema/metric, overlay và overfit tiny subset. 30–90 phút: baseline thật và frozen validation predictions. 90–210 phút: 2–3 thay đổi có hypothesis riêng, ghi seconds và VRAM. 210–270 phút: train cấu hình tốt và kiểm inference từ checkpoint mới load. 270–300 phút: chạy formatter/evaluator, kiểm IDs, shape và giữ baseline fallback. Điều chỉnh theo thời gian đo thật.

## Debug và bài tập

1. Tự viết input/target/logit shape của một mẫu và một batch; xác định label IDs, mask và units.
2. Làm model overfit một nhóm nhỏ, xem prediction trực tiếp thay vì chỉ xem scalar loss.
3. Chọn một lỗi validation có tính hệ thống; đề xuất đúng một thay đổi và một đối chứng.
4. Chạy inference khi đã xóa toàn bộ test targets; kiểm tra output count/order.
5. Tái hiện baseline độc lập trước khi thêm cơ chế paper. Ghi rõ phần nào đã implement, phần nào đang là extension và nguồn supervision nào được phép.

## Chương và nguồn gốc liên quan

- [nlp-24: Sequence generation: encoder–decoder RNN và attention](../../content/nlp/24-seq2seq-rnn.md)
- [nlp-25: Transformer encoder–decoder / T5 nhỏ: sinh chuỗi có điều kiện](../../content/nlp/25-t5-encoder-decoder.md)
- [nlp-26: Decoder-only từ đầu: causal loss, prompt masking và KV cache](../../content/nlp/26-decoder-only.md)
- [nlp-27: Decoding: greedy → beam → constraints và ensemble xác suất](../../content/nlp/27-decoding-ensemble.md)
- [nlp-28: Cipher và text correction: chọn character transduction theo invariants](../../content/nlp/28-cipher-correction.md)
- [nlpv2-006: AMR semantic parsing và graph linearization](../../content/nlpv2/006-amr.md)
- [nlpv2-008: Discourse parsing: elementary units, relations và document trees](../../content/nlpv2/008-discourse.md)
- [nlpv2-031: Abstractive summarization với pointer–generator mixture](../../content/nlpv2/031-pointer-generator.md)
- [nlpv2-032: Copy mechanism và extended output vocabulary](../../content/nlpv2/032-copynet.md)
- [nlpv2-033: Coverage modeling để giảm under-translation và repetition](../../content/nlpv2/033-coverage.md)
- [nlpv2-034: Non-autoregressive translation và latent fertility](../../content/nlpv2/034-nat.md)
- [nlpv2-035: Iterative masked generation và confidence-based refinement](../../content/nlpv2/035-mask-predict.md)
- [nlpv2-036: Edit-based generation: deletion và insertion thay next-token loop](../../content/nlpv2/036-levenshtein.md)
- [nlpv2-038: Flexible text editing: tagging, reordering và span insertion](../../content/nlpv2/038-felix.md)
- [nlpv2-039: Text simplification với controllable generation và mined pairs](../../content/nlpv2/039-muss.md)
- [nlpv2-040: Lexically constrained generation và grid beam search](../../content/nlpv2/040-constrained-beam.md)
- [nlpv2-041: Text-to-SQL qua relation-aware schema encoding](../../content/nlpv2/041-ratsql.md)
- [nlpv2-042: Incremental constrained decoding bằng parser state](../../content/nlpv2/042-picard.md)
- [nlpv2-043: Grammar-based semantic parsing và transition systems](../../content/nlpv2/043-tranx.md)
- [nlpv2-050: Program decoding với partial execution constraints](../../content/nlpv2/050-execution-guidance.md)
- [nlpv2-061: Unigram tokenization, segmentation uncertainty và subword regularization](../../content/nlpv2/061-unigram.md)
- [nlpv2-062: Tokenization-free modeling với character downsampling](../../content/nlpv2/062-canine.md)
- [nlpv2-063: Byte-level text-to-text và computational trade-offs](../../content/nlpv2/063-byt5.md)
- [nlpv2-064: Gradient-based subword tokenization và soft block selection](../../content/nlpv2/064-charformer.md)
- [nlpv2-065: Morphological inflection với character transduction và feature bundles](../../content/nlpv2/065-morphology.md)
- [nlpv2-066: Unsupervised translation: denoising và back-translation](../../content/nlpv2/066-unsup-mt.md)
- [nlpv2-067: Cross-lingual word alignment và orthogonal mapping](../../content/nlpv2/067-muse.md)
- [nlpv2-069: Simultaneous translation: wait-k và latency–quality frontier](../../content/nlpv2/069-simultaneous.md)
