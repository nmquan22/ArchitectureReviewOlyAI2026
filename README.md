# Architecture Review — Olympic AI 2026

Bộ ôn Vision và NLP bằng tiếng Việt cho Nguyễn Minh Quân: **64 chương nền tảng + 161 chương nghiên cứu đã lọc**, nối tới **46 project thực hành** có notebook, data contract, train/checkpoint, metric và inference.

[Đọc website](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/) · [Nguồn nghiên cứu](SOURCES.md) · [Kết quả kiểm tra](VALIDATION.md)

**GitHub Pages:** [Ôn tập — README hiện tại](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/) · [SemEval 2024](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/semeval2024/) · [SemEval 2025](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/semeval2025/) · [SemEval 2026](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/semeval2026/)

Bản **SemEval 2024** có 10 task, winner/runner-up theo đúng track, 13 hình từ paper có thể phóng to, kiến trúc nâng từng bước, các experiment đã báo cáo, code từng block và bảng quyết định khi nào đổi hướng. [Nguồn Markdown](content/semeval2024/README.md). Điểm paper và ablation tự đề xuất được ghi riêng.

Thanh điều hướng đã thêm **SemEval 2025** và **SemEval 2026**: đọc đủ 11 và 13 task, đối chiếu 48 system papers, 24 hình/bảng gốc, 24 block cơ chế và 96 bậc kiến trúc tự đề xuất. Mỗi task có experiments, điều kiện đổi hướng và nguồn chính thức; best-paper awards, leaderboard, các đội đồng hạng và trường hợp thiếu system paper được phân biệt rõ. [Nguồn 2025](content/semeval2025/README.md) · [Nguồn 2026](content/semeval2026/README.md).

## 9 workshop Vision

Đọc trọn **46 mục phân tích sâu**, có motivation, architecture, hình từ paper gốc, kết quả và giới hạn bằng chứng, failure modes và lộ trình A0–A2 chưa chạy. Mỗi workshop có tab riêng ở trên cùng: **một hàng cuộn ngang**, nút trái/phải, kéo bằng chuột hoặc vuốt và danh sách mở/thu gọn; dùng chung cho Ôn tập, SemEval, v2 và Projects.

| Workshop | Đọc sâu | Website |
| --- | ---: | --- |
| Image Matching 2026 | 4 | [Đọc](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/workshops/image-matching/) |
| NTIRE 2024 | 8 | [Đọc](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/workshops/ntire2024/) |
| NTIRE 2026 mở rộng | 8 | [Đọc](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/workshops/ntire2026/) |
| VAND 2025–2026 | 4 | [Đọc](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/workshops/vand/) |
| FGVC13 2026 | 4 | [Đọc](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/workshops/fgvc13/) |
| DG-EBF 2026 | 4 | [Đọc](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/workshops/dg-ebf/) |
| PBVS 2026 | 6 | [Đọc](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/workshops/pbvs2026/) |
| XAI4CV 2026 | 4 | [Đọc](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/workshops/xai4cv/) |
| DataCV 2026 | 4 | [Đọc](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/workshops/datacv2026/) |

[Bản đồ và tất cả PDF](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/docs/workshops/) · [Nguồn JSON/Markdown, hình và PDF](content/workshops/README.md).

Phân biệt competition rankings với research benchmarks. DG-EBF/XAI4CV có các paper benchmark; DataCV original challenge là inference-only; BirdCLEF là audio. Pretrained results và bài tập scratch được ghi riêng, không hứa tái lập trong 5 giờ. **129 trang review**, bản gộp **133 trang** gồm 4 trang hướng dẫn đọc.

Mỗi chương: bài toán và tensor contract → baseline → điểm yếu → động cơ nâng cấp → kiến trúc → loss/decoding/metric → code → ablation5h → failure modes → câu tự kiểm tra → nguồn chính thức.

## Bắt đầu

```bash
python -m pip install -r requirements.txt
python scripts/run_examples.py --track all
python scripts/build_site.py
python scripts/validate_repo.py
python -m http.server 8000 --directory docs
```

Mặc định khởi tạo từ đầu. Ví dụ dùng tensor tổng hợp để kiểm API; không phải benchmark hay full solution cho mọi dataset. Điểm pretrained trong paper không được chuyển thành kỳ vọng scratch.

## Hướng dẫn

- [Lộ trình ôn và chiến thuật 5 giờ](content/guides/01-roadmap.md)
- [Bản đồ task → target → head → loss → metric](content/guides/02-contracts.md)
- [Sổ thí nghiệm: từ lỗi tới ablation có thể kiểm chứng](content/guides/03-experiments.md)
- [Chạy code, dùng thư viện và tái dựng website](content/guides/04-running-code.md)

## VISION —32 chủ đề

| # | Chủ đề | Nhóm | Ưu tiên |
| --- | --- | --- | --- |
| 01 | [Phân loại ảnh: CNN nhỏ, receptive field và pooling](content/vision/01-classification-cnn.md) | Backbone | A |
| 02 | [Residual learning: từ CNN sâu tới ResNet](content/vision/02-resnet.md) | Backbone | A |
| 03 | [EfficientNet và ConvNeXt: dùng compute vào đâu?](content/vision/03-efficientnet-convnext.md) | Backbone | A |
| 04 | [Vision Transformer: patch token, attention và data efficiency](content/vision/04-vit.md) | Backbone | B |
| 05 | [Swin và feature pyramid: feature toàn cục cần nhiều scale](content/vision/05-swin-fpn.md) | Backbone | B |
| 06 | [Multi-label và mất cân bằng: sửa target trước khi sửa loss](content/vision/06-multilabel-imbalance.md) | Classification | A |
| 07 | [Image retrieval: từ classifier tới embedding phân biệt](content/vision/07-metric-learning.md) | Retrieval | B |
| 08 | [Định vị một vật: classification head + bbox head](content/vision/08-single-object-localization.md) | Detection | A |
| 09 | [Nhiều vật thể: R-CNN → Fast R-CNN → Faster R-CNN](content/vision/09-faster-rcnn.md) | Detection | A |
| 10 | [One-stage anchor-based: RetinaNet và focal loss](content/vision/10-retinanet.md) | Detection | B |
| 11 | [Anchor-free: FCOS, l/t/r/b và centerness](content/vision/11-fcos.md) | Detection | A |
| 12 | [DETR và Deformable DETR: detection như dự đoán một tập](content/vision/12-detr.md) | Detection | B |
| 13 | [Vật nhỏ: resolution, crop, tiling và stitching](content/vision/13-small-object.md) | Detection | A |
| 14 | [IoU, NMS, AP: lỗi evaluation có thể che lỗi kiến trúc](content/vision/14-detection-evaluation.md) | Detection | A |
| 15 | [Semantic segmentation: từ classification tới FCN](content/vision/15-semantic-fcn.md) | Segmentation | A |
| 16 | [U-Net: giữ ngữ cảnh sâu và chi tiết nông](content/vision/16-unet.md) | Segmentation | A |
| 17 | [FPN decoder và DeepLab: giải quyết thiếu ngữ cảnh đa scale](content/vision/17-fpn-deeplab.md) | Segmentation | A |
| 18 | [SegFormer: hierarchical transformer + MLP decoder](content/vision/18-segformer.md) | Segmentation | B |
| 19 | [Boundary và topology: Dice cao vẫn có thể đứt sợi](content/vision/19-boundary-topology.md) | Segmentation | A |
| 20 | [Semantic → instance: connected components, distance và watershed](content/vision/20-watershed-instances.md) | Instance | A |
| 21 | [Mask R-CNN: instance segmentation từ proposal tới mask từng vật](content/vision/21-mask-rcnn.md) | Instance | A |
| 22 | [Mask queries và panoptic: MaskFormer / Mask2Former](content/vision/22-mask-queries-panoptic.md) | Instance | B |
| 23 | [Keypoint và pose: từ tọa độ regression tới heatmap](content/vision/23-keypoints.md) | Localization | B |
| 24 | [OCR detection: tìm vùng chữ trước khi đọc chữ](content/vision/24-ocr-text-detection.md) | OCR | A |
| 25 | [OCR recognition: CNN → BiLSTM → CTC](content/vision/25-ocr-crnn-ctc.md) | OCR | A |
| 26 | [OCR attention decoder: nhìn lại ảnh khi sinh từng ký tự](content/vision/26-ocr-attention.md) | OCR | B |
| 27 | [Tracking: detection + motion + appearance association](content/vision/27-tracking.md) | Video | B |
| 28 | [Video classification: frame CNN → temporal pooling → sequence model](content/vision/28-video-action.md) | Video | B |
| 29 | [Self-supervised learning: SimCLR → BYOL và EMA teacher](content/vision/29-ssl-byol.md) | Learning strategy | A |
| 30 | [Semi-supervised: pseudo-label, OOF teacher và consistency](content/vision/30-pseudo-labeling.md) | Learning strategy | A |
| 31 | [Restoration: denoising và super-resolution bằng residual CNN](content/vision/31-restoration-super-resolution.md) | Restoration | B |
| 32 | [Vision + instruction: robot policy, object tokens và task stage](content/vision/32-multimodal-robot.md) | Multimodal | A |

## NLP —32 chủ đề

| # | Chủ đề | Nhóm | Ưu tiên |
| --- | --- | --- | --- |
| 01 | [Text classification: TF-IDF → linear model → neural encoder](content/nlp/01-tfidf-linear.md) | Classification | A |
| 02 | [Tokenizer từ đầu: word → BPE/Unigram → byte/character](content/nlp/02-tokenization.md) | Representation | A |
| 03 | [Embedding và pooling: baseline neural rẻ, padding đúng](content/nlp/03-embedding-pooling.md) | Representation | A |
| 04 | [TextCNN: học n-gram bằng convolution](content/nlp/04-textcnn.md) | Encoder | A |
| 05 | [RNN → LSTM/GRU → BiLSTM + attention pooling](content/nlp/05-bilstm-attention.md) | Encoder | A |
| 06 | [Transformer encoder từ đầu: cấu hình nhỏ và mask đúng](content/nlp/06-transformer-scratch.md) | Encoder | A |
| 07 | [Encoder gắn head: sentence, multi-label, regression và token](content/nlp/07-encoder-heads.md) | Task heads | A |
| 08 | [Sentence pair: NLI, paraphrase và input boundaries](content/nlp/08-sentence-pair-nli.md) | Task heads | A |
| 09 | [NER: BIO/BIOES, subword alignment và entity F1](content/nlp/09-ner-bio.md) | Extraction | A |
| 10 | [Linear-chain CRF: dự đoán cả chuỗi nhãn](content/nlp/10-crf.md) | Extraction | A |
| 11 | [Span NER: nested entities và candidate pruning](content/nlp/11-span-ner.md) | Extraction | A |
| 12 | [Relation extraction: entity markers, span pairs và biaffine heads](content/nlp/12-relation-extraction.md) | Extraction | A |
| 13 | [ABSA sentiment cho aspect đã biết: target-aware encoder](content/nlp/13-absa-target.md) | ABSA | A |
| 14 | [Aspect và opinion extraction: hai BIO streams chưa đủ linking](content/nlp/14-aspect-opinion-extraction.md) | ABSA | A |
| 15 | [ASTE: span-pair và grid tagging cho triplet sentiment](content/nlp/15-aste-table.md) | ABSA | A |
| 16 | [DimABSA I — DimASR: aspect-conditioned valence–arousal regression](content/nlp/16-dim-asr.md) | DimABSA | A |
| 17 | [DimABSA II — DimASTE: trích cặp aspect–opinion rồi hồi quy VA](content/nlp/17-dim-aste.md) | DimABSA | A |
| 18 | [DimABSA III — DimASQP: thêm category và structured decoding](content/nlp/18-dim-asqp.md) | DimABSA | A |
| 19 | [Extractive QA: start/end head và context windows](content/nlp/19-extractive-qa.md) | QA | A |
| 20 | [Candidate QA và SpartQA: chọn vật thay vì sinh token vocab](content/nlp/20-candidate-qa-spartqa.md) | QA | A |
| 21 | [Spatial reasoning: relation graph và message passing có điều kiện](content/nlp/21-graph-multihop.md) | QA | B |
| 22 | [Semantic similarity: bi-encoder và contrastive sentence embeddings](content/nlp/22-sentence-contrastive.md) | Retrieval | B |
| 23 | [Retrieval → reranking: BM25, dense search và upper-bound recall](content/nlp/23-retrieval-reranking.md) | Retrieval | A |
| 24 | [Sequence generation: encoder–decoder RNN và attention](content/nlp/24-seq2seq-rnn.md) | Generation | A |
| 25 | [Transformer encoder–decoder / T5 nhỏ: sinh chuỗi có điều kiện](content/nlp/25-t5-encoder-decoder.md) | Generation | A |
| 26 | [Decoder-only từ đầu: causal loss, prompt masking và KV cache](content/nlp/26-decoder-only.md) | Generation | B |
| 27 | [Decoding: greedy → beam → constraints và ensemble xác suất](content/nlp/27-decoding-ensemble.md) | Generation | A |
| 28 | [Cipher và text correction: chọn character transduction theo invariants](content/nlp/28-cipher-correction.md) | Generation | A |
| 29 | [Hierarchical và multi-task classification: food–hazard như ví dụ](content/nlp/29-hierarchical-food-hazard.md) | Task heads | A |
| 30 | [Văn bản dài: truncation → sliding windows → hierarchical encoder](content/nlp/30-long-documents.md) | Long context | A |
| 31 | [MLM trong domain: dùng unlabeled text có đáng ngân sách?](content/nlp/31-mlm-domain-pretraining.md) | Learning strategy | B |
| 32 | [Validation, calibration và ensemble: tối ưu quyết định có bằng chứng](content/nlp/32-evaluation-calibration.md) | Evaluation | A |

## Cấu trúc repo

- `content/`: Markdown gốc và catalogue.
- `examples/`:64 ví dụ và vòng train mẫu.
- `scripts/`: build website, validate và chạy ví dụ.
- `web/`: giao diện không dùng CDN.
- `docs/`: website đã build để GitHub Pages phục vụ.
- `experiments/template.csv`: mẫu ghi run thật.

Sau khi sửa nội dung, chạy builder và commit cảdocs. Workflow kiểm tra deterministic build và examples. Tiến độ đọc lưu local trên browser; có Export/ImportJSON.


## Projects thực hành Olympic AI

- [46 project và notebooks](projects/README.md) · [Website projects](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/projects/)
- [Dữ liệu/schema/adapters](projects/DATA.md) · [Coverage implementation](projects/COVERAGE.md)
- [Rà soát 39 chương bị bỏ](research/olympic/selection.md): lý do theo từng mục; giữ 225 chương, không đổi ID cũ.
- [CVv2: 82 chương](content/cvv2/README.md) · [NLPv2: 79 chương](content/nlpv2/README.md)

Một project phục vụ một task contract và có thể nối nhiều chương. Mỗi README ghi rõ baseline đã implement và phần paper còn là extension; không coi 225 chương là 225 paper reproductions. Các mini-lab cơ chế vẫn giữ để học từng phép tính.

```bash
python -m pip install -r requirements-projects.txt
python scripts/prepare_project_data.py digits --output data/digits
python -m olympic.run train --config projects/cv-classification/digits.json --train data/digits/train.jsonl --valid data/digits/valid.jsonl --output runs/digits
```

Dữ liệu thật: đổi manifest/config theo từng project, chuẩn bị dữ liệu và thư viện trước khi vào môi trường offline. Không có pretrained weights hay downloads ngầm. Notebook chạy từ cloned repo; DATA và RUN chỉnh được. Inference hoạt động khi bỏ test targets, xuất theo IDs gốc; formatter theo sample submission/evaluator của BTC cần viết đúng từng đề.

Build toàn bộ:

```bash
python scripts/build_projects.py
python scripts/build_site.py
python scripts/build_v2.py
python scripts/validate_projects.py
python scripts/validate_repo.py
python scripts/v2/run_labs.py
python scripts/v2/validate.py
python -m pytest tests/test_projects.py -q
```

Kiểm thử contract/gradient/decoder dùng fixtures sinh; một sanity run trên ảnh Digits thật được ghi trong [validation](VALIDATION.md). Chưa đo benchmark tất cả datasets hay runtime GPU 5 giờ. Figures gốc giữ source PDF/page/crop trong research/v2/figures.json.
