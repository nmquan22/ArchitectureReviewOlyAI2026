# Olympic AI — projects thực hành

46 project theo task contract, nối 225 chương giữ lại. Một project có thể phục vụ nhiều chương; scope implementation được ghi riêng để phân biệt baseline và paper reproduction.

| Project | Task | Metric | Số chương |
|---|---|---|---:|
| [Fixation density và saliency prediction](cv-saliency/README.md) | saliency | nss | 1 |
| [Topic modeling](nlp-topics/README.md) | topics | perplexity | 1 |
| [Phân loại ảnh và backbone](cv-classification/README.md) | classification | macro_f1 | 13 |
| [Multi-label và mất cân bằng](cv-multilabel/README.md) | multilabel | f1 | 1 |
| [Few-shot recognition](cv-fewshot/README.md) | fewshot | accuracy | 3 |
| [Học representation với dữ liệu chưa nhãn](cv-ssl/README.md) | ssl | loss | 9 |
| [Object detection](cv-detection/README.md) | detection | map | 7 |
| [Semantic segmentation](cv-segmentation/README.md) | segmentation | miou | 6 |
| [Instance segmentation](cv-instance/README.md) | instance | map | 4 |
| [Keypoint estimation](cv-keypoint/README.md) | keypoint | accuracy | 1 |
| [OCR recognition](cv-ocr/README.md) | ocr | cer | 13 |
| [Multi-object tracking](cv-tracking/README.md) | tracking | idf1 | 3 |
| [Video classification và temporal localization](cv-video/README.md) | video | macro_f1 | 4 |
| [Video mask propagation](cv-video-mask/README.md) | video_mask | miou | 1 |
| [Denoising và super-resolution](cv-restoration/README.md) | restoration | psnr | 13 |
| [Optical flow estimation](cv-flow/README.md) | flow | epe | 5 |
| [Stereo disparity](cv-stereo/README.md) | stereo | mae | 1 |
| [Dense depth regression](cv-depth/README.md) | depth | mae | 3 |
| [Feature correspondence và assignment](cv-matching/README.md) | matching | accuracy | 4 |
| [Normal-only anomaly detection](cv-anomaly/README.md) | anomaly | image_auroc | 3 |
| [Density-based counting](cv-counting/README.md) | counting | mae | 1 |
| [Change detection](cv-change/README.md) | change | miou | 1 |
| [Point-cloud learning](cv-pointcloud/README.md) | points | macro_f1 | 4 |
| [Small-image generative modeling](cv-generation/README.md) | diffusion | loss | 4 |
| [Corrupted decoder repair](cv-decoder-repair/README.md) | decoder_repair | psnr | 0 |
| [Vision + instruction robot policy](cv-robot/README.md) | robot | accuracy | 1 |
| [Adversarial optimization](cv-adversarial/README.md) | classification | macro_f1 | 0 |
| [Image explanations và interventions](cv-xai/README.md) | classification | macro_f1 | 0 |
| [Image quality/gaze-style regression](cv-quality/README.md) | regression | mae | 3 |
| [Scratch text classification và sentence pairs](nlp-classification/README.md) | text | macro_f1 | 31 |
| [Target-conditioned text regression](nlp-regression/README.md) | text_regression | mae | 3 |
| [Token tagging và CRF](nlp-tagging/README.md) | tagging | f1 | 3 |
| [Span extraction](nlp-span/README.md) | span | f1 | 3 |
| [Relation và structured extraction](nlp-relation/README.md) | relation | f1 | 15 |
| [Coreference resolution](nlp-coreference/README.md) | coref | f1 | 2 |
| [Extractive QA](nlp-qa/README.md) | qa | accuracy | 1 |
| [Candidate QA và grounded reasoning](nlp-candidates/README.md) | candidate | accuracy | 9 |
| [Retrieval và reranking](nlp-retrieval/README.md) | retrieval | recall@1 | 8 |
| [Conditional sequence generation](nlp-seq2seq/README.md) | seq2seq | cer | 28 |
| [Text correction bằng edit tags](nlp-editing/README.md) | editing | accuracy | 1 |
| [Dependency parsing](nlp-parsing/README.md) | parsing | las | 3 |
| [Document boundary/style-change detection](nlp-boundaries/README.md) | boundary | f1 | 2 |
| [TF-IDF baseline](nlp-tfidf/README.md) | text | macro_f1 | 1 |
| [Domain adaptation](cv-domain/README.md) | classification | macro_f1 | 2 |
| [Noisy-label learning](cv-noisy-labels/README.md) | classification | macro_f1 | 1 |
| [Open-set/OOD detection](cv-ood/README.md) | ood | accuracy | 2 |

[Manifest guide](DATA.md) · [Implementation coverage](COVERAGE.md) · [Selection audit](../research/olympic/selection.md)
