# Coverage và giới hạn

Đây là bảng scope có thể audit, không phải danh sách các paper đã reproduction. Các baselines train/evaluate/predict trên manifests thật; tests sinh dữ liệu chỉ xác nhận contract/gradient/decoder.

## cv-saliency

U-Net sinh logits, spatial log-softmax tạo probability density tổng 1. Target là fixation counts H×W; NLL và NSS theo fixation weights. Đây là saliency distribution prediction, khác keypoint có semantic index.

Chương: cvv2-057

## nlp-topics

CountVectorizer fit train rồi LDA; xuất topic top words, held-out perplexity và document-topic weights cho test. Đây là probabilistic LDA baseline; ETM word-embedding objective trong chương là extension khác.

Chương: nlpv2-091

## cv-classification

Encoder stride 4 → global average pooling → linear classifier. Có lựa chọn ResNet18, EfficientNet-B0, ConvNeXt-Tiny, Swin-T và ViT-B/16 bằng torchvision; tất cả weights=None.

Chương: vision-01, vision-02, vision-03, vision-04, vision-05, cvv2-008, cvv2-009, cvv2-010, cvv2-013, cvv2-014, cvv2-019, cvv2-059, cvv2-097

## cv-multilabel

Shared CNN và C logits độc lập; BCEWithLogits trên multi-hot targets. Threshold là quyết định tách khỏi learning objective.

Chương: vision-06

## cv-fewshot

CNN dùng chung cho support/query; prototype là trung bình support features; logits là âm squared Euclidean distance. Mỗi batch là một episode, lấy mẫu đầu mỗi lớp làm support và phần còn lại làm query.

Chương: vision-07, cvv2-011, cvv2-012

## cv-ssl

Có SimCLR, BYOL và VICReg ở mức CNN ảnh hoàn chỉnh. Hai views hiện dùng nhiễu nhẹ và horizontal flip; đây là baseline view pipeline cần chỉnh theo semantics. Lưu encoder để làm linear probe, không chọn kết luận theo SSL loss.

Chương: vision-29, vision-30, cvv2-001, cvv2-002, cvv2-003, cvv2-004, cvv2-005, cvv2-006, cvv2-007

## cv-detection

Faster R-CNN với CNN nhỏ tự khởi tạo, anchors nhiều scale và RoIAlign. Box labels bắt đầu từ 1; 0 dành cho background. Image là RGB float [0,1], boxes là xyxy pixel ở ảnh gốc.

Chương: vision-08, vision-09, vision-10, vision-11, vision-12, vision-13, vision-14

## cv-segmentation

U-Net nhỏ với shallow skip giữ chi tiết và nhánh sâu giữ ngữ cảnh. Target là class-ID H×W; 255 là ignore. Không resize mask bằng bilinear.

Chương: vision-15, vision-16, vision-17, vision-18, vision-19, cvv2-094

## cv-instance

Mask R-CNN scratch với shared backbone, box branch và mask branch. masks là N×H×W để giữ overlap; cũng nhận instance-ID map theo thứ tự ID tăng dần. Mỗi mask phải khớp box và class.

Chương: vision-20, vision-21, vision-22, cvv2-095

## cv-keypoint

Có coordinate regression và heatmap head. Điểm dùng x/W,y/H trong [0,1] và visibility; loss chỉ supervise điểm visible. Heatmap được decode về normalized coordinates.

Chương: vision-23

## cv-ocr

Shared CNN giữ width thành time steps, pooling theo chiều cao, BiLSTM và CTC. Vocabulary ký tự fit train; blank=0. Kiểm tra T phải đủ cho cả repeated characters. Crop cùng kích thước trong mỗi batch, ưu tiên width buckets.

Chương: vision-24, vision-25, vision-26, cvv2-081, cvv2-082, cvv2-083, cvv2-084, cvv2-085, cvv2-086, cvv2-087, cvv2-088, cvv2-089, cvv2-090

## cv-tracking

Hungarian assignment trên IoU với dự báo constant velocity; giữ track qua max_age frames và cấp ID mới cho unmatched detections. Reset state giữa videos. Input detections được cố định để tách lỗi detector khỏi association.

Chương: vision-27, cvv2-031, cvv2-032

## cv-video

Input T×3×H×W, CNN chung từng frame rồi GRU đọc feature sequence và class head. Chia theo video/subject; temporal sampling là một phần của data contract.

Chương: vision-28, cvv2-036, cvv2-037, cvv2-038

## cv-video-mask

Baseline nhận frame hiện tại, frame trước và mask dự đoán trước; chỉ frame đầu được GT khi inference. Loss trên các frame sau; gradient đi qua các bước propagation. Không dùng GT từng frame khi test.

Chương: cvv2-035

## cv-restoration

Conv stem → nhiều gated residual blocks → Conv/PixelShuffle → cộng bicubic nếu bật residual. scale=1 cho denoising, scale>1 cho SR. Đây là gated residual baseline, không phải implementation nguyên bản NAFNet/Restormer/SwinIR.

Chương: vision-31, cvv2-041, cvv2-042, cvv2-043, cvv2-044, cvv2-045, cvv2-046, cvv2-047, cvv2-048, cvv2-049, cvv2-050, cvv2-051, cvv2-052

## cv-flow

Hai frames → shared CNN stride 4 → L2-normalized local correlation volume → residual flow update → warp feature frame 2 → lặp refinement → upsample và đổi flow từ feature pixels sang image pixels. Không gắn tên RAFT cho baseline local-correlation này.

Chương: cvv2-023, cvv2-024, cvv2-033, cvv2-034, cvv2-040

## cv-stereo

Shared CNN và disparity cost volume theo trục x; Conv3d regularize rồi soft-argmin. Output disparity là pixel ảnh gốc, d=x_left-x_right dương. Zero/invalid disparity bị loại khỏi loss.

Chương: cvv2-025

## cv-depth

Supervised U-Net trả depth map; invalid/nonpositive pixels được mask. Dùng mét hoặc scale được ghi rõ trong preprocessing. Baseline này không suy ra camera pose hay dùng photometric self-supervision.

Chương: cvv2-026, cvv2-027, cvv2-028

## cv-matching

Input 2×N×D descriptors đã được cung cấp/cache; shared trainable projection → normalized dot scores → dustbin cho unmatched. CE theo hàng khi train; validation/inference mặc định Hungarian một-một với nhiều dummy unmatched columns, hoặc assignment=row để ablate. Sinkhorn cân bằng có implementation riêng để học transport nhưng không thay dustbin marginals của SuperGlue.

Chương: cvv2-021, cvv2-022, cvv2-029, cvv2-030

## cv-anomaly

Baseline offline không checkpoint: RGB/local-contrast patch descriptors → greedy coreset normal → patch nearest distance → max image score. Để đạt chất lượng PatchCore cần thay descriptor bằng encoder được phép; mini-lab paper và baseline hiện tại được phân biệt rõ.

Chương: cvv2-091, cvv2-092, cvv2-093

## cv-counting

U-Net sinh nonnegative density qua softplus. Density target có tổng bằng số vật; khi resize phải giữ tổng density. Count là tổng pixels prediction; loss MSE density, metric MAE count.

Chương: cvv2-098

## cv-change

Stack hai ảnh aligned thành 6 channels rồi U-Net dự đoán binary change. Target là 0/1, 255 ignore; augmentation không được phá alignment và chronology.

Chương: cvv2-096

## cv-pointcloud

N×3 coordinates → shared point MLP → max over points → classifier. Permutation invariant được kiểm thử; centering/scale phải fit đúng protocol và ghi rõ units.

Chương: cvv2-061, cvv2-062, cvv2-063, cvv2-064

## cv-generation

Small U-Net nhận noisy image và time embedding, học noise MSE; có sampler reverse DDPM với posterior variance đúng. Input RGB [0,1] được đổi sang [-1,1]. Validation noise-loss chỉ kiểm tra objective; chưa đo FID/KID và không phải thước đo chất lượng sinh ảnh.

Chương: cvv2-071, cvv2-072, cvv2-075, cvv2-079

## cv-decoder-repair

Latent vector → linear spatial seed → convolution decoder. Bắt buộc --init với checkpoint hỏng có cùng architecture. L1 reconstruction và L2-SP trên weights ban đầu; custom decoder của BTC cần thay make_model bằng đúng kiến trúc trước load state.

Chương: 

## cv-robot

8×8 object/color embeddings + position → instruction query cross-attention; robot ID, direction và carrying được đưa vào action head. Sáu actions; snapshots độc lập, không tạo history giả.

Chương: vision-32

## cv-adversarial

Train/load classifier baseline rồi PGD trong raw [0,1] pixels, projection về L∞ ball và clip range. --protected thêm objective giữ classifier thứ hai đúng. Preprocessing cần nằm trong model wrapper khi dùng checkpoint khác.

Chương: 

## cv-xai

Train/load classifier; Integrated Gradients dùng trapezoidal integration từ baseline zero. Xuất attribution theo pixel; test completeness với linear model. Attention/heatmap đẹp chưa xác nhận faithfulness trên ảnh thật.

Chương: 

## cv-quality

CNN shared backbone và scalar head, MSE training và MAE validation. Nếu target ordinal hoặc benchmark chấm correlation cần thêm đúng evaluator; không nhầm scalar quality với restoration PSNR.

Chương: cvv2-055, cvv2-056, cvv2-058

## nlp-classification

Train-only word vocabulary; packed BiLSTM/LSTM attention pooling hoặc pre-norm Transformer; pair inputs có SEP và cân bằng truncation hai phía. Không tải pretrained weights.

Chương: nlp-02, nlp-03, nlp-04, nlp-05, nlp-06, nlp-07, nlp-08, nlp-13, nlp-29, nlp-30, nlp-31, nlp-32, nlpv2-051, nlpv2-054, nlpv2-056, nlpv2-057, nlpv2-071, nlpv2-072, nlpv2-073, nlpv2-074, nlpv2-075, nlpv2-076, nlpv2-077, nlpv2-078, nlpv2-080, nlpv2-082, nlpv2-083, nlpv2-087, nlpv2-088, nlpv2-089, nlpv2-090

## nlp-regression

Text + target qua shared scratch encoder và K-dimensional head; MSE training, MAE validation. Aspect được cho trong input; chưa phải end-to-end DimASTE/DimASQP.

Chương: nlp-16, nlpv2-093, nlpv2-094

## nlp-tagging

Whitespace-word alignment giữ một tag mỗi token; packed encoder và linear emissions. Optional exact linear-chain CRF với log-partition và Viterbi, kiểm thử bằng exhaustive enumeration.

Chương: nlp-09, nlp-10, nlp-14

## nlp-span

Enumerate inclusive word spans; concat start/end/mean features rồi classify NONE hoặc entity type. Type IDs trong data bắt đầu 0, model dành class 0 nội bộ cho NONE. Không silently prune gold spans.

Chương: nlp-11, nlpv2-002, nlpv2-018

## nlp-relation

Shared contextual encoder, endpoint/interior entity vectors, ordered pair MLP và multi-label BCE. Input entities là GIVEN ở baseline này. Muốn đo end-to-end extraction phải feed entities dự đoán từ project span và dùng scorer triple/quadruple của đề.

Chương: nlp-12, nlp-15, nlp-17, nlp-18, nlpv2-009, nlpv2-010, nlpv2-011, nlpv2-012, nlpv2-013, nlpv2-014, nlpv2-015, nlpv2-016, nlpv2-017, nlpv2-019, nlpv2-020

## nlp-coreference

Given mention spans, shared encoder và pair scorer dự đoán same-cluster links. Decode connected components để bảo đảm equivalence. Training/validation báo mention-pair F1; đây không phải CoNLL average MUC/B³/CEAF.

Chương: nlpv2-004, nlpv2-005

## nlp-qa

Question SEP context; start/end heads chỉ được chọn context. Answer dùng inclusive word offsets trong context. Truncation làm mất answer bị báo lỗi; cần chuẩn bị sliding windows trước.

Chương: nlp-19

## nlp-candidates

Shared scratch encoder score từng context/candidate; softmax trong candidate set của cùng sample. Candidate order được phép đổi và prediction phải đổi tương ứng; không tạo head có fixed class semantics cho vị trí answer.

Chương: nlp-20, nlp-21, nlpv2-044, nlpv2-045, nlpv2-046, nlpv2-092, nlpv2-095, nlpv2-096, nlpv2-097

## nlp-retrieval

Có dense pooled retrieval và token MaxSim late interaction; padding bị mask trước MaxSim. Contrastive loss cho nhiều positives trùng document ID. Validation dùng toàn gallery, deduplicate document ID, không chỉ batch recall.

Chương: nlp-22, nlp-23, nlpv2-021, nlpv2-022, nlpv2-023, nlpv2-025, nlpv2-026, nlpv2-030

## nlp-seq2seq

Scratch pre-norm Transformer; train-only word/char vocabulary; BOS/EOS/PAD; target shift một lần, causal/padding masks rõ ràng. Có greedy autoregressive generation. Beam/copy/parser constraints chưa được ghép vào runner baseline.

Chương: nlp-24, nlp-25, nlp-26, nlp-27, nlp-28, nlpv2-006, nlpv2-008, nlpv2-031, nlpv2-032, nlpv2-033, nlpv2-034, nlpv2-035, nlpv2-036, nlpv2-038, nlpv2-039, nlpv2-040, nlpv2-041, nlpv2-042, nlpv2-043, nlpv2-050, nlpv2-061, nlpv2-062, nlpv2-063, nlpv2-064, nlpv2-065, nlpv2-066, nlpv2-067, nlpv2-069

## nlp-editing

Contextual tagger với KEEP/DELETE/REPLACE_token/APPEND_token; prediction xuất câu đã sửa. Edit vocabulary và aligned training tags phải được chuẩn bị từ train pairs, không lấy test outputs.

Chương: nlpv2-037

## nlp-parsing

Dependent/head projections và dot arc scores, relation classifier có điều kiện head; single-root directed MST khi decode. Token positions là 1..L; head=0 ROOT; dependency labels 0..R-1.

Chương: nlpv2-001, nlpv2-003, nlpv2-007

## nlp-boundaries

Mean word embedding từng sentence → [a,b,abs(a-b)] boundary feature → BiLSTM qua chuỗi boundaries → BCE. Một document mỗi record; batch_size=1 hỗ trợ số câu thay đổi.

Chương: nlpv2-081, nlpv2-084

## nlp-tfidf

Train-only char 3–5gram TF-IDF và LogisticRegression; serialize vectorizer+classifier cùng pipeline. Có unlabelled test inference và macro-F1/accuracy validation.

Chương: nlp-01

## cv-domain

CNN feature chia cho class head và domain head; gradient reversal tác động vào shared encoder, domain classifier vẫn minimize CE. Target train không nhãn dùng y=-1, domain=1; validation vẫn giữ nhãn riêng.

Chương: cvv2-015, cvv2-016

## cv-noisy-labels

CNN classifier với per-sample CE, giữ fraction mẫu loss thấp trong mỗi batch. Đây là small-loss baseline, không gắn nhãn DivideMix đầy đủ. Clean validation độc lập là điều kiện quan trọng.

Chương: cvv2-020

## cv-ood

Train classifier với known labels 0..C-1. Validation OOD label=-1 chỉ dùng evaluation; energy=-logsumexp(logits). Báo known-class accuracy và OOD AUROC khi có cả hai nhóm.

Chương: cvv2-017, cvv2-018

