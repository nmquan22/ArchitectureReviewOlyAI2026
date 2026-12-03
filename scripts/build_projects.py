"""Build the practice catalogue, notebooks, chapter bridges and static project reader."""
from pathlib import Path
import hashlib
import html
import json
import re
import sys
import markdown
import nbformat as nb
from site_navigation import section_navigation, copy_navigation_assets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Each entry is an independently usable task contract, NOT a claim to reproduce all linked papers.
# id, title, task, input schema, progression, baseline mechanism, metric, benchmark, ablation
SPECS = [
('cv-saliency','Fixation density và saliency prediction','saliency',{'x':'images/a.png','y':'fixations/a.npy'},
 'Center prior → image-conditioned fixation density → likelihood training → spatial bias và information gain',
 'U-Net sinh logits, spatial log-softmax tạo probability density tổng 1. Target là fixation counts H×W; NLL và NSS theo fixation weights. Đây là saliency distribution prediction, khác keypoint có semantic index.', 'nss','MIT1003/SALICON hoặc fixation maps được phép', 'Center prior và shuffled-image baseline, xem NSS cùng log-likelihood và spatial bias; không thay bằng segmentation accuracy.'),
('nlp-topics','Topic modeling','topics',{'text':'A document about science'},
 'Bag-of-words counts → latent topic mixtures → topic-word embeddings → variational neural topic models',
 'CountVectorizer fit train rồi LDA; xuất topic top words, held-out perplexity và document-topic weights cho test. Đây là probabilistic LDA baseline; ETM word-embedding objective trong chương là extension khác.', 'perplexity','20 Newsgroups hoặc corpus documents được phép', 'Số topics, stopword policy và minimum frequency trên train; perplexity không tự phản ánh interpretability, cần đọc top words và stability.'),
('cv-classification','Phân loại ảnh và backbone','classification', {'x':'images/a.png','y':0},
 'CNN nhỏ → residual learning → backbone hiện đại → kiểm tra resolution và data efficiency',
 'Encoder stride 4 → global average pooling → linear classifier. Có lựa chọn ResNet18, EfficientNet-B0, ConvNeXt-Tiny, Swin-T và ViT-B/16 bằng torchvision; tất cả weights=None.', 'macro_f1','CIFAR-10/100, Oxford Flowers hoặc dữ liệu ImageFolder của đề', 'Giữ split/augmentation; so CNN nhỏ và ResNet18 cùng thời gian, rồi mới đổi resolution.'),
('cv-multilabel','Multi-label và mất cân bằng','multilabel',{'x':'images/a.png','y':[1,0]},
 'Single-label CE → independent sigmoid → threshold theo lớp → hiệu chỉnh prior khi có bằng chứng',
 'Shared CNN và C logits độc lập; BCEWithLogits trên multi-hot targets. Threshold là quyết định tách khỏi learning objective.', 'f1','PASCAL VOC multi-label; nhãn của đề', 'Threshold 0.5 → một threshold chung từ validation → per-class nếu mỗi lớp đủ mẫu; báo cả precision/recall.'),
('cv-fewshot','Few-shot recognition','fewshot',{'x':'images/a.png','y':3},
 'Classifier cố định → nearest-neighbor embedding → support prototypes → episodic training',
 'CNN dùng chung cho support/query; prototype là trung bình support features; logits là âm squared Euclidean distance. Mỗi batch là một episode, lấy mẫu đầu mỗi lớp làm support và phần còn lại làm query.', 'accuracy','Omniglot hoặc miniImageNet theo split novel-class', 'So cosine và Euclidean, số shots và supervised-pretraining. Tách novel classes và support/query trước mọi tuning.'),
('cv-ssl','Học representation với dữ liệu chưa nhãn','ssl',{'x':'images/a.png'},
 'Supervised ít nhãn → two-view contrastive → EMA teacher → variance/covariance constraints',
 'Có SimCLR, BYOL và VICReg ở mức CNN ảnh hoàn chỉnh. Hai views hiện dùng nhiễu nhẹ và horizontal flip; đây là baseline view pipeline cần chỉnh theo semantics. Lưu encoder để làm linear probe, không chọn kết luận theo SSL loss.', 'loss','Ảnh train chưa nhãn được phép sử dụng; downstream split của đề', 'So supervised và SSL + supervised dưới cùng tổng thời gian. Kiểm tra feature variance, linear probe và độ nhạy với crop/noise.'),
('cv-detection','Object detection','detection',{'x':'images/a.png','boxes':[[10,12,30,40]],'labels':[1]},
 'Một bbox/ảnh → proposals → shared feature/RPN → multi-scale hoặc dense assignment',
 'Faster R-CNN với CNN nhỏ tự khởi tạo, anchors nhiều scale và RoIAlign. Box labels bắt đầu từ 1; 0 dành cho background. Image là RGB float [0,1], boxes là xyxy pixel ở ảnh gốc.', 'map','PASCAL VOC, COCO subset hoặc đề detection', 'Giữ head/loss rồi đổi resolution/anchor sizes. Đo AP50/AP75, proposal recall và phân bố kích thước bbox.'),
('cv-segmentation','Semantic segmentation','segmentation',{'x':'images/a.png','y':'masks/a.png'},
 'Pixel classifier → encoder/decoder → skip connections → multi-scale/boundary supervision',
 'U-Net nhỏ với shallow skip giữ chi tiết và nhánh sâu giữ ngữ cảnh. Target là class-ID H×W; 255 là ignore. Không resize mask bằng bilinear.', 'miou','Oxford-IIIT Pet, ISIC hoặc segmentation của đề', 'CE → CE+Dice là thí nghiệm sau baseline; giữ encoder rồi so crop, positive sampling và output stride.'),
('cv-instance','Instance segmentation','instance',{'x':'images/a.png','boxes':[[10,12,30,40]],'labels':[1],'masks':'masks/a.npy'},
 'Foreground components → distance/watershed → proposal + mask từng vật → mask-set formulation',
 'Mask R-CNN scratch với shared backbone, box branch và mask branch. masks là N×H×W để giữ overlap; cũng nhận instance-ID map theo thứ tự ID tăng dần. Mỗi mask phải khớp box và class.', 'map','Penn-Fudan hoặc dữ liệu có instance masks', 'So U-Net+components và Mask R-CNN trên cùng instances; xem riêng merge/split và recall vật nhỏ.'),
('cv-keypoint','Keypoint estimation','keypoint',{'x':'images/a.png','points':[[.3,.4,1],[.7,.2,0]]},
 'Regression trực tiếp → Gaussian heatmaps → subpixel/soft-argmax → coordinate classification',
 'Có coordinate regression và heatmap head. Điểm dùng x/W,y/H trong [0,1] và visibility; loss chỉ supervise điểm visible. Heatmap được decode về normalized coordinates.', 'accuracy','MPII/COCO keypoints theo crop hoặc landmark dataset', 'coordinate.json so config heatmap; cùng backbone, cùng data. Sau đó thay heatmap resolution/sigma và kiểm tra flip mapping trái-phải.'),
('cv-ocr','OCR recognition','ocr',{'x':'crops/a.png','transcript':'hello'},
 'Feature theo cột → CRNN/CTC alignment → attention decoder → rectification và language refinement',
 'Shared CNN giữ width thành time steps, pooling theo chiều cao, BiLSTM và CTC. Vocabulary ký tự fit train; blank=0. Kiểm tra T phải đủ cho cả repeated characters. Crop cùng kích thước trong mỗi batch, ưu tiên width buckets.', 'cer','IAM, IIIT5K, SVT hoặc text crops của đề', 'Giữ aspect ratio/width trước tăng decoder. So CTC greedy và decoder mạnh hơn bằng CER, word exact match và runtime.'),
('cv-tracking','Multi-object tracking','tracking',{'frame':0,'video':'v1','boxes':[[1,2,20,30]],'labels':[0]},
 'IoU association → constant velocity → class gating → appearance features và re-identification',
 'Hungarian assignment trên IoU với dự báo constant velocity; giữ track qua max_age frames và cấp ID mới cho unmatched detections. Reset state giữa videos. Input detections được cố định để tách lỗi detector khỏi association.', 'idf1','MOTChallenge detections hoặc video boxes của đề', 'IoU threshold và max_age trước appearance model; soi occlusion/crossing. IDF1/MOTA cần GT IDs để chấm bằng TrackEval.'),
('cv-video','Video classification và temporal localization','video',{'x':'clips/a.npy','y':0},
 'Frame CNN → temporal pooling → recurrent sequence → temporal attention/localization',
 'Input T×3×H×W, CNN chung từng frame rồi GRU đọc feature sequence và class head. Chia theo video/subject; temporal sampling là một phần của data contract.', 'macro_f1','UCF101/HMDB51 hoặc clip classification của đề', 'Mean feature và GRU với cùng cached features; đảo thứ tự frame để kiểm tra model dùng motion hay chỉ scene shortcut.'),
('cv-video-mask','Video mask propagation','video_mask',{'x':'clips/a.npy','y':'masks/a.npy','first_mask':'masks/first.npy'},
 'Segment từng frame → mask-conditioned propagation → memory keys/values → long-term memory management',
 'Baseline nhận frame hiện tại, frame trước và mask dự đoán trước; chỉ frame đầu được GT khi inference. Loss trên các frame sau; gradient đi qua các bước propagation. Không dùng GT từng frame khi test.', 'miou','DAVIS semi-supervised video object segmentation', 'Ablate previous mask, frame difference và reset interval. Báo drift theo vị trí frame và lỗi sau occlusion.'),
('cv-restoration','Denoising và super-resolution','restoration',{'x':'lr/a.png','y':'hr/a.png'},
 'Nội suy → residual CNN → học upsampling → gating/attention và degradation phù hợp',
 'Conv stem → nhiều gated residual blocks → Conv/PixelShuffle → cộng bicubic nếu bật residual. scale=1 cho denoising, scale>1 cho SR. Đây là gated residual baseline, không phải implementation nguyên bản NAFNet/Restormer/SwinIR.', 'psnr','DIV2K, BSD68 hoặc cặp LR/HR aligned của đề', 'scale, residual on/off, depth và degradation phải thử riêng. Báo PSNR trên cùng color space/range/crop border; xem bicubic oracle trước.'),
('cv-flow','Optical flow estimation','flow',{'x':['frames/a.png','frames/b.png'],'y':'flow/a.flo','valid':'valid/a.png'},
 'Template matching → brightness constancy/Horn–Schunck → learned shared features/FlowNetC → correlation và iterative refinement',
 'Hai frames → shared CNN stride 4 → L2-normalized local correlation volume → residual flow update → warp feature frame 2 → lặp refinement → upsample và đổi flow từ feature pixels sang image pixels. Không gắn tên RAFT cho baseline local-correlation này.', 'epe','FlyingChairs (official split), FlyingThings3D hoặc MPI Sintel (scene split)', 'radius, iterations, photometric loss, occlusion/valid mask và shared encoder là các ablation riêng. So EPE với zero-flow; kiểm tra dấu warp và vector scale trước train.'),
('cv-stereo','Stereo disparity','stereo',{'x':['left/a.png','right/a.png'],'y':'disparity/a.npy'},
 'Rectified epipolar search → 1D disparity cost volume → regularization → soft-argmin',
 'Shared CNN và disparity cost volume theo trục x; Conv3d regularize rồi soft-argmin. Output disparity là pixel ảnh gốc, d=x_left-x_right dương. Zero/invalid disparity bị loại khỏi loss.', 'mae','Scene Flow hoặc KITTI stereo theo split scene', 'Max disparity là giới hạn recall; kiểm tra theo width/scale. So L1, robust loss và left-right consistency, không flip ngang cặp một cách độc lập.'),
('cv-depth','Dense depth regression','depth',{'x':'images/a.png','y':'depth/a.npy'},
 'Pixel regression → encoder/decoder → scale-aware hoặc scale-invariant objectives → self-supervision có geometry',
 'Supervised U-Net trả depth map; invalid/nonpositive pixels được mask. Dùng mét hoặc scale được ghi rõ trong preprocessing. Baseline này không suy ra camera pose hay dùng photometric self-supervision.', 'mae','NYU Depth V2, KITTI depth hoặc depth maps của đề', 'So raw-depth L1 với log-depth/scale-invariant trên cùng protocol. Tách absolute scale và relative structure khi đọc metric.'),
('cv-matching','Feature correspondence và assignment','matching',{'x':'features/pair.npy','y':[2,0,-1,1]},
 'Nearest neighbors → mutual matches → contextual descriptors → global assignment và unmatched handling',
 'Input 2×N×D descriptors đã được cung cấp/cache; shared trainable projection → normalized dot scores → dustbin cho unmatched. CE theo hàng khi train; validation/inference mặc định Hungarian một-một với nhiều dummy unmatched columns, hoặc assignment=row để ablate. Sinkhorn cân bằng có implementation riêng để học transport nhưng không thay dustbin marginals của SuperGlue.', 'accuracy','Descriptor pairs từ HPatches hoặc features của đề', 'Nearest neighbor, mutual filtering, learned projection và assignment một-một; report matching precision/recall và downstream geometry.'),
('cv-anomaly','Normal-only anomaly detection','anomaly',{'x':'images/a.png','y':0},
 'Reconstruction → nearest-neighbor feature memory → coreset → global logical constraints',
 'Baseline offline không checkpoint: RGB/local-contrast patch descriptors → greedy coreset normal → patch nearest distance → max image score. Để đạt chất lượng PatchCore cần thay descriptor bằng encoder được phép; mini-lab paper và baseline hiện tại được phân biệt rõ.', 'image_auroc','MVTec AD/LOCO AD với normal-only train', 'Random subset và coreset cùng memory; descriptor frozen, threshold và contamination riêng. Không đưa defect ảnh train vào normal bank.'),
('cv-counting','Density-based counting','counting',{'x':'images/a.png','y':'density/a.npy'},
 'Global count regression → density map → point localization → point-set matching',
 'U-Net sinh nonnegative density qua softplus. Density target có tổng bằng số vật; khi resize phải giữ tổng density. Count là tổng pixels prediction; loss MSE density, metric MAE count.', 'mae','ShanghaiTech hoặc point annotations của đề', 'Global count baseline vs density, crop-aware density sum, sigma và image resolution. P2PNet Hungarian trong chương là bước point-set khác cần so riêng.'),
('cv-change','Change detection','change',{'x':['before/a.png','after/a.png'],'y':'change/a.png'},
 'Pixel difference → paired encoder → spatial change mask → semantic interaction',
 'Stack hai ảnh aligned thành 6 channels rồi U-Net dự đoán binary change. Target là 0/1, 255 ignore; augmentation không được phá alignment và chronology.', 'miou','LEVIR-CD hoặc remote-sensing image pairs', 'Raw difference, concatenation và siamese abs-difference; kiểm tra illumination/registration artifacts trước tăng attention.'),
('cv-pointcloud','Point-cloud learning','points',{'x':'clouds/a.npy','y':0},
 'Ordered-vector MLP → shared point encoder/symmetric pooling → local neighborhoods → dynamic graphs',
 'N×3 coordinates → shared point MLP → max over points → classifier. Permutation invariant được kiểm thử; centering/scale phải fit đúng protocol và ghi rõ units.', 'macro_f1','ModelNet10/40 hoặc point sets của đề', 'So points count, random rotation đúng symmetry và max/mean pooling; sau đó mới thêm local grouping/DGCNN.'),
('cv-generation','Small-image generative modeling','diffusion',{'x':'images/a.png'},
 'Autoencoder → denoising at multiple noise levels → DDPM reverse chain → faster sampling/flow objectives',
 'Small U-Net nhận noisy image và time embedding, học noise MSE; có sampler reverse DDPM với posterior variance đúng. Input RGB [0,1] được đổi sang [-1,1]. Validation noise-loss chỉ kiểm tra objective; chưa đo FID/KID và không phải thước đo chất lượng sinh ảnh.', 'loss','CIFAR-10 32×32 hoặc dataset ảnh nhỏ được phép', 'Fix seed/noise schedule; so sample grid, speed/steps và diversity. Dùng evaluator FID/KID của đề nếu generative quality được chấm.'),
('cv-decoder-repair','Corrupted decoder repair','decoder_repair',{'x':'latents/a.npy','y':'images/a.png'},
 'Decoder hỏng → fine-tune paired reconstruction → regularize về checkpoint gốc → thêm feature/perceptual supervision',
 'Latent vector → linear spatial seed → convolution decoder. Bắt buộc --init với checkpoint hỏng có cùng architecture. L1 reconstruction và L2-SP trên weights ban đầu; custom decoder của BTC cần thay make_model bằng đúng kiến trúc trước load state.', 'psnr','Paired latent/image của Corrupt Decoder hoặc decoder-repair dataset', 'Scratch, corrupted init, L2-SP và perceptual loss phải tách riêng. Latent noise/target augmentation chỉ dùng khi giữ đúng pairing/distribution.'),
('cv-robot','Vision + instruction robot policy','robot',{'grid':[[[1,0]]*8]*8,'mission':'go to red ball','robot_id':0,'direction':0,'carrying':None,'y':0},
 'Global CNN/text concat → spatial tokens → instruction cross-attention → state/task-stage conditioning',
 '8×8 object/color embeddings + position → instruction query cross-attention; robot ID, direction và carrying được đưa vào action head. Sáu actions; snapshots độc lập, không tạo history giả.', 'accuracy','IOAI 2026 Robot Chasing', 'Global pooling vs spatial readout; có/không robot ID, carrying và direction. Rotation phải đổi cả mission/orientation/action nếu thực sự equivariant.'),
('cv-adversarial','Adversarial optimization','classification',{'x':'images/a.png','y':0},
 'Input gradient → FGSM → projected iterative attack → đồng thời attack một model và bảo vệ model kia',
 'Train/load classifier baseline rồi PGD trong raw [0,1] pixels, projection về L∞ ball và clip range. --protected thêm objective giữ classifier thứ hai đúng. Preprocessing cần nằm trong model wrapper khi dùng checkpoint khác.', 'macro_f1','IOAI Double Agent Dilemma hoặc classifier/image pairs của đề', 'Report clean-correct denominator, attack success, max L∞ và preserved-model accuracy. Không dùng robust accuracy thay cho attack success.'),
('cv-xai','Image explanations và interventions','classification',{'x':'images/a.png','y':0},
 'Saliency gradient → baseline-aware attribution → integrated gradients → deletion/sufficiency tests',
 'Train/load classifier; Integrated Gradients dùng trapezoidal integration từ baseline zero. Xuất attribution theo pixel; test completeness với linear model. Attention/heatmap đẹp chưa xác nhận faithfulness trên ảnh thật.', 'macro_f1','Classifier với evaluator deletion/insertion hoặc mask-budget của đề', 'So random mask cùng budget, thay baseline, tăng integration steps và đo score khi bỏ/giữ vùng được chọn.'),
('cv-quality','Image quality/gaze-style regression','regression',{'x':'images/a.png','y':[.7]},
 'Handcrafted quality statistics → image encoder regression → ordinal/ranking constraints',
 'CNN shared backbone và scalar head, MSE training và MAE validation. Nếu target ordinal hoặc benchmark chấm correlation cần thêm đúng evaluator; không nhầm scalar quality với restoration PSNR.', 'mae','KonIQ-10k/TID2013 hoặc image regression của đề', 'Constant-mean baseline, MAE vs MSE, normalize score bằng train-only statistics; xem Pearson/Spearman theo official protocol.'),
('nlp-classification','Scratch text classification và sentence pairs','text',{'text':'The service is slow','text2':'service','y':0},
 'TF-IDF → word embeddings/pooling → BiLSTM attention → small Transformer và pair interaction',
 'Train-only word vocabulary; packed BiLSTM/LSTM attention pooling hoặc pre-norm Transformer; pair inputs có SEP và cân bằng truncation hai phía. Không tải pretrained weights.', 'macro_f1','GLUE MRPC/SST-2, AG News hoặc classification của đề', 'bilstm, lstm và transformer cùng vocab/split/time; lưu probabilities để ensemble và tune threshold bằng validation.'),
('nlp-regression','Target-conditioned text regression','text_regression',{'text':'Food is great','text2':'Food','y':[7.,6.]},
 'Constant mean → target-aware pair encoder → bounded/ordinal modeling → structured extraction khi target chưa biết',
 'Text + target qua shared scratch encoder và K-dimensional head; MSE training, MAE validation. Aspect được cho trong input; chưa phải end-to-end DimASTE/DimASQP.', 'mae','SemEval DimABSA given-aspect regression hoặc lexical complexity', 'Constant mean vs model; bounded output vs raw+clip, target removed ablation và metric official VA/cF1 riêng.'),
('nlp-tagging','Token tagging và CRF','tagging',{'text':'John visits Hanoi','tags':[1,0,1]},
 'Token CE → BIO/BIOES → linear-chain transitions → global Viterbi decoding',
 'Whitespace-word alignment giữ một tag mỗi token; packed encoder và linear emissions. Optional exact linear-chain CRF với log-partition và Viterbi, kiểm thử bằng exhaustive enumeration.', 'f1','CoNLL-2003, WNUT hoặc token labels của đề', 'Linear vs CRF cùng encoder; report entity F1 và invalid BIO transitions, không chỉ token accuracy. Subword tokenizer cần adapter alignment riêng.'),
('nlp-span','Span extraction','span',{'text':'New York university','spans':[[0,1,0]]},
 'BIO flat → enumerate bounded spans → endpoint/interior representations → structured relations giữa spans',
 'Enumerate inclusive word spans; concat start/end/mean features rồi classify NONE hoặc entity type. Type IDs trong data bắt đầu 0, model dành class 0 nội bộ cho NONE. Không silently prune gold spans.', 'f1','GENIA/ACE-style nested spans hoặc entity spans của đề', 'Gold span-width recall, NONE sampling, nested vs flat decoding; đo exact entity-span F1 trước relation stage.'),
('nlp-relation','Relation và structured extraction','relation',{'text':'John visits Hanoi','entities':[[0,0],[2,2]],'relations':[[0,1,0]]},
 'Given entities → ordered pair classifier → cascade extraction → token-pair/grid linking',
 'Shared contextual encoder, endpoint/interior entity vectors, ordered pair MLP và multi-label BCE. Input entities là GIVEN ở baseline này. Muốn đo end-to-end extraction phải feed entities dự đoán từ project span và dùng scorer triple/quadruple của đề.', 'f1','SemEval relation extraction, DocRED given mentions hoặc cặp aspect/opinion', 'Oracle entities vs predicted entities; direction, NONE imbalance, candidate recall. VA/category heads là extension riêng, không có benchmark DimASQP được bịa sẵn.'),
('nlp-coreference','Coreference resolution','coref',{'text':'John said he left','entities':[[0,0],[2,2]],'clusters':[0,0]},
 'Mention pairs → antecedent scoring → span pruning → document-level refinement',
 'Given mention spans, shared encoder và pair scorer dự đoán same-cluster links. Decode connected components để bảo đảm equivalence. Training/validation báo mention-pair F1; đây không phải CoNLL average MUC/B³/CEAF.', 'f1','OntoNotes/CoNLL coreference với given mentions', 'Given vs predicted mentions, distance pruning và pair threshold; dùng official coreference scorer khi so paper.'),
('nlp-qa','Extractive QA','qa',{'text':'John lives in Hanoi','question':'Where does John live','answer':[3,3]},
 'Question/context pair → start/end logits → valid span decoding → windows/no-answer',
 'Question SEP context; start/end heads chỉ được chọn context. Answer dùng inclusive word offsets trong context. Truncation làm mất answer bị báo lỗi; cần chuẩn bị sliding windows trước.', 'accuracy','SQuAD-style extractive QA', 'Context window, max answer length và oracle answer coverage. Exact word-span baseline cần char offsets/token-F1 adapter để so official SQuAD.'),
('nlp-candidates','Candidate QA và grounded reasoning','candidate',{'text':'A is left of B','candidates':['A','B'],'answer_index':0},
 'Sentence classifier → candidate-conditioned scoring → evidence retrieval → graph/numeric constraints',
 'Shared scratch encoder score từng context/candidate; softmax trong candidate set của cùng sample. Candidate order được phép đổi và prediction phải đổi tương ứng; không tạo head có fixed class semantics cho vị trí answer.', 'accuracy','SpartQA candidate setting, SWAG-style choices, sense/gloss matching', 'Candidate oracle recall trước tăng model; shuffle candidates; evidence-only vs full context. Numeric/program execution cần rule/evaluator riêng.'),
('nlp-retrieval','Retrieval và reranking','retrieval',{'text':'where is Hanoi','positive':'Hanoi is in Vietnam','positive_id':'d1'},
 'BM25 → pooled bi-encoder → in-batch contrastive → hard negatives/late interaction',
 'Có dense pooled retrieval và token MaxSim late interaction; padding bị mask trước MaxSim. Contrastive loss cho nhiều positives trùng document ID. Validation dùng toàn gallery, deduplicate document ID, không chỉ batch recall.', 'recall@1','BEIR/SciFact hoặc query/document pairs của đề', 'BM25 vs dense, hard negatives và late interaction trên cùng gallery; report Recall@K và latency/index size trước reranker.'),
('nlp-seq2seq','Conditional sequence generation','seq2seq',{'text':'hello world','target_text':'xin chào'},
 'RNN attention → encoder/decoder Transformer → subword regularization → copy/edit/constrained generation',
 'Scratch pre-norm Transformer; train-only word/char vocabulary; BOS/EOS/PAD; target shift một lần, causal/padding masks rõ ràng. Có greedy autoregressive generation. Beam/copy/parser constraints chưa được ghép vào runner baseline.', 'cer','IWSLT14/paired correction/cipher hoặc parallel text của đề', 'Tokenizer unit, label smoothing, max length và architecture thử riêng; BLEU/chrF dùng official evaluator khi task translation, CER ở đây chỉ chấm transduction.'),
('nlp-editing','Text correction bằng edit tags','editing',{'text':'I likes cats','tags':[0,2,0]},
 'Sequence generation → per-token edit classification → iterative edits → insertion/reordering',
 'Contextual tagger với KEEP/DELETE/REPLACE_token/APPEND_token; prediction xuất câu đã sửa. Edit vocabulary và aligned training tags phải được chuẩn bị từ train pairs, không lấy test outputs.', 'accuracy','BEA-2019/FCE hoặc text correction pairs đã align', 'KEEP majority baseline, coverage của edit vocabulary và một-vs-nhiều vòng; token accuracy chỉ là diagnostic, chấm sentence exact/GEC scorer trên output cuối.'),
('nlp-parsing','Dependency parsing','parsing',{'text':'John likes tea','heads':[2,0,2],'labels':[0,1,1]},
 'Local head scores → biaffine-style arc scoring → label scorer → single-root global tree constraints',
 'Dependent/head projections và dot arc scores, relation classifier có điều kiện head; single-root directed MST khi decode. Token positions là 1..L; head=0 ROOT; dependency labels 0..R-1.', 'las','Universal Dependencies CoNLL-U converted to word/head/label records', 'Argmax vs MST, UAS/LAS, punctuation protocol và root count. Constituency CKY trong chương cần span-tree formulation riêng.'),
('nlp-boundaries','Document boundary/style-change detection','boundary',{'sentences':['First author sentence','Second author sentence'],'y':[1]},
 'Whole-document label → adjacent-sentence scorer → sequence refinement → document-level validation',
 'Mean word embedding từng sentence → [a,b,abs(a-b)] boundary feature → BiLSTM qua chuỗi boundaries → BCE. Một document mỗi record; batch_size=1 hỗ trợ số câu thay đổi.', 'f1','PAN style-change detection hoặc archive-edit localization', 'Sentence-pair-only vs document context; topic shift negatives, boundary threshold và cross-document split.'),
('nlp-tfidf','TF-IDF baseline','text',{'text':'A helpful review','y':1},
 'Word counts → TF-IDF → char ngrams → regularized linear classifier',
 'Train-only char 3–5gram TF-IDF và LogisticRegression; serialize vectorizer+classifier cùng pipeline. Có unlabelled test inference và macro-F1/accuracy validation.', 'macro_f1','AG News/MRPC/authorship hoặc classification của đề', 'Word/char ngrams, min_df và regularization; xem top features và group split trước đổi neural architecture.'),
('cv-domain','Domain adaptation','classification',{'x':'images/a.png','y':0,'domain':0},
 'Source-only → mixed-domain normalization → gradient reversal/domain-adversarial training → target adaptation protocol',
 'CNN feature chia cho class head và domain head; gradient reversal tác động vào shared encoder, domain classifier vẫn minimize CE. Target train không nhãn dùng y=-1, domain=1; validation vẫn giữ nhãn riêng.', 'macro_f1','Office-Home/Digits domains hoặc source/target train được phép', 'Source-only vs DANN cùng backbone; kiểm tra target data được phép và negative transfer. TENT trong chương có protocol khác, chưa tích hợp vào inference runner.'),
('cv-noisy-labels','Noisy-label learning','classification',{'x':'images/a.png','y':0},
 'CE mọi mẫu → loss inspection → small-loss selection → co-training/mixture modeling',
 'CNN classifier với per-sample CE, giữ fraction mẫu loss thấp trong mỗi batch. Đây là small-loss baseline, không gắn nhãn DivideMix đầy đủ. Clean validation độc lập là điều kiện quan trọng.', 'macro_f1','CIFAR synthetic label noise hoặc train labels nhiễu của đề', 'CE vs keep_fraction; sweep noise rate/fraction trên validation. Không coi loss nhỏ là bằng chứng nhãn chắc chắn sạch.'),
('cv-ood','Open-set/OOD detection','ood',{'x':'images/a.png','y':-1},
 'Closed-set classifier → max probability threshold → energy score → calibrated reject decision',
 'Train classifier với known labels 0..C-1. Validation OOD label=-1 chỉ dùng evaluation; energy=-logsumexp(logits). Báo known-class accuracy và OOD AUROC khi có cả hai nhóm.', 'accuracy','CIFAR/SVHN cross-dataset hoặc unknown-class split', 'MSP vs energy cùng classifier; threshold trên validation, stratify far/near OOD và known-class errors.'),
]

OVERRIDES = {
 'cv-multilabel': {'classes': 2}, 'cv-fewshot': {'batch_size': 20, 'shots':1, 'queries':3, 'ways':5, 'novel_classes':True},
 'cv-ssl': {'variant': 'simclr', 'batch_size': 32},
 'cv-keypoint': {'keypoints': 2, 'variant': 'heatmap'},
 'cv-ocr': {'unit': 'char', 'batch_size': 8},
 'cv-video': {'input': 'tensor'}, 'cv-video-mask': {'input': 'tensor', 'batch_size': 1},
 'cv-flow': {'paired': True, 'batch_size': 1, 'iterations': 3, 'radius': 3},
 'cv-stereo': {'paired': True, 'batch_size': 1, 'max_disp': 32},
 'cv-matching': {'input': 'tensor', 'feature_dim': 128, 'assignment':'hungarian'},
 'cv-anomaly': {'bank_size': 256}, 'cv-change': {'paired': True},
 'cv-pointcloud': {'input': 'tensor'}, 'cv-generation': {'noise_steps': 100},
 'cv-decoder-repair': {'input': 'tensor', 'latent_dim': 128, 'image_size': 32, 'l2_sp': .0001},
 'cv-robot': {'classes': 6}, 'cv-quality': {'classes': 1},
 'nlp-regression': {'classes': 2},
 'nlp-tagging': {'classes': 3, 'tag_names': ['O','B-ENT','I-ENT'], 'crf': True},
 'nlp-editing': {'classes': 3, 'edit_names': ['KEEP','DELETE','REPLACE_like']},
 'nlp-retrieval': {'variant': 'dense'}, 'nlp-seq2seq': {'unit': 'char', 'max_new_tokens': 128},
 'nlp-boundaries': {'batch_size': 1},
 'cv-domain': {'domains': 2, 'domain_weight': .1},
 'cv-noisy-labels': {'keep_fraction': .7},
}


def project_for(track, n):
    if track == 'vision':
        if n <= 5: return 'cv-classification'
        if n == 6: return 'cv-multilabel'
        if n == 7: return 'cv-fewshot'
        if n <= 14: return 'cv-detection'
        if n <= 19: return 'cv-segmentation'
        if n <= 22: return 'cv-instance'
        if n == 23: return 'cv-keypoint'
        if n <= 26: return 'cv-ocr'
        return {27:'cv-tracking',28:'cv-video',29:'cv-ssl',30:'cv-ssl',31:'cv-restoration',32:'cv-robot'}[n]
    if track == 'nlp':
        if n == 1: return 'nlp-tfidf'
        if n <= 8: return 'nlp-classification'
        return {9:'nlp-tagging',10:'nlp-tagging',11:'nlp-span',12:'nlp-relation',13:'nlp-classification',14:'nlp-tagging',15:'nlp-relation',16:'nlp-regression',17:'nlp-relation',18:'nlp-relation',19:'nlp-qa',20:'nlp-candidates',21:'nlp-candidates',22:'nlp-retrieval',23:'nlp-retrieval',24:'nlp-seq2seq',25:'nlp-seq2seq',26:'nlp-seq2seq',27:'nlp-seq2seq',28:'nlp-seq2seq',29:'nlp-classification',30:'nlp-classification',31:'nlp-classification',32:'nlp-classification'}[n]
    if track == 'cvv2':
        if n <= 7: return 'cv-ssl'
        if n <= 10: return 'cv-classification'
        if n <= 12: return 'cv-fewshot'
        if n <= 14: return 'cv-classification'
        if n <= 16: return 'cv-domain'
        if n <= 18: return 'cv-ood'
        if n <= 20: return 'cv-noisy-labels' if n == 20 else 'cv-classification'
        if n in (21,22,29,30): return 'cv-matching'
        if n in (23,24,33,34,40): return 'cv-flow'
        if n == 25: return 'cv-stereo'
        if n in (26,27,28): return 'cv-depth'
        if n in (31,32): return 'cv-tracking'
        if n == 35: return 'cv-video-mask'
        if n in (36,37,38): return 'cv-video'
        if 41 <= n <= 52: return 'cv-restoration'
        if n in (55,56): return 'cv-quality'
        if n == 57: return 'cv-saliency'
        if n == 58: return 'cv-quality'
        if n == 59: return 'cv-classification'
        if 61 <= n <= 64: return 'cv-pointcloud'
        if n in (71,72,75,79): return 'cv-generation'
        if 81 <= n <= 90: return 'cv-ocr'
        if 91 <= n <= 93: return 'cv-anomaly'
        return {94:'cv-segmentation',95:'cv-instance',96:'cv-change',97:'cv-classification',98:'cv-counting'}[n]
    if n in (1,3,7): return 'nlp-parsing'
    if n == 2: return 'nlp-span'
    if n in (4,5): return 'nlp-coreference'
    if n in (6,8): return 'nlp-seq2seq'
    if 9 <= n <= 20: return 'nlp-span' if n == 18 else 'nlp-relation'
    if n in (21,22,23,25,26,30): return 'nlp-retrieval'
    if n == 37: return 'nlp-editing'
    if 31 <= n <= 43: return 'nlp-seq2seq'
    if n in (44,45,46): return 'nlp-candidates'
    if n == 50: return 'nlp-seq2seq'
    if n in (51,54,56,57): return 'nlp-classification'
    if 61 <= n <= 69: return 'nlp-seq2seq'
    if 71 <= n <= 80: return 'nlp-classification'
    if n in (81,84): return 'nlp-boundaries'
    if n in (82,83,87,88,89,90,91,92,93,94,95,96,97):
        return {87:'nlp-classification',88:'nlp-classification',89:'nlp-classification',90:'nlp-classification',91:'nlp-topics',92:'nlp-candidates',93:'nlp-regression',94:'nlp-regression',95:'nlp-candidates',96:'nlp-candidates',97:'nlp-candidates'}.get(n,'nlp-classification')
    raise ValueError((track, n))


def commands(pid, task):
    if task == 'topics':
        return [f'python -m olympic.run topics --config projects/{pid}/config.json --train data/{pid}/train.jsonl --valid data/{pid}/valid.jsonl --test data/{pid}/test.jsonl --output runs/{pid}']
    if task == 'tracking':
        return [f'python -m olympic.run track --data data/{pid}/test.jsonl --output runs/{pid}/predictions.json']
    if task == 'anomaly':
        return [f'python -m olympic.run anomaly --config projects/{pid}/config.json --train data/{pid}/train.jsonl --valid data/{pid}/valid.jsonl --output runs/{pid}',
                f'python -m olympic.run anomaly-predict --bank runs/{pid}/bank.pt --data data/{pid}/test.jsonl --output runs/{pid}/predictions.json']
    if pid == 'nlp-tfidf':
        return [f'python -m olympic.run tfidf --train data/{pid}/train.jsonl --valid data/{pid}/valid.jsonl --test data/{pid}/test.jsonl --output runs/{pid}']
    init = ' --init checkpoints/corrupted_decoder.pt' if task == 'decoder_repair' else ''
    cmd = [f'python -m olympic.run train --config projects/{pid}/config.json --train data/{pid}/train.jsonl --valid data/{pid}/valid.jsonl --output runs/{pid}{init}']
    if pid in ('cv-adversarial', 'cv-xai'):
        command = 'attack' if pid == 'cv-adversarial' else 'explain'
        cmd.append(f'python -m olympic.run {command} --checkpoint runs/{pid}/best.pt --data data/{pid}/valid.jsonl --output runs/{pid}/{command}.json')
    else:
        support = f' --support data/{pid}/support.jsonl' if task == 'fewshot' else ''
        cmd.append(f'python -m olympic.run predict --checkpoint runs/{pid}/best.pt --data data/{pid}/test.jsonl --output runs/{pid}/predictions.json{support}')
    return cmd


def notebook(pid, title, body, cfg, task):
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n'+body.split('## Chạy')[0])]
    cells.append(nb.v4.new_code_cell("from pathlib import Path\nimport json, sys, subprocess\n# Open from the cloned repository; no downloads or installs are triggered.\nROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p/'olympic').is_dir()), None)\nif ROOT is None:\n    raise RuntimeError('Set working directory to ArchitectureReviewOlyAI2026 first')\nimport os\nos.chdir(ROOT)\nif str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))"))
    cells.append(nb.v4.new_code_cell(f"CONFIG = ROOT/'projects/{pid}/config.json'\nDATA = ROOT/'data/{pid}'\nRUN = ROOT/'runs/{pid}'\nconfig = json.loads(CONFIG.read_text())\nconfig"))
    cells.append(nb.v4.new_markdown_cell('## Dữ liệu thật và split\nĐổi DATA tới manifests đã chuẩn bị. Train/valid khác sample và group. Không thay bằng random tensors để suy ra chất lượng. Test giữ đúng thứ tự và ID gốc.'))
    cells.append(nb.v4.new_code_cell("from olympic.data import records\nmanifest = DATA/('test.jsonl' if config['task']=='tracking' else 'train.jsonl')\nsamples = records(manifest)\nprint('Samples:', len(samples))\nprint(samples[0])"))
    cells.append(nb.v4.new_markdown_cell('## Kiểm tra trước train\nOverlay ảnh/target hoặc in token/label alignment, overfit 16–32 mẫu, xác nhận metric constant baseline. Giữ checkpoint của cấu hình đầu tiên chạy trọn pipeline.'))
    for command in commands(pid, task):
        # Use exact structured argv, not shell strings; commands remain editable in the notebook.
        argv = command.split()
        argv[0] = '{PYTHON}'
        cells.append(nb.v4.new_code_cell("RUN.mkdir(parents=True, exist_ok=True)\nruntime_config = RUN/'config.json'\nruntime_config.write_text(json.dumps(config, indent=2))\nargv = "+repr(argv)+f"\nargv = [arg.replace('data/{pid}', str(DATA)).replace('runs/{pid}', str(RUN)).replace('projects/{pid}/config.json', str(runtime_config)) for arg in argv]\nargv[0] = sys.executable\nsubprocess.run(argv, cwd=ROOT, check=True)"))
    cells.append(nb.v4.new_markdown_cell('## Đọc kết quả\nHistory có train/validation metric và seconds; run.json ghi split hashes, parameters, thiết bị và peak VRAM. Score chỉ có ý nghĩa với manifests đã chạy. Với generation/SSL, objective loss là diagnostic; cần downstream/generative evaluator riêng.'))
    cells.append(nb.v4.new_code_cell("history_path = RUN/'history.json'\nif history_path.exists():\n    history = json.loads(history_path.read_text())\n    for row in history: print(row)\nelse:\n    for path in RUN.glob('*metrics.json'): print(path.read_text())"))
    if pid == 'cv-flow':
        cells.append(nb.v4.new_markdown_cell('## Visualize correspondence và error\nGT/prediction đều là image-pixel flow (u,v). So flow color và EPE, đặc biệt motion boundary/occlusion.'))
        cells.append(nb.v4.new_code_cell("import numpy as np, torch\nimport matplotlib.pyplot as plt\nfrom torchvision.utils import flow_to_image\nfrom olympic.data import array\nrow = records(DATA/'valid.jsonl')[0]\nindex = json.loads((RUN/'validation_predictions.json').read_text())\nrecord = next(r for r in index if r['id']==str(row['id']))\npred = torch.from_numpy(np.load(RUN/record['array'])).float()\ngt = array(row['y'], DATA).float()\nvalid = torch.isfinite(gt).all(0) & (gt.abs()<1e8).all(0)\ngt = torch.nan_to_num(gt).masked_fill(~valid[None], 0)\nif 'valid' in row: valid &= array(row['valid'], DATA).bool()\nepe = (pred-gt).square().sum(0).sqrt()\nfig, axes = plt.subplots(1, 3, figsize=(15, 4))\naxes[0].imshow(flow_to_image(gt).permute(1,2,0)); axes[0].set_title('GT flow')\naxes[1].imshow(flow_to_image(pred).permute(1,2,0)); axes[1].set_title('Predicted flow')\naxes[2].imshow(epe.masked_fill(~valid, float('nan'))); axes[2].set_title('EPE / original pixels')\nplt.show()\nprint('Zero-flow EPE:', gt.square().sum(0).sqrt()[valid].mean().item())\nprint('Model EPE:', epe[valid].mean().item())"))
    cells.append(nb.v4.new_markdown_cell(body[body.index('## Ablation'):]))
    book = nb.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'}})
    # Stable cell IDs keep deterministic builds independent of nbformat randomness.
    for i, cell in enumerate(book.cells): cell['id'] = hashlib.sha256(f'{pid}:{i}'.encode()).hexdigest()[:12]
    return nb.writes(book)


def main():
    catalog = json.loads((ROOT/'content/catalog.json').read_text())
    for track in ('cvv2','nlpv2'): catalog += json.loads((ROOT/f'content/{track}/catalogue.json').read_text())
    projects = []
    for pid, title, task, schema, progression, mechanism, metric, benchmark, ablation in SPECS:
        related = [dict(item, path=item.get('path',f'content/{item["track"]}/{item["slug"]}.md')) for item in catalog if project_for(item['track'], item['number']) == pid]
        directory = ROOT/'projects'/pid; directory.mkdir(parents=True, exist_ok=True)
        cfg = dict(task=task, classes=2, channels=3, width=32, batch_size=8, epochs=30, patience=6,
                   lr=.001, weight_decay=.01, seed=42, max_length=256, cpu_threads=2,
                   select_metric=metric, maximize=metric not in ('loss','cer','mae','epe','perplexity'))
        cfg.update(OVERRIDES.get(pid, {}))
        (directory/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
        variants = {}
        if pid == 'cv-classification':
            variants['digits'] = dict(classes=10, width=16, batch_size=64, epochs=20)
            variants['resnet18'] = dict(backbone='resnet18')
        if pid == 'nlp-classification':
            variants.update({name:dict(variant=name, width=128, layers=2) for name in ('bilstm','lstm','transformer')})
        if pid == 'cv-ssl': variants.update({name:dict(variant=name) for name in ('simclr','byol','vicreg')})
        if pid == 'cv-keypoint': variants.update({name:dict(variant=name) for name in ('coordinate','heatmap')})
        if pid == 'cv-ocr': variants['attention'] = dict(task='image_seq2seq')
        if pid == 'cv-restoration': variants['sr-x4'] = dict(scale=4)
        if pid == 'nlp-retrieval': variants['late'] = dict(variant='late')
        if pid == 'cv-domain': variants['source-only'] = dict(domain_weight=0.)
        if pid == 'cv-noisy-labels': variants['ce'] = dict(keep_fraction=1.)
        for name, update in variants.items():
            (directory/f'{name}.json').write_text(json.dumps(dict(cfg, **update), indent=2)+'\n')
        example = dict(id='sample-0001', **schema)
        related_links = '\n'.join(f'- [{i["id"]}: {i["title"]}](../../{i["path"]})' for i in related)
        cmd = '\n'.join(commands(pid, task))
        body = f'''# {title}

## Mục tiêu và phạm vi

Project luyện một pipeline hoàn chỉnh trên **dữ liệu thật do bạn chuẩn bị**, từ manifest tới model/algorithm, đánh giá và prediction. Baseline được đặt tên theo cơ chế thực sự có code; các paper trong chương liên quan là tuyến nâng cấp cần nghiên cứu, không được mặc định là đã tái hiện trong baseline này.

## Lịch sử và động cơ

{progression}.

Mỗi bước giải một giới hạn: trước khi chọn phương pháp sau, xác định lỗi của phương pháp trước trên validation. Đọc chương liên quan bên dưới để xem phương trình, giả định, hình paper và phần mini-lab riêng của cơ chế đó. Giữ cả baseline đơn giản làm đối chứng.

## Pipeline, tensor và supervision

{mechanism}

Implementation cần đọc: [data.py](../../olympic/data.py), [vision.py](../../olympic/vision.py), [nlp.py](../../olympic/nlp.py), [tasks.py](../../olympic/tasks.py), [engine.py](../../olympic/engine.py), [inference.py](../../olympic/inference.py). Tìm theo task `{task}` trong make_model và step để theo đường forward/target/loss/decoder, rồi đọc nhánh predict độc lập không cần test labels.

## Dataset và hợp đồng dữ liệu

Nguồn luyện phù hợp: **{benchmark}**. Dùng split chính thức hoặc tách patient/video/document/identity theo task. Dataset lớn cần tải trước và kiểm tra điều kiện sử dụng của nguồn; project không tự tải dữ liệu hoặc checkpoint khi import/train.

Mỗi dòng JSONL là một mẫu:

```json
{json.dumps(example, ensure_ascii=False)}
```

Paths tương đối được giải từ thư mục manifest; `.npy` giữ nguyên thứ tự trục ghi trong schema. RGB images thành CHW float [0,1]. Dense targets và input cùng geometry; flow/disparity giữ units pixel. Nếu các ảnh khác kích thước, dùng batch_size=1 hoặc chuẩn bị resize/crop/buckets có target transform đúng. Text dùng whitespace words; spans/heads/tags phải giữ indexing này. Train-only vocabulary được lưu cùng checkpoint.

File train/valid cần supervision của task. Test bỏ target labels, giữ input cần thiết như given entities, question/candidates hoặc first mask hợp lệ. Với few-shot, support manifest giữ nhãn và test/query bỏ nhãn. Split checker từ chối ID hoặc group trùng nếu field group có mặt.

## Chạy

Từ repository root sau khi cài [requirements-projects.txt](../../requirements-projects.txt):

```bash
{cmd}
```

Mở [practice.ipynb](practice.ipynb) để chạy lần lượt các bước và sửa paths. Config nằm trong [config.json](config.json). Một GPU tự được chọn khi có CUDA; CPU phù hợp kiểm tra nhỏ. Không có cam kết runtime 5 giờ trên dataset/GPU chưa đo.

Configs ablation đã có: {', '.join(variants) or 'đổi từng tham số trong config.json và lưu thành file mới'}. Chạy cùng train/validation manifests và khác output directory để giữ kết quả đối chứng.

## Loss, đánh giá và artifacts

Runner chọn checkpoint bằng **{metric}** trên validation. Loss và decoder được triển khai theo nhánh task, không suy metric từ training loss. Dataset/evaluator cụ thể có thể yêu cầu adaptation: AP nội bộ không hỗ trợ COCO crowd/area/maxDets; QA word-span exact chưa phải SQuAD EM/F1; coreference dùng pair-F1; relation baseline dùng given entities; generation/SSL loss chỉ là diagnostic. Khi nộp bài, dùng official evaluator và output schema của BTC.

Training lưu best.pt, last.pt, vocabulary, history, split hashes và runtime/VRAM. Resume kiểm tra config/vocabulary/data. Inference xuất mỗi record theo ID gốc; dense outputs là `.npy` với JSON index. JSON index là interchange format để viết formatter theo đề, không được coi là submission universal. Không có score benchmark điền sẵn.

## Ablation trong 5 giờ

{ablation}

0–30 phút: inspect schema/metric, overlay và overfit tiny subset. 30–90 phút: baseline thật và frozen validation predictions. 90–210 phút: 2–3 thay đổi có hypothesis riêng, ghi seconds và VRAM. 210–270 phút: train cấu hình tốt và kiểm inference từ checkpoint mới load. 270–300 phút: chạy formatter/evaluator, kiểm IDs, shape và giữ baseline fallback. Điều chỉnh theo thời gian đo thật.

## Debug và bài tập

1. Tự viết input/target/logit shape của một mẫu và một batch; xác định label IDs, mask và units.
2. Làm model overfit một nhóm nhỏ, xem prediction trực tiếp thay vì chỉ xem scalar loss.
3. Chọn một lỗi validation có tính hệ thống; đề xuất đúng một thay đổi và một đối chứng.
4. Chạy inference khi đã xóa toàn bộ test targets; kiểm tra output count/order.
5. Tái hiện baseline độc lập trước khi thêm cơ chế paper. Ghi rõ phần nào đã implement, phần nào đang là extension và nguồn supervision nào được phép.

## Chương và nguồn gốc liên quan

{related_links or 'Project bổ sung cho các khoảng trống trong bộ ôn; đọc implementation và tests trước khi mở rộng.'}
'''
        if pid == 'cv-flow':
            body = body.replace('## Dataset và hợp đồng dữ liệu', '''## Theo đường đi của thông tin

Horn–Schunck dùng giả thiết brightness constancy và smoothness. Tuyến deep learning học feature bền vững hơn brightness, nhưng vẫn phải tìm correspondence. Shared weights làm hai ảnh được biểu diễn trong cùng feature space; hai encoders độc lập có thể tạo hệ tọa độ feature không thống nhất.

Với images B×2×3×H×W, encoder tạo a,b dạng B×C×h×w. Cost volume lưu dot product giữa a(p) và b(p+δ), với δ trong [-r,r]². Output có (2r+1)² channels; channel biểu diễn displacement candidate, không phải semantic class. Tăng r tăng memory/compute theo bình phương. RAFT dùng all-pairs correlation và cách truy vấn/refine khác; baseline của project chỉ dùng local window.

`warp(b, flow)` lấy feature frame 2 tại p+flow(p), căn nó về frame 1. Flow ở đây đang tính bằng feature pixels. Update network nhìn feature frame 1, volume đã warp và current flow để dự đoán residual displacement. Cuối cùng bilinear upsample và nhân từng thành phần bằng W/w, H/h. Chỉ resize tensor mà không đổi vector magnitude sẽ làm prediction sai units.

Loss training là tổng weighted L1 qua intermediate predictions, chỉ trên valid pixels. Metric EPE lấy norm Euclidean của (u_pred-u_gt,v_pred-v_gt), cộng qua toàn bộ valid pixels rồi chia số pixels, không trung bình loss batch để giả làm EPE. Occluded/invalid pixels cần đúng dataset mask; self-supervised photometric loss là một extension có giả định khác supervised flow GT.

Có adapter FlyingChairs official split và Sintel scene split trong `scripts/prepare_project_data.py`. Notebook vẽ GT/predicted flow bằng `flow_to_image`, EPE map và zero-flow baseline. Khi motion vượt search radius hoặc vùng texture lặp, xem correlation peaks và coarse scale trước khi tăng depth.

## Dataset và hợp đồng dữ liệu''')
        (directory/'README.md').write_text(body)
        if pid == 'cv-ssl':
            body += '''
## Đánh giá downstream bằng linear probe

Encoder đã học được freeze; LogisticRegression fit trên labeled training features rồi chấm labeled validation. Bước này phân biệt representation hữu ích với objective SSL giảm đơn thuần:

```bash
python -m olympic.run linear-probe --checkpoint runs/cv-ssl/best.pt --train data/cv-ssl/labeled_train.jsonl --valid data/cv-ssl/labeled_valid.jsonl --test data/cv-ssl/labeled_test.jsonl --output runs/cv-ssl/probe
```

Các manifests probe có schema ảnh/classification; test không cần labels. So với encoder random và supervised baseline cùng tổng ngân sách.
'''
            (directory/'README.md').write_text(body)
        (directory/'practice.ipynb').write_text(notebook(pid, title, body, cfg, task))
        projects.append({'id':pid,'title':title,'task':task,'metric':metric,'chapters':[i['id'] for i in related],
                         'implementation_scope':mechanism,'benchmark':benchmark,'config':f'projects/{pid}/config.json'})
    (ROOT/'projects/catalogue.json').write_text(json.dumps(projects, ensure_ascii=False, indent=2)+'\n')
    mapping = {chapter: p['id'] for p in projects for chapter in p['chapters']}
    if set(mapping) != {i['id'] for i in catalog}: raise ValueError('Some retained chapters lack a practice project')
    for item in catalog:
        path = ROOT/item.get('path', f'content/{item["track"]}/{item["slug"]}.md')
        source = re.sub(r'\n<!-- PROJECT_START -->.*?<!-- PROJECT_END -->\n?', '', path.read_text(), flags=re.S)
        pid = mapping[item['id']]
        source += f'\n<!-- PROJECT_START -->\n## Project thực hành trên dữ liệu thật\n\nĐọc [project {pid}](../../projects/{pid}/README.md) và chạy [notebook từng bước](../../projects/{pid}/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.\n<!-- PROJECT_END -->\n'
        path.write_text(source)
    overview = '# Olympic AI — projects thực hành\n\n'+f'{len(projects)} project theo task contract, nối {len(catalog)} chương giữ lại. Một project có thể phục vụ nhiều chương; scope implementation được ghi riêng để phân biệt baseline và paper reproduction.\n\n'
    overview += '| Project | Task | Metric | Số chương |\n|---|---|---|---:|\n'
    overview += '\n'.join(f'| [{p["title"]}]({p["id"]}/README.md) | {p["task"]} | {p["metric"]} | {len(p["chapters"])} |' for p in projects)
    overview += '\n\n[Manifest guide](DATA.md) · [Implementation coverage](COVERAGE.md) · [Selection audit](../research/olympic/selection.md)\n'
    (ROOT/'projects/README.md').write_text(overview)
    coverage = '# Coverage và giới hạn\n\nĐây là bảng scope có thể audit, không phải danh sách các paper đã reproduction. Các baselines train/evaluate/predict trên manifests thật; tests sinh dữ liệu chỉ xác nhận contract/gradient/decoder.\n\n'
    for p in projects:
        coverage += f'## {p["id"]}\n\n{p["implementation_scope"]}\n\nChương: '+', '.join(p['chapters'])+'\n\n'
    (ROOT/'projects/COVERAGE.md').write_text(coverage)
    # The project reader is standalone; source links point to main, downloads are exact repo files.
    dest = ROOT/'docs/projects'; dest.mkdir(parents=True, exist_ok=True)
    copy_navigation_assets(ROOT)
    def render(source, depth, target):
        content = markdown.markdown(source, extensions=['tables','fenced_code','toc'])
        content = re.sub(r'href="([^"#]+)"', lambda m: 'href="'+project_link(m.group(1), target)+'"', content)
        prefix = '../'*depth
        return f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Olympic AI practice</title><link rel="stylesheet" href="{prefix}assets/style.css"><link rel="stylesheet" href="{prefix}assets/section-navigation.css?v=vision-workshops-1"></head><body><div class="standalone-section-bar">{section_navigation(prefix)}</div><main style="max-width:1000px;margin:auto;padding:24px"><p><a href="{prefix}index.html">Sổ tay</a> · <a href="{prefix}projects/index.html">Projects</a></p>{content}</main></body></html>'
    def project_link(url, target):
        if re.match(r'^[a-z]+:', url): return url
        if target is None:
            if url.endswith('/README.md'): return url.replace('/README.md','.html')
            if url in ('DATA.md','COVERAGE.md'): return url.replace('.md','.html')
            resolved = (ROOT/'projects'/url).resolve().relative_to(ROOT)
        else:
            if url == 'config.json' or url == 'practice.ipynb':
                return f'https://github.com/nmquan22/ArchitectureReviewOlyAI2026/blob/main/projects/{target}/{url}'
            resolved = (ROOT/'projects'/target/url).resolve().relative_to(ROOT)
        return 'https://github.com/nmquan22/ArchitectureReviewOlyAI2026/blob/main/'+str(resolved)
    (dest/'index.html').write_text(render(overview, 1, None))
    for p in projects: (dest/f'{p["id"]}.html').write_text(render((ROOT/f'projects/{p["id"]}/README.md').read_text(), 1, p['id']))
    for name in ('DATA','COVERAGE'): (dest/f'{name}.html').write_text(render((ROOT/f'projects/{name}.md').read_text(), 1, None))
    print(f'Built {len(projects)} practice projects for {len(catalog)} retained chapters')


if __name__ == '__main__': main()
