# Bản đồ task → target → head → loss → metric

## Vision: phân biệt object, pixel và instance

![So sánh semantic và instance](../../docs/assets/segmentation-taxonomy.svg)

| Task | Target chính | Head/output | Loss baseline | Metric thường gặp |
| --- | --- | --- | --- | --- |
| Single-label image classification | Long[B] | [B,C] logits | CE | Accuracy, macro-F1 |
| Multi-label classification | Float[B,C] multi-hot | [B,C] independent logits | BCEWithLogits | Micro/macro-F1, AP |
| Single-object localization | Class[B], box[B,4] | Class + bbox heads | CE + L1/GIoU | Accuracy + IoU |
| Object detection | Ni boxes + labels mỗi ảnh | Variable box set | Detector loss | COCO AP/AP50/AP75 |
| Binary semantic | Float[B,1,H,W] | 1 logit/pixel | BCE + Dice | Dice/IoU |
| Multiclass semantic | Long[B,H,W] | C logits/pixel | CE | mIoU |
| Instance segmentation | Ni binary masks/ảnh | Mask/object + class | Mask + class + box/set | Mask AP/PQ theo đề |
| Panoptic | Class và instance ID/pixel | Things + stuff partition | Set/pixel loss | PQ |
| Keypoint | K points + visibility | K heatmaps/coords | Masked MSE/distribution loss | PCK/OKS |
| OCR recognition CTC | Character sequence + lengths | [T,B,V] log-probs | CTC | CER/exact/WER |
| Video action | Class/clip | Temporal encoder + class | CE/BCE | Video accuracy/mAP |
| Image restoration | Aligned clean/HR tensor | Image-valued output | L1/MSE | PSNR/SSIM |

Semantic masks dùng cùng một class ID cho hai vật cùng loại; instance masks giữ danh tính riêng. Connected components chỉ khôi phục instance khi giả định connectivity phù hợp. U-Net là kiến trúc, semantic/instance là bài toán và cách gán target; có thể dùng U-Net để dự đoán boundary/distance/embedding cho instance.

## NLP: “encoder gắn head” có nhiều mức cấu trúc

| Đơn vị dự đoán | Representation | Output | Loss | Điểm dễ sai |
| --- | --- | --- | --- | --- |
| Sentence single-label | CLS/masked pooling | [B,C] | CE | Nhầm multi-label |
| Sentence multi-label | Pooled hidden | [B,C] | BCE | Threshold và nhãn hiếm |
| Continuous score | Target/document pooled | [B,K] | MSE/Huber | Broadcast và output scale |
| Flat NER | Hidden từng token | [B,L,T] | CE/CRF NLL | Subword alignment và entity F1 |
| Nested NER | Span endpoints/interior | [B,M,T] | CE/BCE | Candidate pruning recall |
| Relation | Ordered span pair | [B,M,M,R] | CE/BCE | Direction, NONE imbalance |
| Extractive QA | Context token states | Start/end[B,L] | Two CE | Offsets, window, no-answer |
| Candidate QA | Question + entities | [B,M] scores | CE/BCE | Variable candidate mask |
| DimASR | Given aspect + context | [B,2] VA | MSE | Target conditioning |
| DimASTE | Aspect–opinion pair | Link + VA | Extraction + existence + masked MSE | End-to-end cF1 |
| DimASQP | Pair + category | Category + VA + existence | Multi-task | Valid ontology, NULL, format |
| Retrieval | Query/doc pooled | Embedding or pair score | Contrastive/ranking | False negatives, Recall@K |
| Conditional generation | Decoder hidden | [B,T,V] | Token CE | Shift/masks/EOS |

Shape B là batch, L là token length, M là candidate count, T trong tagging là số tags; T trong generation/OCR thường là sequence length, nên đọc ngữ cảnh thay vì dùng cùng tên biến máy móc.

## Mask không chỉ có một nghĩa

| Mask | Ý nghĩa | Điều không tự làm |
| --- | --- | --- |
| HF attention_mask=1 | Token được dùng làm context | Không tự loại token khỏi task loss |
| PyTorch key_padding_mask=True | Key bị bỏ qua | Không tự loại query output khỏi pooling |
| labels=-100 trong CE | Không tính supervised loss | Token input vẫn có thể là context |
| Causal mask | Không nhìn token tương lai | Không phải padding mask |
| CRF sequence mask | Độ dài chain hợp lệ liên tục | Không xử lý holes từ BPE tự động |
| Candidate mask | Loại candidate không tồn tại | Không tạo candidate gold bị bỏ sót |
| Visibility mask | Chỉ supervise point hợp lệ | Không tự sửa coordinates |

## Những sửa sai lịch sử và khái niệm cần nhớ

- R-CNN gốc dùng proposals như selective search; RPN thuộc Faster R-CNN. Fast R-CNN chia sẻ CNN toàn ảnh trước khi RPN ra đời.
- Anchor-free không có nghĩa không cần assignment; GIoU hữu ích cho cả anchor-based và anchor-free.
- FPN là neck đa scale, không đồng nghĩa một CNN backbone hay một detection head.
- CRF học transitions không tự bảo đảm BIO hợp lệ nếu không hard-constrain decoder.
- Beam search tối ưu score của model trong phạm vi tìm kiếm; beam lớn không đảm bảo metric tốt hơn.
- Kiến trúc BERT/T5 gọi bằng config vẫn là random model. Dùng thư viện khác với dùng pretrained weights.
