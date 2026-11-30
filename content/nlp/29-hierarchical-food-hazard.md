# Hierarchical và multi-task classification: food–hazard như ví dụ

> NLP-29 · Task heads · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Một văn bản có thể được gán hazard-category, product-category, hazard và product cụ thể; hierarchy và nhãn thiếu phụ thuộc dataset. SemEval2025 Task9 food hazard là ví dụ cần đọc rõ subtasks và scoring, không gộp mọi nhãn thành một softmax nếu cấu trúc khác.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Một classifier mỗi labeltype | Không chia sẻ signal, tốn encoder lặp. | Shared encoder + nhiều heads. |
| 2 | Multi-task heads độc lập | Child prediction có thể mâu thuẫn parent. | Hierarchical consistency hoặc decode valid parent-child. |
| 3 | Loss nhiều task | Task dễ/nhiều nhãn chi phối representation. | Normalize losses, mask missing labels, tune task weights. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

Shared sentence representation đưa tới các task heads riêng. Mapping child→parent phải xác định từ ontology hoặc train data được phép. Có thể cộng probability các child để ra parent; parent head trực tiếp cung cấp supervision bổ sung. Hard routing qua parent có thể chặn child đúng nếu parent bị đoán sai.

Product và hazard là hai trục label khác nhau, không phải tự nhiên là parent/child của nhau. Hierarchy hợp lý nằm giữa product cụ thể và product-category, hoặc hazard cụ thể và hazard-category, khi ontology xác nhận điều đó. Code dùng hierarchy đồ chơi để minh họa decode, chưa phải đầy đủ scorer Food Hazard.

## 4. Loss, decoding và metric

CE cho mỗi head exclusive, BCE nếu schema thật là multi-hot. Nhãn thiếu dùng mask, không tự biến thành class NONE. Báo macro-F1 từng task và metric chính của organizer. Loss của head nhiều classes có thể khác scale, nên cần kiểm tra gradient và loss weights.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/29-hierarchical-food-hazard.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
feat=torch.randn(4,32)
parent=nn.Linear(32,2)(feat); child=nn.Linear(32,4)(feat)
child_to_parent=torch.tensor([0,0,1,1])
yc=torch.tensor([0,1,2,3]); yp=child_to_parent[yc]
loss=nn.functional.cross_entropy(parent,yp)+nn.functional.cross_entropy(child,yc)
# Valid hierarchy decoding: score parent and child jointly.
joint=child.log_softmax(-1)+parent.log_softmax(-1)[:,child_to_parent]
choice=joint.argmax(-1); loss.backward()
assert choice.shape==(4,)
print('child',choice.tolist(),'parent',child_to_parent[choice].tolist())
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Chạy TF-IDF cho từng task để hiểu signal, sau đó thử shared encoder nhỏ. Ablation independent vs shared, flat vs hierarchy tách riêng. Oversampling lớp hiếm không được làm thay đổi phân phối validation. Xem parent đúng/child sai để biết thiếu lexical detail hay ngữ cảnh.

## 7. Chẩn đoán failure mode

Metric kết hợp kém dù một head tốt: xem task weights và imbalance. Output ID hoặc label-string mapping sai có thể làm scorer mất điểm hoàn toàn. Chỉ dùng ontology/catalogue mà đề cho phép; đừng suy nhãn test từ nguồn ngoài không hợp lệ.

## 8. Tự kiểm tra trước khi chuyển bài

Hierarchy khác multi-task ở đâu? Hardroute theo parent có thể làm child recall giảm như thế nào?

## 9. Nguồn gốc và tài liệu chính thức

- [Food hazard task](https://food-hazard-detection-semeval-2025.github.io/) — Đọc subtasks, schema và scorer chính thức trước triển khai.
- [Transformers: BERT API](https://huggingface.co/docs/transformers/model_doc/bert) — BertConfig và model(config) khởi tạo ngẫu nhiên, không tải checkpoint.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
