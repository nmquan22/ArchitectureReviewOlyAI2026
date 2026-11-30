# Image retrieval: từ classifier tới embedding phân biệt

> VISION-07 · Retrieval · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Cho query và gallery, cần xếp ảnh cùng identity hoặc cùng loại lên đầu. Output là embedding [B,D], không phải nhãn cố định. Chia train/val theo identity nếu đề kiểm tra identity mới; nếu chia ảnh ngẫu nhiên cùng identity thì đang đo bài khác.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Classifier closed-set | Không có output neuron cho identity chưa thấy. | Dùng feature làm embedding và so similarity. |
| 2 | Embedding + triplet | Nhiều triplet quá dễ; ít positive trong batch. | Thiết kế batch P identities × K images và hard negatives. |
| 3 | Contrastive / supervised contrastive | Negatives sai nhãn hoặc cùng nghĩa bị đẩy xa. | Kiểm tra identity, augment và mining trước khi tăng model. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Image retrieval: từ classifier tới embedding phân biệt](../../docs/assets/diagrams/vision-07.svg)

Backbone → global pooling → projection D → L2 normalize. Cosine similarity bằng tích vô hướng khi vector đơn vị. TripletLoss ép d(anchor,positive)+margin < d(anchor,negative). Nếu mọi positive khác viewpoint quá mạnh còn negative chỉ khác nền, network học shortcut. Batch-hard mining chọn positive xa và negative gần trong batch; cần xử lý identity chỉ xuất hiện một lần. Projection dùng cho loss có thể khác feature được dùng khi retrieval, nên kiểm chứng cả hai.

## 4. Loss, decoding và metric

Loss triplet hoặc InfoNCE; metric Recall@K và mAP retrieval. Không nhầm mAP retrieval với COCO mAP detection: đối tượng xếp hạng và điều kiện match khác nhau. Exclude query tự nó khỏi gallery và kiểm tra ảnh trùng.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/07-metric-learning.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
import torch.nn.functional as F
project = nn.Linear(16,8)
a = F.normalize(project(torch.randn(3,16)),dim=-1)
p = F.normalize(project(torch.randn(3,16)),dim=-1)
n = F.normalize(project(torch.randn(3,16)),dim=-1)
loss = nn.TripletMarginLoss(margin=.3)(a,p,n)
loss.backward()
rank = (a @ p.T).argsort(descending=True,dim=-1)
assert rank.shape == (3,3)
print(rank.tolist(),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu classifier embedding không projection, so cosine; rồi fine-tune scratch với batch có positive thật. Thử D=128/256 và margin nhỏ. Lưu gallery feature để thay khoảng cách, normalization mà không chạy backbone lại.

## 7. Chẩn đoán failure mode

Embedding collapse: xem std từng chiều và cosine giữa các ảnh khác identity. Loss0 từ sớm có thể do triplet quá dễ. Recall cao giả: query trùng ảnh gallery hoặc filename rò identity.

## 8. Tự kiểm tra trước khi chuyển bài

Nếu chỉ có một ảnh mỗi identity trong batch thì loss nào còn dùng được? Retrieval khác classification ra sao khi identity mới xuất hiện?

## 9. Nguồn gốc và tài liệu chính thức

- [SimCLR](https://arxiv.org/abs/2002.05709) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [TripletMarginLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.TripletMarginLoss.html) — API và ý nghĩa margin.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-fewshot](../../projects/cv-fewshot/README.md) và chạy [notebook từng bước](../../projects/cv-fewshot/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
