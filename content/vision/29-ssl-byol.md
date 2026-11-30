# Self-supervised learning: SimCLR → BYOL và EMA teacher

> VISION-29 · Learning strategy · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Có nhiều ảnh chưa nhãn và ít ảnh có nhãn. Chỉ dùng dữ liệu đề cho phép; train SSL từ đầu khác tải checkpoint. Mục tiêu học feature giữ thông tin hữu ích qua hai augment views; view phải giữ semantics cần cho downstream.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Supervised ít nhãn | Encoder không tận dụng ảnh chưa nhãn. | Self-supervised pretext task trên train images. |
| 2 | SimCLR | Cần negatives/batch đủ tốt; có false negatives. | BYOL dùng online predictor và target EMA không explicit negatives. |
| 3 | BYOL | Aug sai phá tổn thương; pretrain chiếm budget. | So downstream theo tổng thời gian, không chỉ SSL loss. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Self-supervised learning: SimCLR → BYOL và EMA teacher](../../docs/assets/diagrams/vision-29.svg)

Online encoder+projector+predictor qθ; target encoder+projector zξ. Hai view v1,v2 của cùng ảnh: online dự đoán target view kia, stop-gradient target; ξ←τξ+(1−τ)θ sau optimizer. Đổi chiều và trung bình loss thường dùng. Target không có predictor; không backprop target. Đo feature variance để phát hiện collapse. EMA parameters cần kèm chính sách buffers/BN, không bỏ qua running stats. Demo dưới ở mức feature/projection để thấy gradient và EMA, không full image BYOL.

## 4. Loss, decoding và metric

Loss normalized cosine/MSE giữa online prediction và detached target projection. SSL loss thấp không bảo đảm representation tốt; linear probe và fine-tune downstream mới có ý nghĩa. Với ảnh y khoa, random crop quá mạnh có thể biến cặp views thành lesion vs non-lesion.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/29-ssl-byol.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import copy, torch
from torch import nn
import torch.nn.functional as F
online=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,8))
target=copy.deepcopy(online).requires_grad_(False)
predictor=nn.Linear(8,8); opt=torch.optim.AdamW(
    list(online.parameters())+list(predictor.parameters()),lr=1e-3)
x=torch.randn(4,16); v1=x+.1*torch.randn_like(x); v2=x+.1*torch.randn_like(x)
q=F.normalize(predictor(online(v1)),dim=-1)
with torch.no_grad(): t=F.normalize(target(v2),dim=-1)
loss=2-2*(q*t).sum(-1).mean(); loss.backward(); opt.step()
with torch.no_grad():
    for p,t in zip(online.parameters(),target.parameters()): t.mul_(.99).add_(p,alpha=.01)
assert all(p.grad is None for p in target.parameters())
print(float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Giữ một supervised scratch baseline. Dành phần hữu hạn cho SSL, ví dụ20–30% tổng budget như kế hoạch thử, rồi so downstream cùng tổng thời gian. Ablation tách pretrain aug và student aug; không tăng cả hai một lúc.

## 7. Chẩn đoán failure mode

BYOL mạnh hơn nhưng score giảm: kiểm tra augment làm mất bệnh lý, fine-tune LR, pretrain chiếm epoch supervised và fold leakage. Không coi “medical-safe” là nhãn bảo đảm khi chưa xem ảnh biến đổi.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao không cho gradient qua target? Nếu SSL loss gần0 thì cần kiểm tra gì trước khi mừng?

## 9. Nguồn gốc và tài liệu chính thức

- [BYOL](https://arxiv.org/abs/2006.07733) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [SimCLR](https://arxiv.org/abs/2002.05709) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ssl](../../projects/cv-ssl/README.md) và chạy [notebook từng bước](../../projects/cv-ssl/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
