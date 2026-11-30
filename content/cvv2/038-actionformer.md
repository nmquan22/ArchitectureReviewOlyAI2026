# Temporal action localization bằng multiscale segment prediction

> CVV2 · 038/100 · Motion and temporal reasoning

## Vấn đề nghiên cứu

Temporal action localization phải tìm khoảng bắt đầu/kết thúc và class trong video dài, không chỉ phân loại một clip đã crop đúng action.

## Vì sao phương pháp tiếp theo xuất hiện?

Proposal generation rồi classify làm nhiều stages. ActionFormer dùng feature pyramid theo thời gian với local self-attention và point-based heads: tại mỗi time step dự đoán class cùng khoảng cách tới hai biên. Cấu trúc này giống dense detection trên trục thời gian nhưng không có spatial box.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Input thường là pre-extracted clip features, không raw video end-to-end. Temporal pyramid xử lý actions nhiều duration. Classification head dùng sigmoid focal; regression head ước lượng distances to boundaries và IoU-based objective cho segment. Center sampling và scale assignment chọn positive points; NMS/Soft-NMS lọc segments khi inference.

```math
\hat s_t=t-\hat d_t^L,\quad \hat e_t=t+\hat d_t^R,\quad \operatorname{tIoU}=|A\cap B|/|A\cup B|
```

Pre-extracted feature backbone và sampling rate là một phần quan trọng benchmark. tIoU cao nhạy với boundary nên average mAP theo nhiều thresholds cần thiết. Action có boundaries mơ hồ, duration skew và background dài làm calibration khó. Lab chỉ triển khai decoding/IoU của temporal segments.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Temporal action localization bằng multiscale segment prediction](../../docs/assets/papers-v2/cvv2-038.webp)

*Hình gốc · Fig. 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2202.07925#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc temporal pyramid và hai prediction heads. Trục ngang là thời gian của extracted features; mỗi level có receptive field/duration range khác nhau.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab regression khoảng cách dương ra segment và tính tIoU, kiểm tra khác biệt interval [start,end] với điểm frame rời rạc.

Chạy: `python examples/cvv2/038-actionformer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
t=torch.tensor([3.,7.]);dist=F.softplus(torch.tensor([[1.,2.],[3.,1.]]))
pred=torch.stack([t-dist[:,0],t+dist[:,1]],-1);gt=torch.tensor([[1.,5.],[4.,9.]])
inter=(torch.minimum(pred[:,1],gt[:,1])-torch.maximum(pred[:,0],gt[:,0])).clamp_min(0)
union=(pred[:,1]-pred[:,0])+(gt[:,1]-gt[:,0])-inter
iou=inter/union
assert ((iou>=0)&(iou<=1)).all()
print('segments / tIoU:',pred.tolist(),iou.tolist())
```

## Câu hỏi và ablation cần tự trả lời

So same features với proposal baseline; báo mAP theo duration và boundary tolerance. Thay stride input features ảnh hưởng độ chính xác biên tối đa ra sao?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2202.07925)
- [PDF gốc](https://arxiv.org/pdf/2202.07925)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-video](../../projects/cv-video/README.md) và chạy [notebook từng bước](../../projects/cv-video/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
