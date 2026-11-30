# Tracking như duy trì object queries theo thời gian

> CVV2 · 032/100 · Motion and temporal reasoning

## Vấn đề nghiên cứu

Detection mỗi frame rồi ghép hậu xử lý tách identity khỏi visual inference. Một track cần mang memory về vật qua frames thay vì được tạo lại độc lập.

## Vì sao phương pháp tiếp theo xuất hiện?

DETR tạo object queries trong một ảnh. TrackFormer truyền các output embeddings của tracked objects sang frame tiếp theo làm track queries, đồng thời có object queries để phát hiện vật mới. Tracking trở thành autoregressive set prediction theo thời gian.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

CNN/encoder xử lý frame hiện tại; transformer decoder nhận persistent track queries + learnable object queries. Track query cross-attend features mới để cập nhật box và identity tương ứng. Bipartite matching khi train phải tôn trọng known track identities; inference có logic khởi tạo/xóa/re-identification. Query vector là state, không phải ID số học nhét vào classifier.

```math
Q_t^{track}=H_{t-1}^{active},\quad H_t=\operatorname{Decoder}([Q_t^{track};Q^{object}],F_t)
```

Loss classification + box L1/GIoU của set prediction, train qua cặp frames với giả lập thiếu track để tăng robustness. Query drift, occlusion dài và scene cuts vẫn cần lifecycle. Streaming memory không đồng nghĩa full-video attention. Đánh giá HOTA, IDF1, inference speed theo số queries và crowded scenes.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Tracking như duy trì object queries theo thời gian](../../docs/assets/papers-v2/cvv2-032.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2101.02702#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo các track queries chuyển từ frame trước sang frame sau và object queries cố định. Xem decoder phân biệt query carry-over với detections mới như thế nào.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab dùng nn.TransformerDecoder nối persistent và new queries; kiểm tra gradient quay về query state nếu không detach.

Chạy: `python examples/cvv2/032-trackformer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(32,4,64,batch_first=True,dropout=0),1)
track=torch.randn(1,3,32,requires_grad=True);new=nn.Parameter(torch.randn(1,5,32));mem=torch.randn(1,16,32)
h=dec(torch.cat([track,new],1),mem);box=nn.Linear(32,4)(h).sigmoid()
box.sum().backward();assert track.grad is not None
print('track/new outputs:',tuple(box[:,:3].shape),tuple(box[:,3:].shape))
```

## Câu hỏi và ablation cần tự trả lời

So query propagation với dùng box Kalman sau cùng detector. Detach state mỗi frame có tác dụng gì lên training graph? Tạo occlusion dài để xem confidence/lifecycle tác động identity.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2101.02702)
- [PDF gốc](https://arxiv.org/pdf/2101.02702)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-tracking](../../projects/cv-tracking/README.md) và chạy [notebook từng bước](../../projects/cv-tracking/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
