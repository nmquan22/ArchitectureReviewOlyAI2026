# Video object segmentation với multi-store memory

> CVV2 · 035/100 · Motion and temporal reasoning

## Vấn đề nghiên cứu

Video object segmentation nhận mask ban đầu và cần theo dõi đúng object qua hàng nghìn frames. Lưu mọi feature map làm memory phình; chỉ giữ frame gần nhất dễ quên appearance lúc vật quay lại.

## Vì sao phương pháp tiếp theo xuất hiện?

STM dùng external key-value memory; memory management trở thành bottleneck video dài. XMem thiết kế sensory, working và long-term stores, lấy cảm hứng hệ nhớ Atkinson–Shiffrin, để có update nhanh và lưu thông tin lâu với dung lượng giới hạn.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Query key hiện tại truy vấn memory keys; values mang object information. Working memory giữ frames gần, consolidation chuyển đại diện hữu ích sang long-term prototypes dựa usage/attention. Sensory state update nhanh theo frame. Decoder kết hợp memory readout với current features để xuất mask từng object; memory write cần tránh tự củng cố mask sai.

```math
R_t=V_M\operatorname{softmax}(\operatorname{sim}(K_M,Q_t)),\qquad M_{long}\leftarrow\operatorname{Consolidate}(M_{work})
```

Semi-supervised VOS ở đây nghĩa có first-frame annotation, khác unlabeled-data SSL. J&F, long-video robustness và peak memory cần báo cùng nhau. Một mask sai được ghi vào memory có thể tạo feedback drift; occlusion và object disappearance cần xử lý explicit. Lab chỉ kiểm tra key-value retrieval.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Video object segmentation với multi-store memory](../../docs/assets/flows-v2/cvv2-035.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Video object segmentation với multi-store memory](../../docs/assets/papers-v2/cvv2-035.webp)

*Hình gốc · Fig. 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2207.07115#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc ba memory stores và các đường read/write/consolidation. Memory dài không có nghĩa lưu toàn bộ frame; tìm nơi usage được dùng để chọn thông tin.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab memory readout với object values, cho query gần key đã biết và kiểm tra normalization attention.

Chạy: `python examples/cvv2/035-xmem.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
k=F.normalize(torch.randn(8,16),dim=-1);q=k[[2,6]];v=F.one_hot(torch.arange(8)%3,3).float()
a=(q@k.T/.05).softmax(-1);r=a@v
assert torch.allclose(a.sum(-1),torch.ones(2))
assert r.argmax(-1).tolist()==[2,0]
print('retrieved object labels:',r.argmax(-1).tolist())
```

## Câu hỏi và ablation cần tự trả lời

So FIFO với usage-based consolidation cùng memory budget; cố tình làm mask một frame sai để đo recovery. Khi nào giữ mask đầu tiên làm permanent anchor có ích?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2207.07115)
- [PDF gốc](https://arxiv.org/pdf/2207.07115)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-video-mask](../../projects/cv-video-mask/README.md) và chạy [notebook từng bước](../../projects/cv-video-mask/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
