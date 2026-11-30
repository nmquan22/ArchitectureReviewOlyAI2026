# Multi-view stereo: differentiable homography và variance cost volume

> CVV2 · 028/100 · Correspondence and depth

## Vấn đề nghiên cứu

Multi-view stereo có camera calibration và nhiều ảnh, cần depth nhất quán khi viewpoint, occlusion và số source views thay đổi. Concat toàn bộ ảnh vào CNN không mã hóa được projection geometry.

## Vì sao phương pháp tiếp theo xuất hiện?

Plane sweeping tạo photometric costs thủ công; learned stereo regularize cost volume. MVSNet dùng differentiable homography để đưa source features về reference ở từng depth hypothesis; variance aggregation hỗ trợ số views thay đổi, sau đó 3D CNN regularize.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Mỗi depth plane d tạo H_i(d) từ intrinsics/extrinsics. Warp feature source theo homography, stack với reference; variance qua view tạo C×D×H×W. 3D network xuất probability volume, depth expectation và confidence; depth refinement dùng reference image. Sau dự đoán phải lọc consistency và fuse depth maps thành point cloud.

```math
C(d)=\frac1V\sum_i(F_i(d)-\bar F(d))^2,\quad \hat D=\sum_d d\,P(d)
```

Depth range/plane spacing là prior mạnh; nếu ground truth ngoài volume, network không thể tạo match đúng. Số view tăng giảm noise nhưng source bị che có thể phá variance. Train depth regression không đồng nghĩa point-cloud quality: cần precision/completeness và consistency thresholds. Volume memory là O(CDHW).

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Multi-view stereo: differentiable homography và variance cost volume](../../docs/assets/papers-v2/cvv2-028.webp)

*Hình gốc · Fig. 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1804.02505#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo homography warping → variance volume → 3D regularization. Nhìn depth là trục hypothesis chứ không phải số views; variance đã gộp views trước regularizer.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab chứng minh variance aggregation không phụ thuộc thứ tự views và shape volume, prerequisite để thay đổi số source.

Chạy: `python examples/cvv2/028-mvsnet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
f=torch.randn(4,1,8,12,6,7)
cost=f.var(0,unbiased=False)
assert torch.allclose(cost,f[[2,0,3,1]].var(0,unbiased=False),atol=1e-6)
p=nn.Conv3d(8,1,3,padding=1)(cost).squeeze(1).softmax(1)
d=(p*torch.linspace(1,5,12)[None,:,None,None]).sum(1)
assert d.shape==(1,6,7)
print('depth range:',d.min().item(),d.max().item())
```

## Câu hỏi và ablation cần tự trả lời

So uniform depth với inverse-depth sampling; đo memory khi tăng D; loại source view theo viewing angle rồi xem completeness. Tại sao expectation depth ở vùng multi-modal có thể tạo mặt ma?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1804.02505)
- [PDF gốc](https://arxiv.org/pdf/1804.02505)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-depth](../../projects/cv-depth/README.md) và chạy [notebook từng bước](../../projects/cv-depth/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
