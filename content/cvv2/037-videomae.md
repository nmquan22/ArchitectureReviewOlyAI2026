# Masked video modeling và temporal redundancy

> CVV2 · 037/100 · Motion and temporal reasoning

## Vấn đề nghiên cứu

Video có redundancy thời gian mạnh, nên reconstruction với mask thấp có thể giải bằng copy neighboring frames mà không học semantics.

## Vì sao phương pháp tiếp theo xuất hiện?

MAE ảnh mask patches ngẫu nhiên; VideoMAE dùng tube masking và mask ratio rất cao để giảm shortcut giữa frames. Encoder chỉ chạy visible tubelets, decoder nhẹ tái dựng masked content, giúp pretraining video hiệu quả hơn về dữ liệu trong protocol nghiên cứu.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Tubelet embedding gộp một số frames và patch không gian. Một spatial mask được lặp theo temporal axis để không lộ cùng vị trí ở frame kế bên. Encoder xử lý visible tokens; mask tokens chỉ thêm ở decoder. MSE ở masked pixels, thường normalized targets, khác supervised action CE downstream.

```math
L=\frac1{|\mathcal M|}\sum_{i\in\mathcal M}\|\hat x_i-\operatorname{norm}(x_i)\|_2^2
```

Mask cao giảm encoder compute nhưng decoder vẫn thấy full token set; end-to-end speed phụ thuộc decoding và data pipeline. Reconstruction quality không phải metric semantic tốt nhất. Motion không rigid và camera movement làm static tube khó/chậm hơn; so downstream fine-tune, linear probe và labels/data budget rõ ràng.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Masked video modeling và temporal redundancy](../../docs/assets/papers-v2/cvv2-037.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2203.12602#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo masked tubelets đi vào encoder và decoder tái dựng video; nhìn mask liên tục qua các frames, không phải mask independently từng frame.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab tạo tube mask lặp theo thời gian và kiểm tra shortcut cùng vị trí bị chặn ở mọi frame.

Chạy: `python examples/cvv2/037-videomae.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
t,h,w,c=4,4,4,8;x=torch.randn(2,t,h*w,c)
mask=torch.rand(h*w)<.875
assert mask.sum()>0 and (~mask).sum()>0
visible=x[:,:,~mask];fullmask=mask[None].expand(t,-1)
assert torch.equal(fullmask[0],fullmask[-1])
print('visible/full tokens:',visible.shape[1]*visible.shape[2],t*h*w)
```

## Câu hỏi và ablation cần tự trả lời

So tube mask với independent frame masks cùng visible count; đo downstream khi tăng ratio. Thiết kế clip đứng yên để xem reconstruction có quá dễ không.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2203.12602)
- [PDF gốc](https://arxiv.org/pdf/2203.12602)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-video](../../projects/cv-video/README.md) và chạy [notebook từng bước](../../projects/cv-video/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
