# Saliency prediction: fixation density, center prior và likelihood

> CVV2 · 057/100 · Computational photography and perception

## Vấn đề nghiên cứu

Saliency prediction dự đoán phân bố người sẽ nhìn vào đâu, khác salient-object segmentation tạo mask vật nổi bật. Fixation chịu cả semantic features và center bias của capture/viewing protocol.

## Vì sao phương pháp tiếp theo xuất hiện?

Handcrafted contrast maps → deep feature transfer. DeepGaze II dùng pretrained object-recognition features cố định, học readout để tạo fixation density và kết hợp center-bias prior. Output là probability density, không independent sigmoid pixels.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Trích nhiều CNN feature maps, upsample/concat, readout network tạo spatial logits. Gaussian blur mô hình hóa fixation uncertainty; cộng log center prior rồi log-softmax trên toàn ảnh. Optimize log-likelihood các fixations; evaluation information gain so baseline cho biết phần semantics đóng góp ngoài center bias.

```math
p(x,y|I)=\operatorname{softmax}_{x,y}(s_\theta(I)_{xy}+\log p_{center}(x,y))
```

AUC có thể thưởng center bias, nên likelihood/information gain và shuffled-AUC giúp phân tích. Fixation annotations cùng image phải không lọt train/test. Saliency map smooth nhìn đẹp không đảm bảo calibrated density. Lab thể hiện prior cộng trong log-space.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Saliency prediction: fixation density, center prior và likelihood](../../docs/assets/papers-v2/cvv2-057.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1610.01563#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo frozen VGG features, learned readout, blur và center-bias trước spatial normalization. Phân biệt density heatmap với foreground segmentation.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab normalize spatial density và NLL tại fixation coordinates; không gắn sigmoid independent cho từng pixel.

Chạy: `python examples/cvv2/057-deepgaze.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.randn(1,8,8,requires_grad=True);y,x=torch.meshgrid(torch.arange(8.),torch.arange(8.),indexing='ij')
prior=-((x-3.5)**2+(y-3.5)**2)/8
logp=(s+prior).flatten(1).log_softmax(1);loss=-logp[0,3*8+4];loss.backward()
assert torch.allclose(logp.exp().sum(),torch.tensor(1.))
print('fixation NLL:',loss.item())
```

## Câu hỏi và ablation cần tự trả lời

So center-only, image-only và combined; report information gain. Nếu random shuffle images giữ gần nguyên score thì model đang dựa quá nhiều vào prior nào?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1610.01563)
- [PDF gốc](https://arxiv.org/pdf/1610.01563)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-saliency](../../projects/cv-saliency/README.md) và chạy [notebook từng bước](../../projects/cv-saliency/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
