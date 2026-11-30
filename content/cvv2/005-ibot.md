# Distillation ở mức patch và semantic tokenizer

> CVV2 · 005/100 · Representation learning

## Vấn đề nghiên cứu

Pixel reconstruction học texture, còn class-token distillation bỏ supervision tại từng vùng. iBOT kết hợp image-level semantics với masked patch prediction từ một online tokenizer.

## Vì sao phương pháp tiếp theo xuất hiện?

Distill CLS token → thêm patch targets để có dense representation → thay tokenizer cố định bằng EMA teacher → kết hợp masked-view và cross-view objectives. Tokenizer ở đây là teacher distribution, không phải BPE hoặc codebook bắt buộc rời rạc.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Teacher nhìn unmasked view và tạo patch logits; student nhìn view bị mask, dự đoán distribution ở các vị trí mask tương ứng. CLS loss khớp global views; patch loss yêu cầu spatial correspondence trong cùng crop/mapping. Crop geometry khác nhau không cho phép khớp patch index ngây thơ. Head sharing giữa global và local objectives là một lựa chọn cần đọc ablation.

```math
L=L_{CLS}+\lambda\frac{\sum_i m_i CE(p^t_i,p^s_i)}{\sum_i m_i}
```

Không thể thay patch target bằng ground-truth class label của ảnh rồi gọi tương đương: loss sẽ bỏ tính local. Teacher patch uncertainty, mask ratio và crop có thể thay semantic granularity học được. Đo dense transfer riêng vì linear classification không kiểm tra đầy đủ patch features.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Distillation ở mức patch và semantic tokenizer](../../docs/assets/papers-v2/cvv2-005.webp)

*Hình gốc · Figure 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2111.07832#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Nhìn cả class token branch và masked patch branch. Xác định teacher được cập nhật bằng EMA ở đâu và patch positions nào thực sự có supervision.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Cô lập masked patch cross-entropy và kiểm tra vị trí không mask không có gradient từ patch objective.

Chạy: `python examples/cvv2/005-ibot.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.randn(2,6,9,requires_grad=True)
t=torch.randn(2,6,9).softmax(-1).detach()
mask=torch.tensor([[1,0,1,0,0,1],[0,1,0,1,0,0]],dtype=torch.bool)
per=-(t*F.log_softmax(s,-1)).sum(-1)
loss=per[mask].mean(); loss.backward()
assert s.grad[~mask].abs().sum()==0
print('supervised patches',mask.sum().item(),loss.item())
```

## Câu hỏi và ablation cần tự trả lời

Giữ global loss cố định, bật/tắt patch loss rồi đo dense correspondence. Nếu crop mapping sai, downstream class metric có thể vẫn đẹp trong khi dense quality kém.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2111.07832)
- [PDF gốc](https://arxiv.org/pdf/2111.07832)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ssl](../../projects/cv-ssl/README.md) và chạy [notebook từng bước](../../projects/cv-ssl/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
