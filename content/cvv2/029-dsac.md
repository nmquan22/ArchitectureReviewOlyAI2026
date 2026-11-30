# Robust pose estimation qua differentiable RANSAC

> CVV2 · 029/100 · Correspondence and depth

## Vấn đề nghiên cứu

Pose estimation cần loại correspondence outliers. RANSAC chọn hypothesis tốt nhất bằng argmax rời rạc, cản gradient từ pose error về mạng dự đoán scene coordinates.

## Vì sao phương pháp tiếp theo xuất hiện?

Soft-argmax hypothesis có thể trung bình hai pose tốt thành pose vô nghĩa. DSAC giữ tính rời rạc của hypothesis bằng sampling theo learned scores và tối ưu expected task loss. Đây là differentiation của kỳ vọng lựa chọn, không phải thay mọi bước RANSAC bằng soft averaging.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Mạng dự đoán scene coordinate cho pixels. Sample minimal subsets, pose solver tạo hypotheses; scoring network hoặc soft inlier count cho scores. Softmax scores định nghĩa phân bố hypothesis. Expected pose loss có gradient theo score và theo pose/hypothesis khi khả vi; refinement cải thiện hypothesis được chọn. Camera geometry và robust objective cùng nằm trong training loop.

```math
L=\sum_h p_\theta(h)\,\ell(h),\qquad \partial L/\partial s_h=p_h(\ell(h)-\mathbb E\ell)
```

Temperature quá thấp làm selection gần argmax và gradient nghèo; quá cao đánh trọng số hypotheses xấu. Pose loss phải xử lý rotation/translation có đơn vị khác; trung bình trực tiếp rotation matrices là lỗi khái niệm. Đánh giá localization success với thresholds pose cố định, không chỉ mean loss. Mini-lab không chứa PnP/refinement.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Robust pose estimation qua differentiable RANSAC](../../docs/assets/papers-v2/cvv2-029.webp)

*Hình gốc · Figure 2 · trang PDF 6. [Mở PDF nguồn](https://arxiv.org/pdf/1611.05705#page=6). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc pipeline scene coordinates, hypothesis sampling, probabilistic selection và refinement. Tìm nơi loss lấy kỳ vọng trên hypothesis; không diễn giải mũi tên cuối là average camera pose.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab kiểm chứng analytic gradient của expected loss theo hypothesis scores; đây là phần then chốt phân biệt DSAC với soft-argmax output.

Chạy: `python examples/cvv2/029-dsac.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.tensor([1.,0.,-1.],requires_grad=True);err=torch.tensor([.2,1.,4.])
p=s.softmax(0);loss=(p*err).sum();loss.backward()
expected=p.detach()*(err-loss.detach())
assert torch.allclose(s.grad,expected)
print('score gradients:',s.grad.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Tạo hai pose modes đối lập để so expected loss với loss của mean pose; sweep temperature và số hypotheses. Kiểm tra có gradient về coordinate predictor qua solver hay chỉ score network.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1611.05705)
- [PDF gốc](https://arxiv.org/pdf/1611.05705)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-matching](../../projects/cv-matching/README.md) và chạy [notebook từng bước](../../projects/cv-matching/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
