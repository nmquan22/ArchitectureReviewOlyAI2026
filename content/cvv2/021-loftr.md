# Detector-free local correspondence với coarse-to-fine matching

> CVV2 · 021/100 · Correspondence and depth

## Vấn đề nghiên cứu

Hai ảnh của cùng cảnh có thể thiếu texture, thay đổi viewpoint và có những vùng không nhìn thấy ở ảnh kia. Pipeline detect keypoint → mô tả từng điểm → nearest neighbor bỏ mất vùng yếu texture ngay ở bước đầu; descriptor cục bộ cũng không đủ biết một cửa sổ giống nhau nằm ở đâu trên tòa nhà.

## Vì sao phương pháp tiếp theo xuất hiện?

SIFT/SuperPoint + nearest neighbor học hoặc thiết kế descriptor độc lập. SuperGlue bổ sung tương tác giữa các keypoint nhưng vẫn phụ thuộc detector. LoFTR chuyển sang matching feature grid dày ở mức thô, cho self-attention và cross-attention đưa ngữ cảnh hai ảnh vào descriptor; chỉ các coarse matches đáng tin mới mở cửa sổ fine matching. Đây là đổi vị trí giải quyết ambiguity, không đơn thuần tăng backbone.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

CNN tạo feature ở 1/8 và 1/2 độ phân giải. Positional encoding giữ vị trí; self-attention tổng hợp trong từng ảnh, cross-attention truyền thông tin ảnh kia. Similarity matrix coarse có shape Nc0×Nc1. Dual-softmax hoặc optimal transport tạo confidence; mutual-nearest + threshold chọn cặp. Fine module lấy cửa sổ local ở độ phân giải cao, attention rồi expectation tọa độ để có vị trí subpixel. Không phải mọi pixel đều buộc có match.

```math
P_{ij}=\operatorname{softmax}_{j}(S_{ij})\operatorname{softmax}_{i}(S_{ij}),\quad \hat p=\sum_{u\in W}u\,p(u)
```

Loss coarse phân biệt cặp đúng/sai; loss fine học sai số tọa độ trong các coarse windows có ground truth. Khâu chọn cặp rời rạc vẫn tồn tại, vì vậy đừng hiểu “detector-free” là end-to-end khả vi ở mọi quyết định. Đánh giá precision/recall của correspondences và pose AUC sau RANSAC; số matches lớn có thể làm pose kém nếu tập trung cùng một mặt phẳng. Khó khăn còn lại: ảnh cực lớn tạo ma trận coarse lớn, repeated pattern và non-overlap.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Detector-free local correspondence với coarse-to-fine matching](../../docs/assets/flows-v2/cvv2-021.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Detector-free local correspondence với coarse-to-fine matching](../../docs/assets/papers-v2/cvv2-021.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2104.00680#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo Figure kiến trúc từ hai nhánh CNN đến coarse transformer; chú ý fine windows chỉ xuất hiện sau coarse selection. Phân biệt mũi tên trao đổi descriptor với đường lấy feature độ phân giải cao.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab giữ nguyên hai tập descriptor, so sánh softmax một chiều với dual-softmax và kiểm tra mutual match. Đây chỉ là coarse assignment, chưa chứa CNN hay fine transformer.

Chạy: `python examples/cvv2/021-loftr.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=F.normalize(torch.randn(7,16),dim=-1); b=a[[2,0,6,1,4,3,5]]
s=a@b.T/0.08
p=s.softmax(1)*s.softmax(0)
j=p.argmax(1); mutual=p.argmax(0)[j]==torch.arange(7)
assert mutual.all() and j.unique().numel()==7
print('coarse mutual matches:',list(enumerate(j.tolist())))
```

## Câu hỏi và ablation cần tự trả lời

Ablation: bỏ cross-attention, giữ số matches cố định rồi so pose AUC; thay dual-softmax bằng transport có dustbin; phân tích recall theo texture và overlap. Tại sao confidence cao vẫn không bảo đảm geometry đúng?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2104.00680)
- [PDF gốc](https://arxiv.org/pdf/2104.00680)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-matching](../../projects/cv-matching/README.md) và chạy [notebook từng bước](../../projects/cv-matching/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
