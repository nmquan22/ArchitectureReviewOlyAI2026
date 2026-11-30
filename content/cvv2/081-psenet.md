# Arbitrarily shaped text: progressive scale expansion

> CVV2 · 081/100 · OCR and document structure

## Vấn đề nghiên cứu

Scene text detection phải trả polygons cho chữ cong/dài/sát nhau; axis-aligned boxes chứa nhiều background và có thể gộp hai dòng. Semantic text mask đơn lẻ lại dính các instances kề nhau.

## Vì sao phương pháp tiếp theo xuất hiện?

Box regression → text/nontext segmentation → PSENet multi-scale text kernels. Shrink mỗi polygon thành các kernels lồng nhau; kernels nhỏ tách instances dễ hơn, rồi progressive scale expansion khôi phục đầy đủ shape. Đây là instance-aware detection bằng segmentation representation, khác recognizer đọc ký tự.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Backbone+FPN fusion tạo n binary maps ở các shrink scales. Connected components trên smallest kernel gán seed IDs; lần lượt mở rộng bằng BFS trong mask scale kế, mỗi pixel chỉ nhận một instance theo expansion rule. Loss segmentation Dice cho kernels/text với sampling chú ý hard negatives. Polygon shrink distance liên hệ area/perimeter và scale factor; geometry libraries phải xử lý polygon invalid.

```math
d_i=\frac{A(1-r_i^2)}{P},\quad K_1\subset K_2\subset\cdots\subset K_n,\quad \mathrm{IDs}_{i+1}=\operatorname{Expand}(\mathrm{IDs}_i,K_{i+1})
```

Smallest kernel biến mất ở text rất nhỏ hoặc nét quá mảnh thì không có seed để phục hồi. Kernels chạm nhau gây merge; expansion không thể tự tách seed đã merge. Map stride và resize coordinate scaling quyết định polygon precision. Evaluate polygon IoU text-instance Hmean theo dataset, không Dice mask alone; recognition là task tiếp theo và cần crop/rectification.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Arbitrarily shaped text: progressive scale expansion](../../docs/assets/papers-v2/cvv2-081.webp)

*Hình gốc · Figure 3 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1903.12473#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo các kernel scales và Progressive Scale Expansion trong hình gốc. Các màu seed biểu diễn instance identities, không phải class text khác nhau.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab progressive label expansion từ hai seeds trên text union mask; toy uses synchronous rounds và giữ tie-break theo seed ID, không phải implementation tối ưu PSENet.

Chạy: `python examples/cvv2/081-psenet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
mask=torch.ones(5,9,dtype=torch.bool);labels=torch.zeros(5,9,dtype=torch.long);labels[2,1]=1;labels[2,7]=2
for _ in range(12):
 old=labels.clone()
 for y in range(5):
  for x in range(9):
   if old[y,x] or not mask[y,x]:continue
   near=[int(old[a,b]) for a,b in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)] if 0<=a<5 and 0<=b<9 and old[a,b]>0]
   if near:labels[y,x]=min(near)
assert set(labels.unique().tolist())=={1,2}
print('expanded instance areas:',[(labels==i).sum().item() for i in [1,2]])
```

## Câu hỏi và ablation cần tự trả lời

Sweep smallest shrink ratio và output stride, report small-text recall/merge rate. So single text mask+components với progressive kernels; keep polygon evaluator fixed, kiểm tra concave/curved polygons.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1903.12473)
- [PDF gốc](https://arxiv.org/pdf/1903.12473)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
