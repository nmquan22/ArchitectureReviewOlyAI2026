# Document-level relations như semantic segmentation

> NLPV2 · 014/100 · Structured information extraction

## Vấn đề nghiên cứu

Document-level relation extraction có nhiều entity mentions cách xa nhau. Classify từng pair độc lập bỏ qua pattern quan hệ giữa nhiều triples trong cùng tài liệu.

## Vì sao phương pháp tiếp theo xuất hiện?

Graph-based DocRE truyền thông tin trên mention/entity graph. DocuNet đổi view: entity pairs tạo một “ảnh” N×N, mỗi pixel là một pair và channel là relation features; U-shaped segmentation module khai thác local/global interactions trong bảng pair.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encoder tổng hợp mentions thành entity vectors, context và pair representations. N×N×C feature map đi qua U-shaped network rồi relation classifier. Khác semantic image segmentation ở chỗ vị trí entity do ordering văn bản, không phải tọa độ vật lý; convolution locality ở đây là inductive bias cần kiểm tra.

```math
X_{ij}=g(e_i,e_j,c_{ij}),\quad Y_{ijr}=\sigma(\operatorname{UNet}(X)_{ijr})
```

Một pair có thể nhiều relations nên không tự mặc định single softmax. Dữ liệu DocRED nhiều NA và incomplete annotation, cần giữ official evaluation including Ign F1. N tăng làm quadratic map, padding entities cần mask; document truncation làm mất mentions. Không suy rằng dùng U-Net là đã giải được reasoning transitivity.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Document-level relations như semantic segmentation](../../docs/assets/papers-v2/nlpv2-014.webp)

*Hình gốc · Figure 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2106.03618#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình entity-relation matrix dùng mỗi hàng/cột một entity. Theo feature image vào U-shaped network; đừng đọc pixel như token position thông thường.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab pair feature image và Conv2d đầu ra multi-relation; kiểm tra mask diagonal/padding khác attention mask tokens.

Chạy: `python examples/nlpv2/014-docunet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
e=torch.randn(1,5,16)
a=e[:,:,None,:].expand(-1,-1,5,-1);b=e[:,None,:,:].expand(-1,5,-1,-1)
x=torch.cat([a,b,a*b],-1).permute(0,3,1,2)
y=nn.Sequential(nn.Conv2d(48,24,3,padding=1),nn.ReLU(),nn.Conv2d(24,4,1))(x)
valid=~torch.eye(5,dtype=torch.bool)
assert y[:,:,valid].shape==(1,4,20)
print('entity-pair relation map:',tuple(y.shape))
```

## Câu hỏi và ablation cần tự trả lời

Permutation entity order có làm thay output sau unpermute không? So pair MLP và U-Net cùng encoder; đánh giá inter-sentence pairs và evidence distance.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2106.03618)
- [PDF gốc](https://arxiv.org/pdf/2106.03618)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
