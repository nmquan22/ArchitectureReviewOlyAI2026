# Temporal relation extraction và multi-axis event ordering

> NLPV2 · 020/100 · Structured information extraction

## Vấn đề nghiên cứu

Temporal relation annotation dễ mơ hồ khi event có duration, giả định, ý định hoặc được nhắc lại. Before/after giữa whole intervals không luôn rõ nếu chỉ biết start times.

## Vì sao phương pháp tiếp theo xuất hiện?

TimeML-style interval relations chi tiết có agreement thấp. MATRES tập trung start-point relations và tách multi-axis như main/intention/hypothetical, làm rõ bài toán trước khi chọn architecture. Pair classifier có thể nâng cấp global consistency khi có cycles.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encode document với event markers, lấy hai event representations và classify BEFORE/AFTER/EQUAL/VAGUE trên đúng axis. Global decoding có thể áp symmetry và transitivity cho các relations chắc chắn; VAGUE là thiếu thông tin, không phải quan hệ tương đương. Annotation paper là nguồn thiết kế target; graph inference bên dưới là bài tập mở rộng, không gán cho MATRES một model nó không đề xuất.

```math
A\prec B\land B\prec C\Rightarrow A\prec C;\qquad p(r_{ij}|D)=\operatorname{softmax}g(h_i,h_j)
```

Không ép mọi pair vào total order vì hypothetical axes và vague labels. Dataset split theo documents, negative/pair sampling phải khớp official protocol. Pair accuracy cao vẫn có directed cycles; cần consistency statistics và F1 theo relation. Temporal expressions và event coreference cần tách khỏi classifier assumption.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Temporal relation extraction và multi-axis event ordering](../../docs/assets/papers-v2/nlpv2-020.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1804.07828#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc hình các axes và events nằm trên từng trục; không nối before edges giữa mọi axes chỉ vì văn bản nhắc chúng cạnh nhau.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab transitive closure của before graph và phát hiện contradiction cycle; không là complete temporal reasoner.

Chạy: `python examples/nlpv2/020-temporal.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.zeros(4,4,dtype=torch.bool);a[0,1]=1;a[1,2]=1
for k in range(4):a=a|(a[:,k,None]&a[k,None,:])
assert a[0,2] and not a.diag().any()
a[2,0]=1
for k in range(4):a=a|(a[:,k,None]&a[k,None,:])
assert a.diag().any()
print('inconsistent before graph detected')
```

## Câu hỏi và ablation cần tự trả lời

So start-point và interval annotations; đếm cycles trước/sau constrained decoding. Tạo trường hợp “planned” nhưng chưa xảy ra để kiểm tra model có nhầm hypothetical thành actual không.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1804.07828)
- [PDF gốc](https://arxiv.org/pdf/1804.07828)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
