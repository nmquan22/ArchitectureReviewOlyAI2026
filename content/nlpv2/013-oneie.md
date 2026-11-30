# Global features cho joint entity, relation và event extraction

> NLPV2 · 013/100 · Structured information extraction

## Vấn đề nghiên cứu

Entity type, event trigger, argument role và relation có ràng buộc liên nhau. Các local classifiers có thể cùng tự tin nhưng tạo graph vô lý, như một event nhận các roles không tương thích.

## Vì sao phương pháp tiếp theo xuất hiện?

Multi-task shared encoder chỉ chia sẻ representation; chưa dùng output interactions khi quyết định cuối. OneIE thêm global features vào graph score và beam search để chọn graph có các local labels cùng phù hợp.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encoder → identify entity/trigger spans → local node/edge scores → incremental beam decoding. Global features mô tả tương tác type-role-event và cấu hình trong graph. Score graph là tổng local scores và weighted feature counts; training tăng score gold graph so với alternatives. Beam mở rộng node/edge labels dưới constraints, không thể enumerate mọi graph.

```math
S(G)=\sum_{v}s_v(y_v)+\sum_e s_e(y_e)+w^T\phi(G)
```

Beam nhỏ có search error, global feature đúng trên train có thể overfit domain. Pipeline span identification vẫn tạo upper bound recall. Report entity/relation/event-trigger/event-argument F1 riêng; ablation local-only so global giữ encoder và spans cố định. Constraints nên dựa schema hợp lệ, không encode từ test.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Global features cho joint entity, relation và event extraction](../../docs/assets/papers-v2/nlpv2-013.webp)

*Hình gốc · Figure 2 · trang PDF 2. [Mở PDF nguồn](https://aclanthology.org/2020.acl-main.713.pdf#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc bốn tầng encoding/identification/classification/decoding. Global features tác động lúc graph decoding, không chỉ là thêm feature vào token encoder.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab enumerate graph nhỏ để thấy global constraint đổi nghiệm so local argmax. Không triển khai full beam OneIE.

Chạy: `python examples/nlpv2/013-oneie.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
import itertools
local=torch.tensor([[2.,1.5],[2.1,1.7]])
options=list(itertools.product(range(2),repeat=2))
def score(y):
 s=sum(float(local[i,a]) for i,a in enumerate(y))
 return s-2.0*int(y[0]==0 and y[1]==0)
best=max(options,key=score)
assert best!=(0,0)
print('local best [0,0]; globally reranked:',best)
```

## Câu hỏi và ablation cần tự trả lời

Tăng beam width rồi vẽ gold-in-beam recall; giữ gold spans để tách search và detection. Thiết kế global features nào khái quát sang event type hiếm?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://aclanthology.org/2020.acl-main.713.pdf)
- [PDF gốc](https://aclanthology.org/2020.acl-main.713.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
