# Gradient-based subword tokenization và soft block selection

> NLPV2 · 064/100 · Multilingual and discrete representation

## Vấn đề nghiên cứu

Byte/character models linh hoạt nhưng coarse semantics phải học trên sequences quá dài. Hard subword segmentation giảm length nhưng không được tối ưu cùng downstream loss.

## Vì sao phương pháp tiếp theo xuất hiện?

Character encoders→Charformer gradient-based subword tokenization (GBST). Nhiều block sizes tạo candidate local representations, score+softmax mix candidates ở mỗi position, rồi downsample; segmentation mềm học được qua gradient.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Embed bytes, pool blocks các sizes với positional grouping, project block scores và upsample mỗi candidate representation về input positions. Softmax theo block-size candidates tạo weighted mixture, sau đó fixed downsampling cho efficient deep encoder. Không output một hard text segmentation dictionary; boundaries soft và shift-invariance/normalization tùy details paper.

```math
\tilde h_i=\sum_{b\in B}\operatorname{softmax}_{b}(s_{i,b})h_{i,b},\quad H_{coarse}=\operatorname{Pool}_d(\tilde H)
```

Block candidates chỉ local, morphologies dài/vượt grouping vẫn khó. Learned tokenizer ở đây không thể export thành same vocabulary như BPE bằng vài weights. Compare equal compute và corruption setup, inspect scores not as gold morphology. Lab soft block-size mixing simplified.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Gradient-based subword tokenization và soft block selection](../../docs/assets/papers-v2/nlpv2-064.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2106.12672#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure block formation/scoring: nhiều block representations cạnh tranh tại cùng position trước downsampling, không phải chọn một global ngram size.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab average local candidates size1/3/5 và gradient qua size scores; không exact GBST block alignment.

Chạy: `python examples/nlpv2/064-charformer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,12,16);cands=[]
for k in [1,3,5]:cands.append(F.avg_pool1d(x.transpose(1,2),k,stride=1,padding=k//2).transpose(1,2))
h=torch.stack(cands,2);score=nn.Linear(16,1)(h).squeeze(-1);w=score.softmax(2);y=(w[:,:,:,None]*h).sum(2);y.square().mean().backward()
assert y.shape==x.shape
print('soft block weights:',w[0,4].tolist())
```

## Câu hỏi và ablation cần tự trả lời

Sweep candidate sizes/downsample ratio; stress morphologically rich scripts và whitespace shifts. Compare soft vs hard argmax block selection at equal FLOPs.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2106.12672)
- [PDF gốc](https://arxiv.org/pdf/2106.12672)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
