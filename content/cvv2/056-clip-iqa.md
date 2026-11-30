# Perceptual quality qua image–language comparisons

> CVV2 · 056/100 · Computational photography and perception

## Vấn đề nghiên cứu

Quality “sáng”, “sắc”, “đẹp” mang tính ngữ nghĩa và cảm nhận, không chỉ distortion statistics. Vision-language representations có thể cung cấp comparisons qua language prompts.

## Vì sao phương pháp tiếp theo xuất hiện?

Supervised IQA fit MOS; CLIP-IQA dùng pairs of antonym prompts để chấm image-text similarity, sau đó có thể học prompt context cho IQA. Zero-shot ở đây dựa vào CLIP đã pretrained, không phải không dùng external knowledge.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Image embedding và hai text embeddings được normalize; scaled cosine logits cho “good photo”/“bad photo” tạo probability quality. Prompt pairs khác chấm thuộc tính khác; learned prompt tuning giữ phần encoder fixed hoặc theo setup paper. Không cộng tùy tiện scores các thuộc tính có semantics khác nhau.

```math
q=\frac{e^{s(I,T_+) /\tau}}{e^{s(I,T_+) /\tau}+e^{s(I,T_-) /\tau}}
```

CLIP bias nội dung có thể nhầm “ảnh vật đẹp” với “ảnh chụp chất lượng tốt”. Prompt wording và image resize ảnh hưởng score. Test SRCC/PLCC và content-controlled perturbations; zero-shot quality score không thay ground truth chuyên môn y khoa/scientific.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Perceptual quality qua image–language comparisons](../../docs/assets/papers-v2/cvv2-056.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2207.12396#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình prompt pairs tách quality và abstract perception. Theo chiều positive/negative scores trước khi đọc radar/example rankings.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab contrastive prompt-pair score trong embedding space; dùng vectors synthetic để học phép tính, không gọi ra CLIP thật.

Chạy: `python examples/cvv2/056-clip-iqa.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
i=F.normalize(torch.randn(4,32),dim=-1);text=F.normalize(torch.randn(2,32),dim=-1)
p=(i@text.T/.07).softmax(-1)[:,0]
assert ((p>=0)&(p<=1)).all()
print('positive prompt probabilities:',p.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Giữ content fixed rồi thêm blur/noise, score có monotonic không? Thử paraphrase prompts và report variance thay vì cherry-pick pair tốt nhất trên test.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2207.12396)
- [PDF gốc](https://arxiv.org/pdf/2207.12396)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-quality](../../projects/cv-quality/README.md) và chạy [notebook từng bước](../../projects/cv-quality/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
