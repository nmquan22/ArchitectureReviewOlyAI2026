# Tokenization-free modeling với character downsampling

> NLPV2 · 062/100 · Multilingual and discrete representation

## Vấn đề nghiên cứu

Subword vocab cố định tạo fragmentation khác nhau giữa languages và lỗi preprocessing; character encoder tránh vocabulary segmentation nhưng sequence dài hơn rất nhiều.

## Vì sao phương pháp tiếp theo xuất hiện?

Subword BERT→CANINE character-level encoder với local contextualization, downsampling, deep coarse encoder và upsampling để trả per-character representations. Không-tokenizer nghĩa bỏ learned subword vocabulary, vẫn cần Unicode codepoint handling.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Unicode characters hash vào embeddings theo nhiều hash functions; shallow/local attention đọc fine sequence, downsample giảm length trước deep Transformer. Upsampling đưa coarse context về character positions rồi fine layer. Pretraining variants dùng different targets, không đồng nhất CANINE-S và CANINE-C. Token-level task labels cần mapping characters/words và Unicode normalization.

```math
H_{fine}\to H_{coarse}=\operatorname{Down}(H_{fine})\to\operatorname{DeepEncoder}\to\operatorname{Up}(H_{coarse})
```

Codepoints không phải grapheme clusters: một ký tự nhìn như một có thể nhiều Unicode scalars. Downsampling có thể làm mất boundaries, hashing collisions cần multi-hash capacity. Measure characters/sec và effective text span, không compare fixed512tokens ngang512characters. Lab coarse/fine path only.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Tokenization-free modeling với character downsampling](../../docs/assets/papers-v2/nlpv2-062.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2103.06874#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình hai đường fine/coarse và upsampling phải đọc theo resolution của sequence. Character positions được khôi phục, không chỉ output một sentence vector.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab downsample bằng stridedConv1d rồi upsample và skip để tạo per-character outputs.

Chạy: `python examples/nlpv2/062-canine.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,20,24);down=nn.Conv1d(24,32,4,stride=4)(x.transpose(1,2));enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,batch_first=True),1)
h=enc(down.transpose(1,2));up=F.interpolate(h.transpose(1,2),size=20,mode='linear',align_corners=False).transpose(1,2)
y=nn.Linear(56,8)(torch.cat([x,up],-1));assert y.shape==(2,20,8)
print('coarse/fine lengths:',h.shape[1],y.shape[1])
```

## Câu hỏi và ablation cần tự trả lời

Test combining marks/NFC-NFD, unknown scripts và wordpiece-heavy languages; compare task quality at equal compute/effective context.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2103.06874)
- [PDF gốc](https://arxiv.org/pdf/2103.06874)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
