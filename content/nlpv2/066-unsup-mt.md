# Unsupervised translation: denoising và back-translation

> NLPV2 · 066/100 · Multilingual and discrete representation

## Vấn đề nghiên cứu

Không parallel sentences thì seq2seq translation objective không có targets; language modeling độc lập không đủ gắn hai ngôn ngữ vào cùng semantics.

## Vì sao phương pháp tiếp theo xuất hiện?

Supervised MT→unsupervised NMT: cross-lingual initialization/shared space, denoising autoencoding và iterative back-translation. Mỗi language vừa học tái tạo câu bị nhiễu vừa dùng bản dịch synthetic làm supervision cho chiều ngược.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Shared/cross-lingual embeddings/encoder và language-specific decoders theo setup Artetxe et al.; monolingual denoising ngăn trivial identity bằng word drop/shuffle. Translate target monolingual text sang source synthetic, train source→target, lặp cùng chiều ngược. Initialization quan trọng để không rơi vào arbitrary code mapping.

```math
L=L_{DAE}^{A}+L_{DAE}^{B}+L_{BT}^{A\to B}+L_{BT}^{B\to A}
```

Related languages/shared scripts thuận hơn distant languages; monolingual domain mismatch và vocabulary mapping sai có thể collapse. Synthetic data errors tự củng cố; BLEU improvement cần clean held-out parallel eval dù training không dùng. Lab denoising corruption only, không fake full unsupervised translation.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Unsupervised translation: denoising và back-translation](../../docs/assets/papers-v2/nlpv2-066.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1710.11041#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình shared encoder và L1/L2 decoders, fixed cross-lingual embeddings. Backtranslation loop dùng synthetic outputs, không nhận parallel gold trong training.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab token drop/local shuffle, giữ EOS và log corruption để hiểu DAE shortcut.

Chạy: `python examples/nlpv2/066-unsup-mt.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.tensor([4,7,9,6,8]);keep=torch.tensor([1,0,1,1,1]).bool();dropped=x[keep];pos=torch.arange(len(dropped)).float()+torch.rand(len(dropped))*2
noisy=dropped[pos.argsort()]
assert len(noisy)<len(x)
print('monolingual denoising input/target:',noisy.tolist(),x.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Ablate initialization, DAE và BT separately; test distant languages/domain mismatch. Track roundtrip accuracy nhưng không coi roundtrip là semantic truth.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1710.11041)
- [PDF gốc](https://arxiv.org/pdf/1710.11041)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
