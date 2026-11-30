# Identifier-aware code representation và generation

> NLPV2 · 048/100 · Programs, tables and numerical reasoning

## Vấn đề nghiên cứu

Code understanding/generation cần biết identifiers có role riêng khác keyword/literal. Generic text pretraining có thể bỏ qua structure quan trọng và alignment code↔natural language.

## Vì sao phương pháp tiếp theo xuất hiện?

Text-to-text pretraining→CodeT5 identifier-aware encoder-decoder, thêm identifier tagging và masked identifier prediction cùng span-denoising/code-text objectives. Downstream summary, translation, refinement dùng cùng seq2seq interface nhưng supervision khác nhau.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Tokenizer xử lý code/text; syntax tools đánh dấu identifiers trong pretraining. Encoder phân loại identifier tokens; masked identifier prediction buộc decoder khôi phục tên; bimodal generation liên kết comments/code. Fine-tuning task prompt và labels tuỳ task. Masking theo identifiers khác random spans generic; không gọi CodeT5 là parser AST trực tiếp.

```math
L=L_{span}+L_{identifier-tag}+L_{identifier-predict}+L_{code-text}
```

BLEU/CodeBLEU không chứng minh execution correctness. Identifier leakage gần-duplicate repos và train/test project overlap là rủi ro evaluation lớn. Pretrained model data/resources phải công khai; scratch tiny T5 chỉ học API. Lab T5ForConditionalGeneration config nhỏ không pretrained CodeT5 weights.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Identifier-aware code representation và generation](../../docs/assets/papers-v2/nlpv2-048.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2109.00859#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình nhiều tasks cùng CodeT5; đọc pretraining objectives để biết identifier-aware khác standard T5 ở đâu, không suy từ shared arrows đủ giải thích gains.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab library T5 encoder-decoder teacher forcing, hợp đồng labels có -100 padding.

Chạy: `python examples/nlpv2/048-codet5.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from transformers import T5Config,T5ForConditionalGeneration
c=T5Config(vocab_size=64,d_model=32,d_ff=64,num_layers=1,num_decoder_layers=1,num_heads=4,decoder_start_token_id=0,pad_token_id=0,eos_token_id=1)
m=T5ForConditionalGeneration(c);out=m(input_ids=torch.tensor([[3,4,5,1]]),labels=torch.tensor([[9,8,1,-100]]))
out.loss.backward();assert torch.isfinite(out.loss)
print('scratch code-to-text interface loss:',out.loss.item())
```

## Câu hỏi và ablation cần tự trả lời

Identifier-aware masking vs random masking same token budget; rename identifiers semantic-preserving và test robustness. Evaluate generated code bằng tests, không chỉ lexical overlap.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2109.00859)
- [PDF gốc](https://arxiv.org/pdf/2109.00859)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
