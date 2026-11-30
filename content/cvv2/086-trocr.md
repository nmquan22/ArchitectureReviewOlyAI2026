# Image-to-text pretraining: vision encoder và causal text decoder

> CVV2 · 086/100 · OCR and document structure

## Vấn đề nghiên cứu

Printed và handwritten text có visual variability và ngôn ngữ dài. CNN/RNN OCR thường cần task-specific modules; transformer encoder-decoder cho phép tận dụng image/text pretraining nhưng cần alignment cross-modal.

## Vì sao phương pháp tiếp theo xuất hiện?

CNN+RNN+attention → TrOCR image transformer encoder và text transformer decoder, pretrained trên synthetic text-line data rồi fine-tune real OCR. Điểm hệ thống là pretraining/data và cross-attentive seq2seq, không chỉ “thay LSTM bằng transformer”.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Image chia patches, ViT-like encoder tạo visual sequence. Autoregressive decoder có causal self-attention và cross-attention tới image hidden states, xuất BPE/text tokens. Teacher forcing shift targets đúng: decoder input BOS+y[:-1], labels y+EOS. Image resolution/aspect normalization quyết định giữ chữ; tokenizer subwords có thể emit nhiều characters mỗi step.

```math
p(y|I)=\prod_tp(y_t|y_{<t},E_{vision}(I)),\quad L=-\sum_{t\ne pad}\log p(y_t)
```

Pretrained released checkpoints có lợi thế dữ liệu lớn; scratch model nhỏ không được so trực tiếp rồi gán gain cho architecture. Generation beam/length penalty và text normalization ảnh hưởng CER/WER. BPE không UNK mọi từ mới nhưng Unicode scripts coverage vẫn cần kiểm tra. Lab library-load bằng config scratch, không download checkpoint.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Image-to-text pretraining: vision encoder và causal text decoder](../../docs/assets/papers-v2/cvv2-086.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2109.10282#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo image patches/encoder và causal decoder có cross-attention. BPE output tokens khác các image patches; decoder BOS/EOS controls sequence length.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab VisionEncoderDecoderModel từ ViTConfig+GPT2Config nhỏ, forward labels có cross-attention. Đây là interface họ encoder-decoder để làm quen; config không phải checkpoint TrOCR paper.

Chạy: `python examples/cvv2/086-trocr.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from transformers import ViTConfig,ViTModel,GPT2Config,GPT2LMHeadModel,VisionEncoderDecoderModel
v=ViTModel(ViTConfig(image_size=32,patch_size=8,hidden_size=32,num_hidden_layers=1,num_attention_heads=4,intermediate_size=64))
c=GPT2Config(vocab_size=30,n_embd=32,n_layer=1,n_head=4,is_decoder=True,add_cross_attention=True,bos_token_id=1,eos_token_id=2,pad_token_id=0)
m=VisionEncoderDecoderModel(encoder=v,decoder=GPT2LMHeadModel(c));m.config.decoder_start_token_id=1;m.config.pad_token_id=0
out=m(pixel_values=torch.rand(1,3,32,32),labels=torch.tensor([[4,8,2]]))
assert torch.isfinite(out.loss)
print('scratch image-to-text loss:',out.loss.item())
```

## Câu hỏi và ablation cần tự trả lời

CER theo handwriting/printed và length; greedy vs beam same weights. So character/BPE tokenizer ở cùng target coverage, log truncation và EOS errors.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2109.10282)
- [PDF gốc](https://arxiv.org/pdf/2109.10282)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
