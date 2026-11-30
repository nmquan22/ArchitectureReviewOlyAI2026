# Speech–text unification qua discrete unit representation

> NLPV2 · 070/100 · Multilingual and discrete representation

## Vấn đề nghiên cứu

Speech frames và text tokens có length/granularity rất khác. Direct alignment khó tận dụng lượng lớn unpaired speech/text mà không chỉ ghép hai pretrained modules rời rạc.

## Vì sao phương pháp tiếp theo xuất hiện?

Speech/text separate pretraining→SpeechUT dùng hidden discrete units làm cầu nối speech-to-unit và unit-to-text, cùng masked unit modeling. Units là intermediate representation, không nhất thiết human phonemes.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Speech encoder maps audio features, unit encoder contextualize discrete unit sequences, text decoder sinh text. S2U alignment/CTC and unit-text tasks connect modalities; unit sequences từ pretrained acoustic clustering/quantization theo recipe. Fine-tuning ASR/ST dùng adapted paths, teacher discrete units là external resource cần ghi.

```math
L=L_{speech\to unit}+L_{masked-unit}+L_{unit\to text}
```

Unit inventory quality, duplication/run-length và domain/language mismatch ảnh hưởng bridge. Unpaired text không tự có units nếu không có conversion/model pipeline. Report pretraining resources và ASR WER vs ST BLEU riêng. Lab CTC speech→unit interface small synthetic, không fullSpeechUT.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Speech–text unification qua discrete unit representation](../../docs/assets/flows-v2/nlpv2-070.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Speech–text unification qua discrete unit representation](../../docs/assets/papers-v2/nlpv2-070.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2210.03730#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure2 có speech encoder, unit encoder và text decoder với pretrain/fine-tune paths khác nhau. Theo unit bridge thay vì nhầm discrete units là text tokenizer pieces.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab unit CTC alignment từ frame sequence và unit embeddings cho text-side input.

Chạy: `python examples/nlpv2/070-speechut.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
frames=torch.randn(9,1,16);head=nn.Linear(16,12);units=torch.tensor([3,4,4,7]);loss=nn.CTCLoss(blank=0)(head(frames).log_softmax(-1),units,torch.tensor([9]),torch.tensor([4]))
embed=nn.Embedding(12,24)(units);assert embed.shape==(4,24) and torch.isfinite(loss)
print('speech-unit loss / unit sequence:',loss.item(),tuple(embed.shape))
```

## Câu hỏi và ablation cần tự trả lời

Change unit vocabulary/clustering and compression; evaluate speech/text domain mismatch. Separate gain from extra audio, unit teacher and joint objectives.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2210.03730)
- [PDF gốc](https://arxiv.org/pdf/2210.03730)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
