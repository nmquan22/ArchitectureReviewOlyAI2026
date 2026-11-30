# Causal localization trong network qua corruption và restoration

> NLPV2 · 089/100 · Forensics, privacy and interpretability

## Vấn đề nghiên cứu

Probe cho biết hidden state chứa thông tin, nhưng chưa cho biết thành phần đó có vai trò nhân quả trong việc truy hồi fact. Cần can thiệp activations dưới một đối chứng có kiểm soát.

## Vì sao phương pháp tiếp theo xuất hiện?

Causal tracing trong ROME so clean run, corrupted run và run khôi phục một phần activations sạch. Độ phục hồi answer probability giúp định vị nơi can thiệp ảnh hưởng hành vi, không chứng minh fact chỉ được lưu tại một điểm.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Lưu activations của clean input, làm nhiễu subject embeddings để giảm xác suất đáp án, rồi chép lại hidden state sạch tại layer/token được chọn và chạy tiếp phần sau. Lặp theo vị trí để tạo recovery heatmap. Corruption, patch window và noise magnitude đều định nghĩa thí nghiệm; MLP/attention patterns quan sát được phải kiểm tra qua nhiều facts và models.

```math
IE_{l,t}=P(y^*|\operatorname{corrupt},\operatorname{restore}(h_{l,t}^{clean}))-P(y^*|\operatorname{corrupt})
```

Patch có thể tạo states ngoài phân bố tự nhiên. Noise/resampling corruption khác nhau có thể cho kết luận khác; cần controls ngẫu nhiên và nhiều examples. Phục hồi bằng cách thay cả một layer là sanity check quá dễ, chưa phải chứng minh localization tốt.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Causal localization trong network qua corruption và restoration](../../docs/assets/flows-v2/nlpv2-089.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Causal localization trong network qua corruption và restoration](../../docs/assets/papers-v2/nlpv2-089.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2202.05262#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo ba runs clean, corrupt và restore; heatmap đo thay đổi hành vi sau can thiệp, không chỉ similarity giữa vectors.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab forward hook thay activation của MLP nhỏ bằng clean activation. Đây là sanity check cho thao tác patch, không phân tích fact trong LLM.

Chạy: `python examples/nlpv2/089-causal-tracing.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
model=nn.Sequential(nn.Linear(8,16),nn.ReLU(),nn.Linear(16,4));x=torch.randn(1,8);clean=model[1](model[0](x)).detach();base=model(x)
hook=model[1].register_forward_hook(lambda m,inp,out:clean)
restored=model(x+torch.randn_like(x));hook.remove()
assert torch.allclose(base,restored)
print('activationpatchrestoredoutput:',tuple(restored.shape))
```

## Câu hỏi và ablation cần tự trả lời

Thay corruption và patch window, dùng random-position controls. Báo phân bố recovery qua nhiều facts/relations thay vì chọn một heatmap đẹp.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2202.05262)
- [PDF gốc](https://arxiv.org/pdf/2202.05262)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
