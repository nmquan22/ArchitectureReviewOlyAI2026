# Adaptive retrieval và self-reflection tokens

> NLPV2 · 027/100 · Retrieval and knowledge access

## Vấn đề nghiên cứu

Luôn retrieve có thể thêm noise khi câu hỏi không cần knowledge; luôn generate từ memory dễ hallucinate. Sau retrieval vẫn cần đánh giá relevance, support và answer utility.

## Vì sao phương pháp tiếp theo xuất hiện?

Fixed RAG pipeline → Self-RAG học reflection tokens điều khiển retrieve/critique. Generator được train dùng tokens về retrieval need, passage relevance, support và utility; inference có thể score các branches với những judgments này.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Critic tạo annotations/reflection tokens cho training data. Generator học sinh text cùng control/reflection tokens; khi retrieve cần evidence, nhiều passages mở candidate segments. Segment-level scoring kết hợp generation probability và reflection scores, rồi tiếp tục theo branch tốt. Self-assessment được học từ data, không tự là verifier chân lý độc lập.

```math
S(y,z)=\log p(y|x,z)+w_r s_{rel}+w_s s_{support}+w_u s_{utility}
```

Training cost, critic quality và inference branching khác baseline RAG. Critique tokens có thể miscalibrated hoặc đồng ý hallucination của generator. Report task accuracy, citation precision/recall và retrieval frequency/cost. Không chọn weights trên test, không coi lexical overlap với evidence là entailment.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Adaptive retrieval và self-reflection tokens](../../docs/assets/papers-v2/nlpv2-027.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2310.11511#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo retrieve decisions và các reflection tokens qua từng segment, tách training critic với inference generator. Hình không chỉ là “LLM tự suy nghĩ thêm một lần”.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab segment reranking kết hợp relevance/support/utility probabilities; weights toy chỉ minh họa decision trade-off.

Chạy: `python examples/nlpv2/027-self-rag.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logp=torch.tensor([-1.2,-1.0,-1.5]);rel=torch.tensor([.9,.3,.95]);sup=torch.tensor([.8,.1,.99]);util=torch.tensor([.7,.9,.8])
score=logp+.5*rel.log()+sup.log()+.2*util.log()
best=int(score.argmax());assert best!=1
print('selected supported branch:',best)
```

## Câu hỏi và ablation cần tự trả lời

Ablate từng reflection score ở same retrieved corpus; calibrate support score trên human-labeled set. Đo quality–retrieval cost curve, kiểm tra contradictory/outdated evidence.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2310.11511)
- [PDF gốc](https://arxiv.org/pdf/2310.11511)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
