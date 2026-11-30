# Fine-grained factuality qua atomic facts và evidence

> NLPV2 · 098/100 · Language science and grounded evaluation

## Vấn đề nghiên cứu

Long-form answer chứa nhiều facts, nên binary correctness của toàn câu trả lời quá thô. ROUGE hoặc semantic similarity không kiểm tra từng claim có được nguồn hỗ trợ hay không.

## Vì sao phương pháp tiếp theo xuất hiện?

FActScore tách answer thành atomic facts, truy xuất knowledge và kiểm tra support từng fact. Decomposer và verifier là các mô hình riêng có sai số, không phải ground truth tự động.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Atomic fact extraction chia thành statements kiểm chứng độc lập. Retrieve evidence trong knowledge base đã chỉ định rồi classify supported/unsupported. Score là phần facts được hỗ trợ trên các facts model đã sinh, không tự bao gồm recall những gì câu hỏi cần. Cần disambiguate entity và thời gian; abstention/empty answer phải có policy để tránh game precision.

```math
\operatorname{FActScore}=\frac1N\sum_{i=1}^N\mathbf1[\operatorname{Support}(a_i,\mathcal K)]
```

Decomposer bỏ facts khó sẽ làm score tăng giả. Verifier errors tương quan có thể gây bias; knowledge base thiếu fact không luôn chứng minh fact false. Human audit decomposition và support agreement là cần thiết, cùng coverage/informativeness để không thưởng câu trả lời ngắn nhưng thiếu nội dung.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Fine-grained factuality qua atomic facts và evidence](../../docs/assets/flows-v2/nlpv2-098.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Fine-grained factuality qua atomic facts và evidence](../../docs/assets/papers-v2/nlpv2-098.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2305.14251#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình paragraph tới atomic facts và support markers. Denominator là generated atomic facts, không phải toàn bộ thông tin lẽ ra answer cần có.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab factual precision và ví dụ một-fact answer có precision cao nhưng chưa đo coverage.

Chạy: `python examples/nlpv2/098-factscore.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
supported=torch.tensor([1.,1.,0.,1.,0.]);score=supported.mean();short=torch.tensor([1.]).mean()
assert short>score
print('fullanswer factualprecision:',score.item(),'singlefactanswer:',short.item(),'coverage must be measured separately')
```

## Câu hỏi và ablation cần tự trả lời

Audit decomposer/verifier trên human labels; cùng answer so các knowledge bases. Báo abstention, coverage và precision; stress câu nhiều clauses.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2305.14251)
- [PDF gốc](https://arxiv.org/pdf/2305.14251)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
