# Candidate QA và SpartQA: chọn vật thay vì sinh token vocab

> NLP-20 · QA · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Spatial QA có thể hỏi yes/no, relation hoặc chọn vật/candidate. Tập candidates có thể thay đổi từng câu; cần head theo loại câu hỏi. Đừng assume mirror SpartQA của bạn có cùng mọi output type với dataset gốc; đọc schema trước.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Một fixed softmax cho mọi câu | Object names thay đổi không nằm trong label vocab cố định. | Score candidate entity hoặc pointer tới context spans. |
| 2 | Candidate text mean | Không liên kết với mention trong story và quan hệ không gian. | Question-conditioned entity pooling/cross-attention. |
| 3 | Candidate scoring | Multi-hop vẫn khó dù output đúng formulation. | Entity relation graph hoặc reasoning blocks khi error analysis ủng hộ. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Candidate QA và SpartQA: chọn vật thay vì sinh token vocab](../../docs/assets/diagrams/nlp-20.svg)

Encoder(story,question) trả token states, gather các mention của từng entity rồi pool thành[B,M,D]. Question vector làmquery; score_i=MLP([q,e_i,q⊙e_i,…]). Mask padded candidates trước softmax. Candidate order không nên là shortcut: shuffle train và đảo order khi kiểm thử tính equivariance. Yes/no dùng 3 class nếu task cóunknown, không ép thành binary khi annotation chounknown. Một encoder có thể có nhiềuhead routes theo question type.

## 4. Loss, decoding và metric

CE nếu chọn một object, BCE nếu chọn nhiều objects. Candidate recall cần đo trước accuracy: entity chưa được tạo thành candidate thì không chọn được. Không cần LMhead vocab chỉ để xuất tên vật đã có trong input; map candidate ID về original answer string.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/20-candidate-qa-spartqa.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
q=torch.randn(2,32); entities=torch.randn(2,4,32)
valid=torch.tensor([[1,1,1,0],[1,1,0,0]],dtype=torch.bool)
q=q[:,None].expand(-1,4,-1)
feat=torch.cat([q,entities,q*entities,(q-entities).abs()],-1)
score=nn.Sequential(nn.Linear(128,32),nn.ReLU(),nn.Linear(32,1))(feat).squeeze(-1)
score=score.masked_fill(~valid,-1e9)
loss=nn.functional.cross_entropy(score,torch.tensor([2,0])); loss.backward()
assert valid.gather(1,score.argmax(-1,keepdim=True)).all()
print(score.argmax(-1).tolist(),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Giữ encoder baseline, thay fixedlabelhead bằngcandidatehead khi output yêu cầu. Ablation candidate attention, pairrelation features và graph reasoning riêng. Đánh giá theo question type, số hops và số candidates, tránh chỉ điểm tổng.

## 7. Chẩn đoán failure mode

Prediction đổi khi reorder candidates mà không đổi semantics: order leak hoặc positional candidates không phù hợp. Yes/no tốt object selection kém: entity extraction/mapping. Không được dùng GT relation graph lúc test nếu đề không cung cấp.

## 8. Tự kiểm tra trước khi chuyển bài

Object selection có bắt buộc LM head không? Tại sao candidate order cần được kiểm tra bằng permutation?

## 9. Nguồn gốc và tài liệu chính thức

- [SpartQA](https://arxiv.org/abs/2104.05832) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Transformers: BERT API](https://huggingface.co/docs/transformers/model_doc/bert) — BertConfig và model(config) khởi tạo ngẫu nhiên, không tải checkpoint.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-candidates](../../projects/nlp-candidates/README.md) và chạy [notebook từng bước](../../projects/nlp-candidates/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
