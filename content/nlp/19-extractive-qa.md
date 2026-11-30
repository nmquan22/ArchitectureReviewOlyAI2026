# Extractive QA: start/end head và context windows

> NLP-19 · QA · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Input(question,context), output đoạn con context hoặc no-answer theo task. Span thường được annotate bằng character offsets; sau tokenization tạo start/end token indices. Đáp án phải nằm trong context, không phải một class cố định và không cần sinh vocab autoregressive.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | CLS answer classification | Không biểu diễn đáp án span thay đổi. | Start/end token heads. |
| 2 | Start/end độc lập argmax | Có thể end<start hoặc đáp án quá dài. | Joint constrained decode với max answer length. |
| 3 | Context truncate | Đáp án ngoài window biến thành nhãn sai. | Sliding windows+stride và map về original offsets. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Extractive QA: start/end head và context windows](../../docs/assets/diagrams/nlp-19.svg)

Encoder[CLS]question[SEP]context[SEP]→Linear(D,2) cho mỗi token. Start/end logits[B,L]; mask question/PAD không làm candidate answer. Decode score(start,end)=s_start+e_end với end≥start và width≤W; so no-answer score nếu có. Sliding windows có overlap để đáp án ở biên được nhìn đủ; mọi window cùng example phải gom khi infer. Word/string.find không đủ khi câu trả lời xuất hiện lặp; dùng offset annotation đúng occurrence.

## 4. Loss, decoding và metric

CE start+CE end, thường trung bình; no-answer theo schema. Metric exact match và tokenF1 theo evaluator normalization cụ thể. Không dùng wordpieceF1 thay word/token metric đề. Code minh họa constrainedspan decode, không full dataset alignment.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/19-extractive-qa.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
h=torch.randn(2,8,32); logits=nn.Linear(32,2)(h)
s,e=logits.unbind(-1)
valid=torch.tensor([[0,0,0,1,1,1,1,0],[0,0,0,1,1,1,1,0]],dtype=torch.bool)
s=s.masked_fill(~valid,-1e9); e=e.masked_fill(~valid,-1e9)
score=s[:,:,None]+e[:,None,:]
i,j=torch.arange(8)[:,None],torch.arange(8)[None,:]
score=score.masked_fill((j<i)|(j-i>=4),-1e9)
idx=score.flatten(1).argmax(-1); start,end=idx//8,idx%8
assert (end>=start).all()
loss=nn.functional.cross_entropy(s,torch.tensor([3,4]))+nn.functional.cross_entropy(e,torch.tensor([4,6]))
loss.backward(); print(list(zip(start.tolist(),end.tolist())))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu short context và kiểm tra offset roundtrip. Với longcontext, ưu tiên slidingwindow hoặc retrieval trước model lớn. In số gold spans bị truncate; xem lỗi theo answer length. So sentence/question-only bias để phát hiện shortcut.

## 7. Chẩn đoán failure mode

EM0 nhưng tokenF1 khá: boundary/normalization. Model chọn question: context mask sai. Negative windows bị gán answer index0 nhưng schema index0 không phảiCLS: target bug.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao argmax start và end riêng có thể sai? Khi nào sliding window phải coi một window là no-answer?

## 9. Nguồn gốc và tài liệu chính thức

- [SQuAD](https://arxiv.org/abs/1606.05250) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [HF QA guide](https://huggingface.co/docs/transformers/tasks/question_answering) — Offset mappings, windows và target construction.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-qa](../../projects/nlp-qa/README.md) và chạy [notebook từng bước](../../projects/nlp-qa/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
