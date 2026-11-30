# Decoding: greedy → beam → constraints và ensemble xác suất

> NLP-27 · Generation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Model cho distribution token tiếp; decoder chọn một output sequence. Greedy chọn local max, beam giữB prefixes, sampling dùng ngẫu nhiên. Tối đa likelihood model không đồng nhất tối đa metric hoặc correctness của task.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Greedy | Bỏ lỡ prefix ban đầu kém nhưng sequence tổng tốt. | Beam search giữ nhiều đường đi. |
| 2 | Beam lớn | Tốn compute, length bias hoặc generic outputs có thể tệ hơn. | Length penalty và constraints theo schema. |
| 3 | Nhiều models | Ensemble chỉ đúng khi vocab/token semantics và prefix khớp. | Average distributions tại cùng prefix rồi decode chung. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Decoding: greedy → beam → constraints và ensemble xác suất](../../docs/assets/diagrams/nlp-27.svg)

Beam giữ tổng log-prob sequence, expand và chọn topB toàn cục với EOS handling. Length penalty đổi ranking nên cần tune. Ensemble arithmetic mean probabilities khác mean logits rồi softmax và khác mean log-probs geometric mean. Nếu tokenizer/vocab khác, không average output index trực tiếp; dùng sequence-level rerank hoặc map representation phù hợp. Schema constraints mask token không hợp lệ trước normalize; không dùng rule nhìn GT.

## 4. Loss, decoding và metric

Decoding không thay training loss, nhưng thay metric/inference time. Với extraction, constrain output spans về substrings của input, category vàoontology và formatJSON hợp lệ. Không dùng top-k sampling cho task exact output chỉ vì có nhiều options, trừ khi có reranker/expected benefit được đo.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/27-decoding-ensemble.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
# Hai models cùng vocab; tính mixture tại đúng cùng prefix.
a=torch.tensor([[2.,1.,-1.,0.]])
b=torch.tensor([[.5,2.,-1.,0.]])
p=(a.softmax(-1)+b.softmax(-1))/2
allowed=torch.tensor([[1,1,0,1]],dtype=torch.bool)
p=p*allowed; p=p/p.sum(-1,keepdim=True)
next_token=p.argmax(-1)
assert p[0,2]==0 and torch.allclose(p.sum(-1),torch.ones(1))
print('mixture',p.tolist(),'next',next_token.tolist())
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Chạygreedy, beam2/4 trên frozen checkpoints và cùngval. Chỉ ensemble models lỗi bổ sung, đo ensemblegain trước train thêmseed. Budget generation có thể lớn hơn training prediction classifier; profile tokens/s. Output formats cần validation tự động.

## 7. Chẩn đoán failure mode

Beam thua greedy: score/model bias hoặc length penalty, không phải beam code luôn sai. Ensemble giảm điểm: class/vocab mapping sai hoặc model yếu/quá tương quan. Constraint loại luônGT: grammar/copy candidate generation thiếu.

## 8. Tự kiểm tra trước khi chuyển bài

Average logits và average probabilities có giống nhau không? Vì sao model dùng tokenizer khác không thể ensemble từng index vocab?

## 9. Nguồn gốc và tài liệu chính thức

- [GNMT decoding](https://arxiv.org/abs/1609.08144) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [HF generation strategies](https://huggingface.co/docs/transformers/generation_strategies) — Greedy, beam và decoding configuration.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
