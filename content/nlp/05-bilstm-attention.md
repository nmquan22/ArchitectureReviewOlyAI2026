# RNN → LSTM/GRU → BiLSTM + attention pooling

> NLP-05 · Encoder · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Sequence encoder giữ thứ tự, trả hidden từng token[B,L,2H] nếu bidirectional. Classification cần pooling; tagging dùng head ở từng token. LSTM output toàn chuỗi khác h_n của layer/direction cuối, một khác biệt dễ gây lỗi code.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | RNN tanh | Gradient qua nhiều timestep khó giữ thông tin dài. | LSTM gates/cell state hoặc GRU gates. |
| 2 | LSTM một chiều | Tagging có thể cần ngữ cảnh phía sau. | BiLSTM ghép forward/backward. |
| 3 | BiLSTM + last state | Thông tin quan trọng ở giữa bị nén. | Attention pooling có mask hoặc transformer khi cần tương tác xa song song. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc RNN → LSTM/GRU → BiLSTM + attention pooling](../../docs/assets/diagrams/nlp-05.svg)

LSTM có input/forget/output gates; cell state giữ đường cập nhật có kiểm soát. Bidirectional đọc toàn câu theo hai hướng, phù hợp encoder khi đã có toàn input, không dùng trực tiếp để sinh autoregressive tránh nhìn tương lai. pack_padded_sequence giúp RNN bỏ padding; lengths phải ở CPU theo API thông dụng. h_n có shape[num_layers×directions,B,H]. Với BiLSTM, output[:,-1] không bằng ghép hai final states đúng nếu có padding.

## 4. Loss, decoding và metric

CE sentence head hoặc token CE có mask. Attention scores masked trước softmax, rồi weighted sum. Các sequence length0 cần xử lý riêng. Không đánh giá chỉ loss nếu class imbalance mạnh. Recurrent dropout của nn.LSTM áp dụng giữa layers, không có tác dụng như kỳ vọng khi num_layers1.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/05-bilstm-attention.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
ids=torch.tensor([[2,3,4,5],[6,7,0,0]]); lengths=torch.tensor([4,2])
emb=nn.Embedding(30,16,padding_idx=0)
rnn=nn.LSTM(16,24,batch_first=True,bidirectional=True)
score=nn.Linear(48,1); head=nn.Linear(48,3)
packed=pack_padded_sequence(emb(ids),lengths,batch_first=True,enforce_sorted=False)
h,_=rnn(packed); h,_=pad_packed_sequence(h,batch_first=True,total_length=4)
a=score(h).squeeze(-1).masked_fill(ids.eq(0),-1e9).softmax(-1)
z=head((h*a[...,None]).sum(1))
loss=nn.functional.cross_entropy(z,torch.tensor([0,1])); loss.backward()
print(tuple(h.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

BiLSTM hidden128–256 là baseline tốt để luyện. So packed last states, mean pooling và attention pooling. Tăng max_length nếu lỗi do truncation, không chỉ tăng hidden. Benchmark tokens/s vì RNN tuần tự có thể thua transformer nhỏ trên GPU.

## 7. Chẩn đoán failure mode

Prediction thay khi pad thêm: pack/mask sai. Runtime device lengths: đưa lengths về CPU. Chọn nhầm forward/backward state có thể làm classifier bỏ mất một hướng.

## 8. Tự kiểm tra trước khi chuyển bài

output, h_n và c_n khác nhau thế nào? BiLSTM có được nhìn future target khi làm decoder không?

## 9. Nguồn gốc và tài liệu chính thức

- [PyTorch sequence tutorial](https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html) — RNN/attention và chuỗi.
- [BiLSTM-CRF](https://arxiv.org/abs/1508.01991) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
