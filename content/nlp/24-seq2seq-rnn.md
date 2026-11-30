# Sequence generation: encoder–decoder RNN và attention

> NLP-24 · Generation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

InputsourceIDs, outputtargetIDs có độ dài khác. Ví dụ translation, transliteration hoặc sửa chuỗi. CóBOS/EOS/PAD; train dùng teacherforcing, inference phải tự sinh. Không cần LLM lớn để học kiến trúc này.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Encoder cuối chuỗi → fixed vector | Nén toàn source làm mất chi tiết khi câu dài. | Attention decoder nhìn mọi encoder states. |
| 2 | RNN attention | Từng targetstep tuần tự, không song song training hoàn toàn. | Transformer encoder-decoder. |
| 3 | Autoregressive decoder | Lỗi prefix có thể lan và beam đắt. | Kiểm tra greedy, length penalty, copy constraints theo task. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Sequence generation: encoder–decoder RNN và attention](../../docs/assets/diagrams/nlp-24.svg)

EncoderBiGRU/BiLSTM tạo memory[B,S,D]. Decoderstatequery attention lênmemory để cócontext, concat vớitargetembedding/state rồi ra vocabularylogits. AdditiveBahdanauattention dùngMLP score trênquery+key; dot-product dùng phép tích. Train target shift đúng, không cho decoder labelcùng vị trí làm input mà không shift. Code dưới minh họa một bước attention generation, không full trainloop/inference.

## 4. Loss, decoding và metric

TokenCE ignorePAD. Metric BLEU/chrF/CER/exactmatch theo đề, decodedtext không chứa specialtokens. Teacher-forced tokenaccuracy chưa đo exposureerror. Sourcepadding mask trướcsoftmax; attentiontoPAD làmcontext nhiễu.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/24-seq 2 seq-rnn.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
enc=nn.GRU(16,32,batch_first=True,bidirectional=True)
emb=nn.Embedding(40,16); dec=nn.GRU(16+64,32,batch_first=True)
query=nn.Linear(32,64); head=nn.Linear(32+64,40)
source=torch.tensor([[3,4,5,0],[6,7,8,9]])
memory,_=enc(emb(source)); state=torch.zeros(1,2,32)
scores=torch.einsum('bd,bsd->bs',query(state[0]),memory)
a=scores.masked_fill(source.eq(0),-1e9).softmax(-1)
ctx=torch.einsum('bs,bsd->bd',a,memory)
out,state=dec(torch.cat([emb(torch.tensor([1,1])),ctx],-1)[:,None],state)
z=head(torch.cat([out[:,0],ctx],-1))
loss=nn.functional.cross_entropy(z,torch.tensor([10,11])); loss.backward()
print(tuple(z.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Copybaseline hoặc editdistance rule cho task gầnidentity. Train smallGRU+attention trướcT 5 scratch nếu data ít. SocharvsBPE theo alphabet/outputconstraints. Chấmgreedy sau mỗiepoch để thấyend-to-end sớm.

## 7. Chẩn đoán failure mode

EOS quá sớm hoặc output lặp: kiểm tra shift, mask và length bias. Train loss thấp mà inference kém có thể do teacher forcing gap. Attention heatmap không chứng minh alignment đúng; cần kiểm tra output tự sinh trên dữ liệu chưa thấy.

## 8. Tự kiểm tra trước khi chuyển bài

Tại sao fixed-vector encoder khó với câu dài? Teacherforcing input và label lệch nhau đúng một token như thế nào?

## 9. Nguồn gốc và tài liệu chính thức

- [Bahdanau attention](https://arxiv.org/abs/1409.0473) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [PyTorch seq 2 seq tutorial](https://docs.pytorch.org/tutorials/intermediate/seq 2 seq_translation_tutorial.html) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.
