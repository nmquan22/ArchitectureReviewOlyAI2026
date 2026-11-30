# Decoder-only từ đầu: causal loss, prompt masking và KV cache

> NLP-26 · Generation · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Dữ liệu dạng prompt + answer + EOS. Causal model dự đoán token tiếp từ prefix. Nếu chỉ muốn học output answer, labels của prompt có thể−100; attention vẫn nhìn prompt. Loss masking khác attention masking: che loss không có nghĩa token không tham gia context.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Encoder + fixed class head | Không sinh output độ dài thay đổi. | Causal LM dùng vocab head ở từng timestep. |
| 2 | Decoder-only conditional generation | Mọi input/target chung một context, input dài tốn tokens. | So encoder-decoder hoặc structured head theo task. |
| 3 | Generation không cache | Mỗi step tính lại prefix dư thừa. | KV cache lưu K/V lớp trước cho token đã xử lý. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Decoder-only từ đầu: causal loss, prompt masking và KV cache](../../docs/assets/diagrams/nlp-26.svg)

Training logits[B,L,V] với causal mask, label shift một bước do library CausalLM thực hiện. Token ở vị trí t không thấy token t+1; labels dự đoán next token. Khi inference cache hợp lệ và cùng prefix, token cũ không cần tính lại hidden; tính query/K/V cho token mới ở từng layer và attend tới cache. Cache là tensor trung gian, không phải model weights pretrained. Không dùng cache training thường xuyên vì memory và gradient needs khác inference.

## 4. Loss, decoding và metric

CE causal ignore−100. EOS stopping là decoding rule, không phải model biết trả lời xong theo một cơ chế khác. Evaluate actual generated answer/structure. Với scratch và ít data, decoder-only không tự có khả năng reasoning như LLM pretrained.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/26-decoder-only.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from transformers import GPT2Config,GPT2LMHeadModel
cfg=GPT2Config(vocab_size=40,n_positions=32,n_embd=32,n_layer=1,
    n_head=4,bos_token_id=1,eos_token_id=2,pad_token_id=0)
m=GPT2LMHeadModel(cfg)
ids=torch.tensor([[1,5,6,7,8,2]])
labels=ids.clone(); labels[:,:3]=-100 # prompt không chịu LM loss
out=m(input_ids=ids,labels=labels); out.loss.backward()
m.eval()
with torch.inference_mode():
    pre=m(input_ids=ids[:,:3],use_cache=True)
    step=m(input_ids=ids[:,3:4],past_key_values=pre.past_key_values,use_cache=True)
assert step.logits.shape==(1,1,40)
print(float(out.loss.detach()),tuple(step.logits.shape))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Thử nhỏ khi task output sinh chuỗi thật. Với SpartQA candidate selection, ưu tiên head theo candidate trước. Nếu so decoder-only với encoder-decoder, giữ tổng parameters và budget, báo sequence lengths/tokenization. Greedy trước beam để debug.

## 7. Chẩn đoán failure mode

Model copy prompt: labels/masking hoặc dataset lỗi. Token đầu answer không được supervise: shift sai vị trí. Left/right padding và position IDs khi batched generation cần đọc API model cụ thể.

## 8. Tự kiểm tra trước khi chuyển bài

Prompt labels−100 và attention mask0 khác nhau thế nào? KV cache lưu hidden states hay K/V của từng layer?

## 9. Nguồn gốc và tài liệu chính thức

- [HF causal LM guide](https://huggingface.co/docs/transformers/tasks/language_modeling) — Causal loss và labels.
- [Transformer](https://arxiv.org/abs/1706.03762) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
