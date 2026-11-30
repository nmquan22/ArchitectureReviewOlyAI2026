# Transformer encoder–decoder / T5 nhỏ: sinh chuỗi có điều kiện

> NLP-25 · Generation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Encoder đọc toàn source; decoder nhận target prefix và cross-attend vào encoder memory. T5 là một kiến trúc và recipe pretraining; T5 ForConditionalGeneration(config) là random model, khác from_pretrained. Dùng tokenizer của bạn với special IDs khớp config.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | RNN + attention | Target và source encoding còn tuần tự, khó tận dụng GPU. | Transformer encoder-decoder song song khi teacher forcing. |
| 2 | T5 scratch nhỏ | Chưa có tri thức ngôn ngữ, generation cần đủ paired data. | Giảm vocab/model hoặc chọn head structured nếu output đơn giản. |
| 3 | Text-to-text mọi task | Linh hoạt nhưng format và decoding tốn compute. | So candidate/span heads với constrained generation. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Transformer encoder–decoder / T5 nhỏ: sinh chuỗi có điều kiện](../../docs/assets/diagrams/nlp-25.svg)

Encoder self-attention bidirectional, decoder self-attention causal, decoder cross-attention có query từ target và K/V từ source memory. Training với labels: library T5 tự shift-right, thường PAD làm decoder_start_token_id; EOS ID riêng. PAD trong labels phải đổi−100, nhưng input_ids vẫn dùng PAD thật. Không tự shift thêm lần nữa nếu library đã shift. Inference encoder tính một lần, decoder lặp cho tới EOS; KV cache giảm tính K/V prefix.

## 4. Loss, decoding và metric

CE mỗi target token, ignore−100. So exact match/chrF/BLEU hay structured metric đúng task. Structured extraction còn cần parser/schema/string constraints, không chỉ perplexity. Length normalization và beam được tune trên val. Code dùng tiny config và data giả để kiểm tra forward/backward/generate.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/25-t5-encoder-decoder.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from transformers import T5Config,T5ForConditionalGeneration
cfg=T5Config(vocab_size=50,d_model=32,d_ff=64,num_layers=1,
    num_decoder_layers=1,num_heads=4,pad_token_id=0,eos_token_id=2,
    decoder_start_token_id=0)
m=T5ForConditionalGeneration(cfg)
src=torch.tensor([[5,6,2,0],[7,8,9,2]])
labels=torch.tensor([[10,11,2,-100],[12,13,14,2]])
out=m(input_ids=src,attention_mask=src.ne(0),labels=labels)
out.loss.backward(); m.eval()
with torch.inference_mode(): pred=m.generate(input_ids=src,attention_mask=src.ne(0),max_new_tokens=5)
assert pred.shape[0]==2
print(float(out.loss.detach()),pred.tolist())
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Nếu task gần character mapping/cipher, thử char encoder-decoder nhỏ trước. Với translation, vocab 2 k–8k tùy data, D128–256,2–4 layers là khoảng khởi đầu để benchmark. Giữ thời gian cho validation autoregressive vì generation có thể là bottleneck.

## 7. Chẩn đoán failure mode

Mất EOS: config/tokens mismatch. Labels PAD chưa mask làm model học sinh PAD. Nếu from_pretrained được gọi để “load architecture” là đã tải weights; dùng config constructor trong scratch mode.

## 8. Tự kiểm tra trước khi chuyển bài

T5 labels đã shift tự động thì bạn có nên shift lần nữa không? Cross-attention K/V đến từ đâu?

## 9. Nguồn gốc và tài liệu chính thức

- [T5](https://arxiv.org/abs/1910.10683) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [T5 API](https://huggingface.co/docs/transformers/model_doc/t5) — Config, labels shift và generation.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
