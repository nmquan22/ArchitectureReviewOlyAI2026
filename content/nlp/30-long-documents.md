# Văn bản dài: truncation → sliding windows → hierarchical encoder

> NLP-30 · Long context · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Văn bản vượt context limit. Nhãn có thể cho toàn document hoặc span local; chiến lược window aggregation phải theo task. Không mặc định lấy 512 token đầu vì evidence có thể nằm cuối. Cần đo length và evidenceposition.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Head truncation | Bỏ evidence ở giữa/cuối. | Head+tail hoặc sliding windows có overlap. |
| 2 | Window independent | Label document có thể không đúng cho từngwindow. | Multiple-instance/hierarchical pooling thay vì replicate nhãn mù quáng. |
| 3 | Hierarchical encoder | Giữchunkcontext nhưng mất tokeninteraction xuyênchunk. | Chunk overlap, routing hoặc sparse attention khi thực sự cần. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

Chunk encoder dùng chung tạo [B,M,D]; document encoder GRU/Transformer xử lý M chunk vectors hoặc attention pooling. PAD chunks cần mask. Với nhãn positive chỉ xuất hiện trong một chunk, mean pooling có thể làm loãng; max/attention/MIL là các hướng cần thử trên validation.

NER cần xử lý span bị cắt ở biên bằng overlap và merge trên original offsets, không dùng aggregation kiểu document classification. Tổng token budget là số chunks × chunk length. Caching chunk features giảm chi phí nhưng nếu detach thì encoder không còn được cập nhật qua document loss.

## 4. Loss, decoding và metric

Document CE/BCE sau aggregation; không đánh giá window accuracy thay document metric. QA/NER dùng span metric sau merge. Báo performance theo length và tổng inference cost. Đếm target/evidence bị truncate để biết upper bound của pipeline.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/30-long-documents.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
chunks=torch.randn(2,5,32)
valid=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
attn=nn.Linear(32,1)(chunks).squeeze(-1).masked_fill(~valid,-1e9)
a=attn.softmax(-1)
doc=(chunks*a[...,None]).sum(1)
z=nn.Linear(32,3)(doc)
loss=nn.functional.cross_entropy(z,torch.tensor([0,2])); loss.backward()
assert torch.allclose(a[0,3:],torch.zeros(2))
print(tuple(doc.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Baseline head+tail rẻ, sau đó sliding windows + pooling. So attention với max/mean trong khi giữ encoder. Chunk encoder nhỏ và caching có thể hữu ích nếu encoder đã được học hợp lệ; freeze encoder ngẫu nhiên không cung cấp representation có nghĩa.

## 7. Chẩn đoán failure mode

Windows cùng document nằm ở train và val tạo leakage. Prediction đổi theo số PAD chunks nghĩa là mask hoặc pooling sai. NER entities bị nhân đôi ở vùng overlap do merge chưa deduplicate; giữ offsets ảnh gốc/text gốc để xử lý.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao gán document label cho mọi window có thể là label noise? Khi NER dùng overlap phải merge ở đơn vị nào?

## 9. Nguồn gốc và tài liệu chính thức

- [Longformer](https://arxiv.org/abs/2004.05150) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Transformers: BERT API](https://huggingface.co/docs/transformers/model_doc/bert) — BertConfig và model(config) khởi tạo ngẫu nhiên, không tải checkpoint.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
