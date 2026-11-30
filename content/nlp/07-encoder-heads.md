# Encoder gắn head: sentence, multi-label, regression và token

> NLP-07 · Task heads · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Một encoder cho hidden[B,L,D], còn head quyết định đối tượng dự đoán. Sentence single-label→[B,C]; multi-label→[B,C] độc lập; regression→[B,K] số thực; token tagging→[B,L,C]. Không phải mọi NLP task đều chỉ cần lấy CLS rồi Linear.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | CLS + softmax mọi bài | Ép nhiều nhãn/continuous values thành một lớp làm sai bài toán. | Chọn head theo cấu trúc output. |
| 2 | Head đúng nhưng pooling chung | Target cụ thể/aspect có thể bị loãng. | Span/target pooling hoặc input pair condition. |
| 3 | Nhiều task heads | Loss scale khác nhau làm một task áp đảo. | Mask missing labels và tune loss weights trên val. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Encoder gắn head: sentence, multi-label, regression và token](../../docs/assets/diagrams/nlp-07.svg)

Linear là projection cuối chứ không phải toàn bộ reasoning. Sentence pooling gom toàn câu; token head giữ L; span head gom start/end/interior; pair head trộn hai span; candidate head score tập đáp án thay đổi. Classification logits không cần softmax trước CE. Regression có thể bounded sigmoid nếu range thật hữu hạn, nhưng saturation gần biên ảnh hưởng gradient. Multi-label cần float targets; classes không cạnh tranh softmax.

## 4. Loss, decoding và metric

CE cho exclusive labels, BCEWithLogits cho independent labels, MSE/Huber cho continuous. Metric tương ứng accuracy/F1, per-class F1/AP, RMSE/MAE/correlation theo đề. MSE trên VA chưa tính extraction đúng; cần evaluator structured cho DimASTE/DimASQP.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/07-encoder-heads.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
h=torch.randn(2,6,32)
sentence=nn.Linear(32,3)(h.mean(1))
token=nn.Linear(32,5)(h)
reg=nn.Linear(32,2)(h.mean(1))
loss=nn.functional.cross_entropy(sentence,torch.tensor([0,2]))
loss=loss+nn.functional.binary_cross_entropy_with_logits(sentence,
    torch.tensor([[1.,0.,1.],[0.,1.,0.]]))
loss=loss+nn.functional.smooth_l1_loss(reg,torch.tensor([[2.,3.],[4.,5.]]))
loss.backward()
assert token.shape==(2,6,5)
print('sentence',tuple(sentence.shape),'token',tuple(token.shape),'reg',tuple(reg.shape))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu một head đơn giản phù hợp output, kiểm tra loss với label toy biết đúng. So CLS với masked mean cho sentence; thêm target span pooling khi task hỏi một aspect cụ thể. Đừng thêm decoder tự sinh khi output chỉ là một nhãn class cố định.

## 7. Chẩn đoán failure mode

Broadcast MSE[B,1] với target[B] có thể ra[B,B] vô tình. Token accuracy quá cao có thể vì lớpO. Multi-label all-zero prediction cho accuracy đẹp nhưng F1 vô dụng.

## 8. Tự kiểm tra trước khi chuyển bài

Trong QA chọn vật thể, vì sao candidate scoring có thể đúng hơn fixed-class CLS? Regression cần kiểm tra shape nào để tránh broadcast?

## 9. Nguồn gốc và tài liệu chính thức

- [Transformers: BERT API](https://huggingface.co/docs/transformers/model_doc/bert) — BertConfig và model(config) khởi tạo ngẫu nhiên, không tải checkpoint.
- [BERT paper](https://arxiv.org/abs/1810.04805) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
