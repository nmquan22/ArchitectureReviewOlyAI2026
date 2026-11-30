# Linear-chain CRF: dự đoán cả chuỗi nhãn

> NLP-10 · Extraction · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

CRF nhận emissions[B,L,T], tags[B,L] và mask liên tục các token hợp lệ. Nó thêm score transition giữa hai nhãn liên tiếp. CRF không sửa tokenizer alignment và không tự có knowledge rằng I-LOC sauB-PER là sai nếu implementation không cấm transition đó.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Token CE độc lập | Nhãn từng token hợp lý riêng nhưng chuỗi vô lý. | CRF tối ưu probability toàn tag sequence. |
| 2 | CRF learned transitions | Có thể vẫn sinh BIO invalid nếu không hard constrain. | Viterbi với allowed transitions nếu task yêu cầu. |
| 3 | CRF tốt trên flat entities | Không mô hình nested hoặc quan hệ span. | Span/pair head khi cấu trúc bài toán phức tạp hơn. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Linear-chain CRF: dự đoán cả chuỗi nhãn](../../docs/assets/diagrams/nlp-10.svg)

Score(y,x)=tổng emissions_i[y_i]+transitions[y_i−1,y_i] cộng start/end. Negative log-likelihood=logsumexp score mọi sequence−score gold; forward DP tính O(LT²). Viterbi tìm sequence score cao nhất cùng complexity. PAD không là tag tham gia chain. Nếu first-piece labels có holes, không đưa mask rời rạc trực tiếp vào CRF thông thường: compact về word states liên tục trước. Tags−100 không hợp lệ cho torchcrf; thay dummy valid ID ở padded slots và mask chúng.

## 4. Loss, decoding và metric

Minimize −CRF log-likelihood, không cộng CE tự động nếu không có lý do. Decode dùng CRF.decode, không argmax emissions. Metric entity F1. Một CRF chỉ có transition ưu tiên mềm không đảm bảo BIO legality; distinction này cần nhớ khi báo cáo.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/10-crf.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torchcrf import CRF
emissions=torch.randn(2,4,5,requires_grad=True)
tags=torch.tensor([[1,2,0,0],[3,4,0,0]])
mask=torch.tensor([[1,1,1,1],[1,1,0,0]],dtype=torch.bool)
crf=CRF(5,batch_first=True)
loss=-crf(emissions,tags,mask=mask,reduction='mean')
loss.backward(); pred=crf.decode(emissions,mask=mask)
assert [len(x) for x in pred]==[4,2]
print(pred,float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

So Linear vs CRF cùng encoder/tokenization. In ví dụ invalid transition để biết có vấn đề thật. Nếu extraction lỗi chủ yếu span dài hoặc overlap, CRF có thể không giải đúng bottleneck. Tính costT² khi nhiều tags.

## 7. Chẩn đoán failure mode

Runtime−100: tags truyền vàoCRF chưa compact/mask. First timestep mask false thường không được library hỗ trợ. train loss tốt nhưng decode tệ: bạn dùng argmax thay Viterbi hoặc mask khác train.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao mask CRF không nên có holes từ continuation subwords? Learned transitions có đồng nghĩa BIO hard constraints không?

## 9. Nguồn gốc và tài liệu chính thức

- [BiLSTM-CRF](https://arxiv.org/abs/1508.01991) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [pytorch-crf docs](https://pytorch-crf.readthedocs.io/en/stable/) — batch_first, mask và decode.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-tagging](../../projects/nlp-tagging/README.md) và chạy [notebook từng bước](../../projects/nlp-tagging/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
