# Aspect và opinion extraction: hai BIO streams chưa đủ linking

> NLP-14 · ABSA · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Output tập aspect spans và opinion spans. Nếu cần các cặp(A,O), nhiệm vụ thêm linking. “Food is great and cheap; service is slow” có một aspect đi với nhiều opinions; không ghép theo zip hai danh sách vì cardinality khác nhau.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Một BIO stream | Aspect/opinion có thể cần role riêng và overlap. | Hai tag heads hoặc span-role classification. |
| 2 | Hai tập spans độc lập | Không biết opinion nào thuộc aspect nào. | Pair head hoặc table linking. |
| 3 | Pipeline link | Boundary sai làm pair mất trước linking. | Joint training hoặc span candidate recall cao. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Aspect và opinion extraction: hai BIO streams chưa đủ linking](../../docs/assets/diagrams/nlp-14.svg)

Shared encoder hidden[B,L,D], aspect head và opinion head trả[B,L,T]. Decode spans rồi tạo mọi pair candidates, dùng pair MLP/BCE. BIO streams chia sẻ encoder nhưng không tự trao đổi pair identity. Nếu một token vừa aspect vừa opinion theo annotation, một multi-class BIO stream không biểu diễn đủ, hai heads linh hoạt hơn. Token-level overlapping label không đồng nghĩa liên kết đúng giữa những spans.

## 4. Loss, decoding và metric

L=La+Lo+λlinkLlink với masks theo supervision. Chấm aspect F1, opinion F1 và pair F1 riêng. Pair end-to-end chỉ đúng khi cả hai spans và liên kết đúng. Gold spans có thể dùng làm diagnostic, không thay output thật khi báo score.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/14-aspect-opinion-extraction.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
h=torch.randn(2,8,32)
a_head,o_head=nn.Linear(32,3),nn.Linear(32,3)
a,o=a_head(h),o_head(h)
ya=torch.tensor([[0,1,2,0,0,0,0,0],[0,0,1,0,0,0,0,0]])
yo=torch.tensor([[0,0,0,0,1,0,0,0],[0,0,0,0,0,1,2,0]])
loss=nn.functional.cross_entropy(a.flatten(0,1),ya.flatten())
loss+=nn.functional.cross_entropy(o.flatten(0,1),yo.flatten())
loss.backward(); assert a.shape==o.shape==(2,8,3)
print(float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Đầu tiên hai tag heads để biết boundary difficulty. Sau đó pair classifier dùng predicted spans; đối chiếu gold-span upper bound. Hard negatives là opinions gần aspect nhưng thuộc aspect khác, rất hữu ích hơn random pair dễ.

## 7. Chẩn đoán failure mode

Extraction tốt linking tệ: cần relation modeling, không nhất thiết thêmCRF. Dataset có implicit aspect thì BIO không có token để đánh dấu; thêmNULL candidate. Không loại null/empty entries chỉ vì string rỗng nếu schema dùng chúng.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao zip(aspects,opinions) sai khi một aspect có hai opinions? Hai BIO heads đã giải quyết linking chưa?

## 9. Nguồn gốc và tài liệu chính thức

- [GTS](https://aclanthology.org/2020.findings-emnlp.234/) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [DimABSA: đặc tả chính thức](https://dimabsa.github.io/DimABSA2026/) — Nguồn chuẩn cho schema, thang VA và evaluator; dùng scorer của ban tổ chức khi chấm thật.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-tagging](../../projects/nlp-tagging/README.md) và chạy [notebook từng bước](../../projects/nlp-tagging/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
