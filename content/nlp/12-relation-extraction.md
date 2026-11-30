# Relation extraction: entity markers, span pairs và biaffine heads

> NLP-12 · Extraction · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Input text và hai entity spans hoặc text cần joint entity+relation extraction. Output quan hệ có hướng nhưA-left-of-B, works-for hoặc aspect-opinion link. Nếu entities không được cho sẵn thì evaluation phải tính cả lỗi entity, không chỉ relation trên gold spans.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | CLS sentence classifier | Không biết relation đang hỏi cặp nào trong nhiều entity. | Entity markers hoặc span pair pooling. |
| 2 | Pair MLP | Mỗi pair xử lý độc lập, số pairO(M²). | Biaffine hoặc shared pair tensor, prune candidates. |
| 3 | Pipeline NER→RE | NER lỗi lan truyền sang relation. | Joint extraction với shared encoder và hard negatives. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Relation extraction: entity markers, span pairs và biaffine heads](../../docs/assets/diagrams/nlp-12.svg)

Entity embedding eA,eB từ endpoints/interior pooling. Pair feature[eA,eB,eA⊙eB,|eA−eB|]→MLP, hoặc biaffine score eAᵀW_reB cộng linear terms. Concatenation giữ thứ tự, |difference| đơn độc thì đối xứng và không biểu diễn relation có hướng đủ. Entity markers cần atomic IDs và vị trí chính xác; context giữa spans có thể thêm signal. SpERT dùng span candidates và localized context nhưng paper pretrained không bảo đảm scratch tương đương.

## 4. Loss, decoding và metric

CE vớiNONE nếu một relation/cặp; BCE nếu multi-relation allowed. Sample hard negatives từ cùng câu để tránh toàn cặp dễ. Micro-F1 quan hệ cần span+type match theo scorer. Direction inverse nên được kiểm tra bằng ví dụ A→B vàB→A.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/12-relation-extraction.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
h=torch.randn(2,8,16)
a=h[:,1:3].mean(1); b=h[:,5:7].mean(1)
pair=torch.cat([a,b,a*b,(a-b).abs()],-1)
head=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,4))
z=head(pair)
loss=nn.functional.cross_entropy(z,torch.tensor([1,3])); loss.backward()
assert z.shape==(2,4)
print(tuple(pair.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu gold spans + pair MLP để kiểm tra task khó ở extraction hay linking. Sau đó end-to-end predicted spans. Nếu số candidate lớn, top-k per entity hoặc span pruning nhưng đo recall mất. Thử markers vs span pooling một thay đổi mỗi run.

## 7. Chẩn đoán failure mode

Quan hệ trái/phải đối xứng sai: pair representation hoặc label mapping. Gold-span result cao mà end-to-end thấp: bottleneck NER. NONE accuracy cao không có nghĩa relation F1 tốt.

## 8. Tự kiểm tra trước khi chuyển bài

Nếu chỉ dùng |eA−eB| thì direction bị mất thế nào? Relation F1 trên gold entities khác end-to-end F1 ra sao?

## 9. Nguồn gốc và tài liệu chính thức

- [SpERT](https://arxiv.org/abs/1909.07755) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [GTS](https://aclanthology.org/2020.findings-emnlp.234/) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
