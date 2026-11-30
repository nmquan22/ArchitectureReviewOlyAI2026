# ASTE: span-pair và grid tagging cho triplet sentiment

> NLP-15 · ABSA · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

ASTE trả(A,O,polarity), có thể nhiều triplets/câu, một-to-nhiều hoặc nhiều-to-một. Khác ASC ở chỗ aspect/opinion chưa được cho sẵn. Table/grid formulation dùng quan hệ token-pair hoặc span-pair để biểu diễn extraction và liên kết.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | NER rồi sentiment riêng | Không biết cặp nào đi với nhau và lỗi pipeline. | Joint pair scoring. |
| 2 | Token grid L×L | Pair tương tác trực tiếp nhưng multi-word aggregation khó. | Span-level interactions hoặc hybrid span-grid. |
| 3 | Span-pair O(M²) | Candidates/negatives quá nhiều. | Prune spans rồi score relation, đo oracle recall. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc ASTE: span-pair và grid tagging cho triplet sentiment](../../docs/assets/diagrams/nlp-15.svg)

GTS gán tag cho từng cặp token trong grid, diagonal/block biểu diễn aspect/opinion và cross-region biểu diễn sentiment link theo schema cụ thể. Không suy ra một universal grid-label schema cho mọi paper. Biaffine head tạo score[B,L,L,R] với token representations; span approach gom cả phrase rồi score pair. Khi decode triplet phải hợp boundary, role và relation; chỉ lấy mọi grid cell positive rồi xuất riêng sẽ nhân bản triplet.

## 4. Loss, decoding và metric

CE/BCE theo grid labels hoặc span relations; mask PAD, invalid pairs và sampling negatives. ComplexityO(L²R) nên độ dài quan trọng. Metric exact triplet micro-F1, không thay bằng token-F1. Mismatch dấu câu/case/string boundary gây mất cả triplet.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/15-aste-table.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
h=torch.randn(2,6,16)
a=nn.Linear(16,12)(h); o=nn.Linear(16,12)(h)
W=nn.Parameter(torch.randn(4,12,12)*.02)
z=torch.einsum('bid,rde,bje->bijr',a,W,o)
y=torch.zeros(2,6,6,dtype=torch.long); y[:,1,4]=2
loss=nn.functional.cross_entropy(z.reshape(-1,4),y.flatten())
loss.backward(); assert z.shape==(2,6,6,4)
print(tuple(z.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Baseline dual BIO+pair MLP; thử span-level pair rồi grid nếu linking vẫn là bottleneck. Dùng cùng candidate set khi muốn so scorer. Trước tune architecture hãy kiểm tra decoding dedup và NULL handling theo data.

## 7. Chẩn đoán failure mode

Pair F1 cao trên gold spans nhưng full thấp: extraction bottleneck. Multiword opinion split thành nhiều triplet: decode chưa gom span. NO-RELATION áp đảo: negative sampling/loss weighting, không chỉaccuracy.

## 8. Tự kiểm tra trước khi chuyển bài

L tăng2 lần thì grid cost tăng bao nhiêu? Vì sao token F1 không thay thế triplet F1?

## 9. Nguồn gốc và tài liệu chính thức

- [GTS](https://aclanthology.org/2020.findings-emnlp.234/) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Span-level ASTE](https://aclanthology.org/2021.acl-long.367/) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
