# Authorship style-change detection và document segmentation

> NLPV2 · 081/100 · Forensics, privacy and interpretability

## Vấn đề nghiên cứu

Phát hiện đổi tác giả trong một tài liệu cần dự đoán boundary giữa hai câu. Đổi chủ đề chưa chắc đổi tác giả, và hai người có thể viết cùng chủ đề. Đây là bài toán phân đoạn theo phong cách, khác phân loại tác giả của toàn bài.

## Vì sao phương pháp tiếp theo xuất hiện?

So sánh hai câu độc lập bỏ qua cấu trúc tài liệu. Paper SPCRC tại PAN2026 kết hợp nhiều sentence encoders, các bộ phân loại boundary, fusion xác suất và BiLSTM đọc chuỗi boundary. Paper này được dùng làm một case study; không gán hạng nhất nếu chưa có bảng xếp hạng xác nhận.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Ba encoder DeBERTa-v3-base, RoBERTa-large và MPNet-base được huấn luyện representation bằng CoSENT. Các MLP theo mức khó sử dụng Focal BCE và R-Drop, sau đó fusion được tối ưu bằng Optuna. BiLSTM cuối đọc toàn bộ chuỗi boundary probabilities để refine. Cần chia train/validation theo document trước khi tạo sentence pairs. Mô hình hai chiều đọc cả tài liệu nên phù hợp chế độ offline, không tự là streaming detector.

```math
p_i=\sigma(g(h_i,h_{i+1},|h_i-h_{i+1}|)),\quad \tilde p_{1:N-1}=\operatorname{BiLSTMRefine}(p_{1:N-1})
```

Mất cân bằng lớp làm accuracy của mô hình luôn đoán không đổi tác giả rất cao. Cần boundary F1 theo mức khó, độ dài tài liệu và trường hợp đổi chủ đề nhưng không đổi tác giả. Pretrained ensemble lớn có ngân sách khác scratch baseline; phải báo compute. Những tác giả hoặc tài liệu trùng giữa các split có thể tạo leakage.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Authorship style-change detection và document segmentation](../../docs/assets/papers-v2/nlpv2-081.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://ceur-ws.org/Vol-4283/paper413.pdf#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo các encoder tới MLP, fusion rồi BiLSTM. Mỗi output là một boundary giữa câu i và i+1, không phải author ID của từng token.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab cô lập sentence-pair features và BiLSTM refinement. Không tái tạo huấn luyện CoSENT hay ensemble của paper.

Chạy: `python examples/nlpv2/081-style-change.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(2,8,24);a,b=h[:,:-1],h[:,1:];features=torch.cat([a,b,(a-b).abs()],-1)
lstm=nn.LSTM(72,16,batch_first=True,bidirectional=True);z,_=lstm(features);p=nn.Linear(32,1)(z).squeeze(-1)
assert p.shape==(2,7)
print('document boundary logits:',tuple(p.shape))
```

## Câu hỏi và ablation cần tự trả lời

So pair-only với sequence refinement trên cùng encoders. Tạo control đổi chủ đề nhưng giữ tác giả; thử weighted loss và threshold đã calibrate trên validation. Báo F1 thay vì chỉ accuracy.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://ceur-ws.org/Vol-4283/paper413.pdf)
- [PDF gốc](https://ceur-ws.org/Vol-4283/paper413.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-boundaries](../../projects/nlp-boundaries/README.md) và chạy [notebook từng bước](../../projects/nlp-boundaries/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
