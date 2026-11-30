# Logical anomaly detection và global structural constraints

> CVV2 · 093/100 · Scientific and structured vision

## Vấn đề nghiên cứu

Một ảnh có thể gồm toàn patches normal nhưng sai quan hệ toàn cục: thiếu một vật, thừa số lượng hoặc đặt đồ sai compartment. Local texture anomaly detectors thường không thấy logical violations.

## Vì sao phương pháp tiếp theo xuất hiện?

Structural anomaly→MVTec LOCO AD và GCAD trong Beyond Dents and Scratches. Paper thêm logical constraints dataset, metric sPRO và model local/global branches để không đánh đồng một vết xước với sai quy tắc bố trí.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Local pretrained encoder E_loc có receptive field giới hạn, regressor R_loc học match trên normal data. Global E_glo qua bottleneck học globally consistent features, distill từ E_loc qua upsampler U. R_glo high-capacity skip network match E_glo mà không cùng bottleneck; anomaly scores từ local/global feature discrepancies. Direct E_loc−U(E_glo) có reconstruction approximation gây false positives, nên branch R_glo có vai trò cụ thể.

```math
L_{loc}=\|E_{loc}-R_{loc}\|_F^2,\quad L_{kd}=\|E_{loc}-U(E_{glo})\|_F^2,\quad L_{glo}=\|E_{glo}-R_{glo}\|_F^2
```

sPRO cho saturated region overlap: missing object có ground-truth vùng hợp lý lớn nhưng chỉ cần anomaly evidence đủ diện tích mục tiêu, không phải segment cả compartment. Counts/relationships thay đổi nhưng local textures giống nhau là stress test bắt buộc. Model vẫn có thể học spurious position priors, nên test legitimate normal rearrangements. Lab tách local bag vs global count, không reproduce GCAD.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Logical anomaly detection và global structural constraints](../../docs/assets/flows-v2/cvv2-093.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Logical anomaly detection và global structural constraints](../../docs/assets/papers-v2/cvv2-093.webp)

*Hình gốc · Fig. 5 · trang PDF 8. [Mở PDF nguồn](https://link.springer.com/content/pdf/10.1007/s11263-022-01578-9.pdf#page=8). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure5 GCAD phân local/global encoders và regressors. Theo bottleneck ở E_glo và skip/high-capacity ở R_glo; đây là khác biệt tạo sensitivity logical anomalies.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab hai ảnh cùng loại patch vocabulary nhưng số lượng object khác; local nearest features không đủ để kiểm tra count.

Chạy: `python examples/cvv2/093-loco.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
normal=torch.tensor([1,1,2,2]);bad=torch.tensor([1,1,1,2]);vocab=normal.unique();local_ok=torch.isin(bad,vocab).all();hist=lambda x:torch.bincount(x,minlength=3)
assert local_ok and not torch.equal(hist(normal),hist(bad))
print('local vocabulary normal; global composition violated:',hist(bad).tolist())
```

## Câu hỏi và ablation cần tự trả lời

Local-only/global-only/full trên structural vs logical subsets; report sPRO official saturation. Add allowed rearrangements để phân biệt rule learning và coordinate memorization.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://link.springer.com/content/pdf/10.1007/s11263-022-01578-9.pdf)
- [PDF gốc](https://link.springer.com/content/pdf/10.1007/s11263-022-01578-9.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-anomaly](../../projects/cv-anomaly/README.md) và chạy [notebook từng bước](../../projects/cv-anomaly/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
