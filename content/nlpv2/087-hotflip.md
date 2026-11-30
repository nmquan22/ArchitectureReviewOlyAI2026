# Text adversarial attacks qua directional derivative

> NLPV2 · 087/100 · Forensics, privacy and interpretability

## Vấn đề nghiên cứu

Token IDs rời rạc nên không thể cộng gradient step trực tiếp như ảnh. White-box text attack cần chuyển gradient thành các phép thay token hợp lệ và kiểm tra ràng buộc nghĩa.

## Vì sao phương pháp tiếp theo xuất hiện?

HotFlip dùng directional derivative của một phép đổi one-hot từ a sang b để xếp hạng candidate. Điều này giảm số lần thử so với brute force, sau đó vẫn cần forward để xác nhận tác động thật.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Ở dạng embedding, thay a bằng b cho delta loss xấp xỉ grad_h dot (E_b-E_a). Xếp candidate theo đạo hàm, áp các ràng buộc ký tự/từ, rồi đánh giá forward. Khi sửa nhiều bước cần cập nhật gradients hoặc dùng beam search. Xấp xỉ tuyến tính không còn chính xác khi đi xa khỏi input ban đầu.

```math
\Delta L\approx \nabla_{h_i}L^T(E_b-E_a)
```

Phép đổi làm loss tăng nhất có thể vô nghĩa hoặc đổi cả true label. Attack success chỉ có ý nghĩa dưới threat model và semantic constraints đã nêu. Chống lỗi gõ ký tự khác với chống paraphrase giữ nghĩa; phải tách trong evaluation.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Text adversarial attacks qua directional derivative](../../docs/assets/papers-v2/nlpv2-087.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1712.06751#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc công thức flip cùng attack success curve và threat model. Biểu đồ kết quả không phải sơ đồ network.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab xếp hạng embedding replacements bằng đạo hàm trên một hàm tuyến tính nhỏ, không tấn công hệ thống thực.

Chạy: `python examples/nlpv2/087-hotflip.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
E=torch.randn(10,8);a=3;grad=torch.randn(8);delta=(E-E[a])@grad;delta[a]=-torch.inf;b=int(delta.argmax())
assert b!=a
actual=(E[b]@grad)-(E[a]@grad)
assert torch.allclose(actual,delta[b])
print('highestfirst-orderreplacement:',a,b,float(actual))
```

## Câu hỏi và ablation cần tự trả lời

So thứ hạng từ linear approximation với actual forward. Kiểm tra character/word constraints và nghĩa; adversarial training cần đánh giá trên attack chưa thấy.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1712.06751)
- [PDF gốc](https://arxiv.org/pdf/1712.06751)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
