# Text watermarking qua keyed token partitions và hypothesis testing

> NLPV2 · 083/100 · Forensics, privacy and interpretability

## Vấn đề nghiên cứu

Watermark chủ động tạo dấu hiệu thống kê trong quá trình sampling. Nó khác detector thụ động cố đoán nguồn văn bản sau khi văn bản đã được tạo.

## Vì sao phương pháp tiếp theo xuất hiện?

Greenlist watermark dùng một khóa để chọn tập con vocabulary theo prefix rồi tăng logits của tập này. Detector tái tạo cùng phép chia và kiểm tra tỷ lệ green tokens. Soft watermark đánh đổi độ mạnh tín hiệu với chất lượng và độ đa dạng.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Ở mỗi bước, hash context cùng khóa để tạo green/red partition; cộng delta vào green logits trước sampling. Detector đếm số green hits trên các vị trí hợp lệ và tính z-score so với tỷ lệ nền gamma. Repeated ngrams và context ít entropy tạo dependencies, nên cần xử lý theo đúng biến thể. Một tập token ngẫu nhiên không thể tái tạo không phải keyed watermark đúng nghĩa.

```math
\tilde z_v=z_v+\delta\mathbf1[v\in G(prefix,key)],\quad Z=\frac{|s|_G-\gamma T}{\sqrt{T\gamma(1-\gamma)}}
```

Paraphrase, dịch và cắt ngắn có thể làm yếu tín hiệu. Văn bản ngắn có power thấp; nội dung gần như chỉ có một cách viết không còn nhiều tự do để watermark. False positives không bằng không. Có watermark không xác định ý định hoặc danh tính người viết; cần kiểm chứng empirical FPR trên nhiều loại văn người.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Text watermarking qua keyed token partitions và hypothesis testing](../../docs/assets/papers-v2/nlpv2-083.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2301.10226#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình token xanh/đỏ minh họa bias khi sampling, không phải chèn marker hiển thị. Đọc cách context và khóa quyết định partition trước khi diễn giải thống kê.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab dùng SHA-256 với khóa minh họa để tạo greenlist có thể tái tạo; không phải hệ mật mã hay kiểm định sản phẩm.

Chạy: `python examples/nlpv2/083-watermark.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
import hashlib,math
key='study-only';vocab=100;gamma=.25;hits=0;seq=[3,7,4,8,9,1,6,2]
for prev,tok in zip(seq,seq[1:]):
 digest=hashlib.sha256(f'{key}:{prev}:{tok}'.encode()).digest();hits+=int.from_bytes(digest[:8],'big')/2**64<gamma
T=len(seq)-1;z=(hits-gamma*T)/math.sqrt(T*gamma*(1-gamma))
print('toy keyedgreenhits/z (too shortforinference):',hits,z)
```

## Câu hỏi và ablation cần tự trả lời

Sweep delta và gamma; vẽ chất lượng và detection power theo độ dài. Kiểm tra paraphrase, truncation và repetition, cùng empirical null FPR.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2301.10226)
- [PDF gốc](https://arxiv.org/pdf/2301.10226)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
