# Training-data detection bằng low-probability token statistics

> NLPV2 · 085/100 · Forensics, privacy and interpretability

## Vấn đề nghiên cứu

Membership inference hỏi một đoạn có từng xuất hiện trong pretraining hay không. Overall likelihood bị chi phối bởi chủ đề, độ phổ biến và chất lượng văn bản nên dễ gây nhầm.

## Vì sao phương pháp tiếp theo xuất hiện?

Min-K% Prob tập trung vào các token có log-probability thấp nhất. Trực giác là văn bản member có thể ít token bất ngờ hơn ở phần đuôi phân bố. Đây là tín hiệu thống kê, không phải bằng chứng chắc chắn cho từng đoạn.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Teacher-force scoring LM để lấy logprob của observed next token trên đúng các vị trí cần chấm. Chọn K% thấp nhất rồi lấy trung bình. Chọn threshold bằng validation với member/nonmember được kiểm soát về nguồn, thời gian, domain và độ dài. Tokenizer và normalization khác nhau tạo bias; không tự gộp những biến thể chuẩn hóa khác vào phương pháp gốc.

```math
S_{MinK}(x)=\frac1{|B_K|}\sum_{i\in B_K}\log p_\theta(x_i|x_{<i})
```

Nonmember mới hơn member có thể tạo temporal confound. Cần nhiều controls để đo FPR rất thấp và khoảng tin cậy. Membership, khả năng trích xuất nguyên văn và mức ghi nhớ là các khái niệm kỹ thuật khác nhau; một score không tự chứng minh cả ba.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Training-data detection bằng low-probability token statistics](../../docs/assets/papers-v2/nlpv2-085.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2310.16789#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình thể hiện chọn lower tail rồi tính trung bình logprob. Không mang threshold của một model/domain sang mọi nguồn văn bản.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab chỉ tính thống kê lower tail trên logprobs tổng hợp; không truy cập corpus riêng tư.

Chạy: `python examples/nlpv2/085-membership.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.tensor([-1.,-1.1,-.9,-1.2,-1.]);b=torch.tensor([-.5,-.6,-.4,-.5,-5.]);k=2
sa=a.topk(k,largest=False).values.mean();sb=b.topk(k,largest=False).values.mean()
assert a.mean()<b.mean() or sb<sa
print('mean/tailscores:',a.mean().item(),b.mean().item(),sa.item(),sb.item())
```

## Câu hỏi và ablation cần tự trả lời

Match domain, thời gian và độ dài giữa hai nhóm; sweep K và báo TPR tại FPR thấp. Tách exact duplicate, near duplicate và văn bản cùng chủ đề.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2310.16789)
- [PDF gốc](https://arxiv.org/pdf/2310.16789)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
