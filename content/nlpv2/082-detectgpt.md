# AI-text detection qua curvature của log-probability

> NLPV2 · 082/100 · Forensics, privacy and interpretability

## Vấn đề nghiên cứu

Likelihood tuyệt đối không đủ phân biệt văn người và văn máy: văn người trôi chảy cũng có xác suất cao. DetectGPT tìm tín hiệu ở hình học cục bộ của log-probability dưới mô hình sinh.

## Vì sao phương pháp tiếp theo xuất hiện?

Thay vì chỉ threshold perplexity, DetectGPT so điểm của văn bản gốc với các phiên bản được perturb bằng mask-filling model. Giả thuyết là văn được mô hình sinh có xu hướng nằm ở vùng độ cong âm của hàm log-probability. Zero-shot ở đây vẫn cần scoring LM và nguồn lực tạo perturbations.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Tạo K bản sửa nhẹ bằng mask một số spans rồi điền lại. Dùng cùng scoring LM để tính log-probability của bản gốc và từng bản sửa; lấy độ chênh với trung bình perturbations, có biến thể chuẩn hóa bằng độ lệch chuẩn. Mask-filling và scoring là hai vai trò khác nhau. Cách chuẩn hóa độ dài và tokenizer phải nhất quán; không có logprobs thì không trực tiếp chạy được formulation gốc.

```math
d(x)=\log p_\theta(x)-\frac1K\sum_k\log p_\theta(\tilde x_k)
```

Perturbation không bảo đảm giữ nguyên nghĩa. Đổi domain, đổi generator, paraphrase hoặc văn bản ngắn đều có thể làm detector thất bại. Score cao là tín hiệu thống kê, không chứng minh tác giả dùng AI. Cần AUROC, TPR tại FPR thấp và tập văn người phù hợp; chi phí K lần sửa và scoring cũng phải báo.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: AI-text detection qua curvature của log-probability](../../docs/assets/papers-v2/nlpv2-082.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2301.11305#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo ba bước perturb, score và compare. Phân biệt model tạo perturbations với model dùng để chấm log-probability.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab tính discrepancy từ các điểm tổng hợp và xử lý variance nhỏ; chưa phải detector văn bản dùng được.

Chạy: `python examples/nlpv2/082-detectgpt.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
original=torch.tensor([-1.3,-2.1]);perturbed=torch.tensor([[-1.8,-1.7,-1.9],[-2.,-2.2,-2.05]])
d=(original-perturbed.mean(1))/perturbed.std(1).clamp_min(1e-6)
assert d[0]>d[1]
print('normalizedcurvatureproxy:',d.tolist())
```

## Câu hỏi và ablation cần tự trả lời

So likelihood-only với curvature score ở cùng budget. Kiểm tra nhiều generator, domain, độ dài và paraphrase; giữ threshold cố định và báo low-FPR metrics.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2301.11305)
- [PDF gốc](https://arxiv.org/pdf/2301.11305)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
