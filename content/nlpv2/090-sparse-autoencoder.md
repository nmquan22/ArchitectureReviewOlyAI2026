# Sparse feature dictionaries và mechanistic interpretability

> NLPV2 · 090/100 · Forensics, privacy and interpretability

## Vấn đề nghiên cứu

Một neuron có thể phản ứng với nhiều concept vì các features chồng lên cùng không gian activations. Chỉ đọc từng neuron bỏ lỡ các directions biểu diễn feature trong superposition.

## Vì sao phương pháp tiếp theo xuất hiện?

Sparse autoencoder học một dictionary nhiều chiều hơn activations gốc, với code thưa để tái dựng chúng. Các latent features có thể dễ giải thích hơn neurons, nhưng cần kiểm tra reconstruction và can thiệp để đánh giá.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Lấy activations từ LM đóng băng tại vị trí xác định; encoder ReLU tạo code không âm, decoder tuyến tính tái dựng. MSE cộng L1 khuyến khích sparsity. Chuẩn hóa cột decoder tránh giảm L1 chỉ bằng đổi scale hai phía. Dead features, splitting và dictionary size ảnh hưởng số concept quan sát được; các top examples chỉ là bằng chứng mô tả.

```math
z=\operatorname{ReLU}(W_e(x-b_d)+b_e),\quad \hat x=W_dz+b_d,\quad L=\|x-\hat x\|^2+\lambda\|z\|_1
```

Đổi sparsity làm trade-off reconstruction. Thay activations gốc bằng reconstruction có thể làm LM loss tăng, nên phải báo độ giữ hành vi. Feature steering/ablation giúp kiểm tra causal role; một nhãn concept đẹp chưa chứng minh feature thuần nhất.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Sparse feature dictionaries và mechanistic interpretability](../../docs/assets/papers-v2/nlpv2-090.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2309.08600#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo LM activations tới encoder, sparse code và dictionary decoder. Overcomplete dimension không có nghĩa mỗi latent là một concept duy nhất.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab SAE trên activations tổng hợp với decoder normalization và L1; chưa diễn giải một LM thật.

Chạy: `python examples/nlpv2/090-sparse-autoencoder.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(32,16);enc=nn.Linear(16,64);dec=nn.Linear(64,16,bias=False)
with torch.no_grad():dec.weight.copy_(F.normalize(dec.weight,dim=0))
z=F.relu(enc(x));hat=dec(z);loss=F.mse_loss(hat,x)+.01*z.abs().mean();loss.backward()
assert z.shape==(32,64)
print('SAEactivefraction/reconstruction:',float((z>0).float().mean()),F.mse_loss(hat,x).item())
```

## Câu hỏi và ablation cần tự trả lời

Sweep dictionary size và lambda, báo L0, reconstruction và LM loss recovery. Kiểm tra features trên held-out examples rồi ablate/steer để đo specificity và side effects.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2309.08600)
- [PDF gốc](https://arxiv.org/pdf/2309.08600)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
