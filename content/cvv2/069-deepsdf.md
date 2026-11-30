# Implicit signed-distance geometry và latent shape completion

> CVV2 · 069/100 · 3D geometry and reconstruction

## Vấn đề nghiên cứu

Voxel occupancy tăng memory theo resolution³ và surface không liên tục. Cần shape representation liên tục có surface/normal và có thể hoàn thiện từ quan sát thiếu.

## Vì sao phương pháp tiếp theo xuất hiện?

Occupancy networks phân loại inside/outside; DeepSDF học signed distance conditioned on latent shape code. Auto-decoder tối ưu code cho từng training shape cùng decoder, không cần encoder để map observation→code.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

MLP fθ(z,x) xuất signed distance. Dataset samples quanh/trong/ngoài surface với signed distances; clamped L1 tập trung near-surface. Prior Gaussian trên z regularize. Test-time fit z từ partial/noisy observations bằng optimization, rồi query dense grid/marching cubes. Không nhầm auto-decoder với VAE latent encoder.

```math
\min_{\theta,\{z_i\}}\sum_{i,j}|\operatorname{clamp}(f_\theta(z_i,x_j),\delta)-\operatorname{clamp}(s_j,\delta)|+\lambda\|z_i\|_2^2
```

SDF supervision cần meshes watertight/sign đáng tin; open surfaces khó xác định inside. Test-time code optimization có local minima và cost; learned shape prior có thể “hoàn thiện” sai vật ngoài distribution. Evaluate reconstruction và completion separately, latent interpolation chỉ là illustration.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Implicit signed-distance geometry và latent shape completion](../../docs/assets/papers-v2/cvv2-069.webp)

*Hình gốc · Figure 4 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1901.05103#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình auto-encoder vs auto-decoder: bên auto-decoder có latent codes tối ưu trực tiếp bằng gradient. Không có encoder nên missing observation fitting là optimization task.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab code-conditioned decoder và optimize latent code với fixed decoder để học test-time fitting interface.

Chạy: `python examples/cvv2/069-deepsdf.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
dec=nn.Sequential(nn.Linear(11,32),nn.ReLU(),nn.Linear(32,1))
for p in dec.parameters():p.requires_grad_(False)
z=nn.Parameter(torch.zeros(8));x=torch.randn(20,3);target=x.norm(dim=-1,keepdim=True)-1
opt=torch.optim.Adam([z],lr=.05)
for _ in range(3):
 opt.zero_grad();pred=dec(torch.cat([z.expand(20,-1),x],-1));loss=(pred-target).abs().mean()+.01*z.square().sum();loss.backward();opt.step()
assert z.grad is not None
print('latent-fit objective (random frozen decoder):',loss.item())
```

## Câu hỏi và ablation cần tự trả lời

So encoder initialization rồi latent refine với code zero-init; test out-of-category shape để thấy prior bias. Vary near-surface sampling và clamp distance, đánh giá normal detail.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1901.05103)
- [PDF gốc](https://arxiv.org/pdf/1901.05103)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
