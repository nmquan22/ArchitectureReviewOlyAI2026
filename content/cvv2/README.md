# CVv2 — 100 chủ đề nghiên cứu

Danh mục chọn theo cơ chế và họ vấn đề; không sắp theo lịch sử bài tập cá nhân, không giới hạn theo training 5 giờ. Từng bài sẽ đi vào giả định, phương trình, inference, hình paper và giới hạn thực nghiệm. Danh mục này không tuyên bố tất cả mô hình đều có thể train đầy đủ trên GPU thi.

## Representation learning

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 001 | Masked modeling: visible-only encoder và mục tiêu tái dựng | [Paper](https://arxiv.org/abs/2111.06377) |
| 002 | Self-distillation không nhãn: centering, sharpening và teacher dynamics | [Paper](https://arxiv.org/abs/2104.14294) |
| 003 | Chống collapse bằng variance–invariance–covariance | [Paper](https://arxiv.org/abs/2105.04906) |
| 004 | Online clustering và optimal transport cho representation | [Paper](https://arxiv.org/abs/2006.09882) |
| 005 | Distillation ở mức patch và semantic tokenizer | [Paper](https://arxiv.org/abs/2111.07832) |
| 006 | Curated data và dense features trong visual foundation encoders | [Paper](https://arxiv.org/abs/2304.07193) |
| 007 | Predictive representation trong latent space thay pixel reconstruction | [Paper](https://arxiv.org/abs/2301.08243) |
| 008 | Group-equivariant convolution và symmetry có cấu trúc | [Paper](https://arxiv.org/abs/1602.07576) |
| 009 | Token merging: correspondence, mass và attention efficiency | [Paper](https://arxiv.org/abs/2210.09461) |
| 010 | Scaling vision backbones: continuous position bias và normalization | [Paper](https://arxiv.org/abs/2111.09883) |
## Learning under distribution shift

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 011 | Episodic few-shot recognition và geometry của prototypes | [Paper](https://arxiv.org/abs/1703.05175) |
| 012 | Meta-learning hay supervised representation: tách nguồn cải thiện | [Paper](https://arxiv.org/abs/2003.04390) |
| 013 | Class-incremental recognition với exemplars và distillation | [Paper](https://arxiv.org/abs/1611.07725) |
| 014 | Continual learning: Fisher information và stability–plasticity | [Paper](https://arxiv.org/abs/1612.00796) |
| 015 | Domain-adversarial representation và gradient reversal | [Paper](https://arxiv.org/abs/1505.07818) |
| 016 | Test-time adaptation: entropy minimization và failure modes | [Paper](https://arxiv.org/abs/2006.10726) |
| 017 | Open-world recognition bằng energy và OOD calibration | [Paper](https://arxiv.org/abs/2010.03759) |
| 018 | Open-set recognition và extreme-value tail modeling | [Paper](https://arxiv.org/abs/1511.06233) |
| 019 | Long-tailed recognition: prior correction và balanced softmax | [Paper](https://arxiv.org/abs/2007.10740) |
| 020 | Learning with noisy labels bằng loss mixture và co-training | [Paper](https://arxiv.org/abs/2002.07394) |
## Correspondence and depth

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 021 | Detector-free local correspondence với coarse-to-fine matching | [Paper](https://arxiv.org/abs/2104.00680) |
| 022 | Feature assignment bằng graph attention và Sinkhorn transport | [Paper](https://arxiv.org/abs/1911.11763) |
| 023 | Optical flow qua all-pairs correlation và recurrent refinement | [Paper](https://arxiv.org/abs/2003.12039) |
| 024 | Optical flow: pyramid, warping và cost volume | [Paper](https://arxiv.org/abs/1709.02371) |
| 025 | Stereo depth: disparity cost volume và 3D aggregation | [Paper](https://arxiv.org/abs/1803.08669) |
| 026 | Monocular depth tự giám sát: reprojection, occlusion và scale ambiguity | [Paper](https://arxiv.org/abs/1907.01341) |
| 027 | Dense depth với transformer: multi-scale fusion và scale-invariant targets | [Paper](https://arxiv.org/abs/2103.13413) |
| 028 | Multi-view stereo: differentiable homography và variance cost volume | [Paper](https://arxiv.org/abs/1804.02505) |
| 029 | Robust pose estimation qua differentiable RANSAC | [Paper](https://arxiv.org/abs/1609.05158) |
| 030 | Interest points và descriptors qua homographic adaptation | [Paper](https://arxiv.org/abs/1712.07629) |
## Motion and temporal reasoning

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 031 | Tracking qua association của cả detections confidence thấp | [Paper](https://arxiv.org/abs/2110.06864) |
| 032 | Tracking như duy trì object queries theo thời gian | [Paper](https://arxiv.org/abs/2101.02702) |
| 033 | Tracking any point: matching và occlusion-aware refinement | [Paper](https://arxiv.org/abs/2306.08637) |
| 034 | Joint point tracking và tương tác giữa trajectories | [Paper](https://arxiv.org/abs/2307.07635) |
| 035 | Video object segmentation với multi-store memory | [Paper](https://arxiv.org/abs/2207.07115) |
| 036 | Video attention: tách tương tác không gian và thời gian | [Paper](https://arxiv.org/abs/2102.05095) |
| 037 | Masked video modeling và temporal redundancy | [Paper](https://arxiv.org/abs/2203.12602) |
| 038 | Temporal action localization bằng multiscale segment prediction | [Paper](https://arxiv.org/abs/2202.07925) |
| 039 | Event-based vision: tích lũy events và tái dựng recurrent | [Paper](https://arxiv.org/abs/1811.12899) |
| 040 | Video interpolation: intermediate flow và occlusion-aware synthesis | [Paper](https://arxiv.org/abs/2011.06294) |
## Restoration and inverse imaging

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 041 | Restoration không nonlinear activation: multiplicative gating | [Paper](https://arxiv.org/abs/2204.04676) |
| 042 | High-resolution restoration qua transposed channel attention | [Paper](https://arxiv.org/abs/2111.09881) |
| 043 | Local-window transformer cho image restoration | [Paper](https://arxiv.org/abs/2108.10257) |
| 044 | Blind super-resolution và mô hình hóa degradation thực tế | [Paper](https://arxiv.org/abs/2107.10833) |
| 045 | Multi-stage restoration và supervised feature refinement | [Paper](https://arxiv.org/abs/2102.02808) |
| 046 | Zero-reference enhancement với differentiable curve estimation | [Paper](https://arxiv.org/abs/2001.06826) |
| 047 | Illumination-guided restoration và Retinex decomposition | [Paper](https://arxiv.org/abs/2303.06705) |
| 048 | Large-mask inpainting với Fourier receptive field | [Paper](https://arxiv.org/abs/2109.07161) |
| 049 | Denoising khi cả input lẫn target đều nhiễu | [Paper](https://arxiv.org/abs/1803.04189) |
| 050 | Blind-spot denoising và conditional independence | [Paper](https://arxiv.org/abs/1901.11365) |
## Computational photography and perception

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 051 | Learning RAW-to-RGB: packing Bayer và camera pipeline | [Paper](https://arxiv.org/abs/1805.01934) |
| 052 | Burst super-resolution: alignment, fusion và subpixel information | [Paper](https://arxiv.org/abs/2101.10997) |
| 053 | Ghost-free HDR từ nhiều exposure và context alignment | [Paper](https://arxiv.org/abs/2208.05114) |
| 054 | Light-field depth: epipolar-plane geometry và angular views | [Paper](https://arxiv.org/abs/1802.02379) |
| 055 | No-reference image quality với multi-scale representation | [Paper](https://arxiv.org/abs/2108.05997) |
| 056 | Perceptual quality qua image–language comparisons | [Paper](https://arxiv.org/abs/2207.12396) |
| 057 | Saliency prediction: fixation density, center prior và likelihood | [Paper](https://arxiv.org/abs/1610.01563) |
| 058 | Gaze estimation: eyes, face và screen-coordinate geometry | [Paper](https://arxiv.org/abs/1606.05814) |
| 059 | Synthetic-image forensics và generalization sang generator mới | [Paper](https://arxiv.org/abs/1912.11035) |
| 060 | Neural compression: rate–distortion và hyperprior entropy model | [Paper](https://arxiv.org/abs/1802.01436) |
## 3D geometry and reconstruction

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 061 | Point-set learning và permutation invariance | [Paper](https://arxiv.org/abs/1612.00593) |
| 062 | Hierarchical point sets: local grouping và sampling density | [Paper](https://arxiv.org/abs/1706.02413) |
| 063 | Point-cloud attention với relative spatial encoding | [Paper](https://arxiv.org/abs/2012.09164) |
| 064 | Dynamic graph convolution và feature-space neighborhoods | [Paper](https://arxiv.org/abs/1801.07829) |
| 065 | Neural radiance fields và differentiable volume rendering | [Paper](https://arxiv.org/abs/2003.08934) |
| 066 | Multiresolution hash encoding và spatial interpolation | [Paper](https://arxiv.org/abs/2201.05989) |
| 067 | 3D Gaussian splatting: projection, visibility và densification | [Paper](https://arxiv.org/abs/2308.04079) |
| 068 | Surface reconstruction với SDF và unbiased opacity conversion | [Paper](https://arxiv.org/abs/2106.10689) |
| 069 | Implicit signed-distance geometry và latent shape completion | [Paper](https://arxiv.org/abs/1901.05103) |
| 070 | Geometry không calibration: point maps và global alignment | [Paper](https://arxiv.org/abs/2312.14132) |
## Generative modeling

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 071 | Diffusion: forward noise và denoising score objective | [Paper](https://arxiv.org/abs/2006.11239) |
| 072 | Diffusion sampling như deterministic trajectory | [Paper](https://arxiv.org/abs/2010.02502) |
| 073 | Score-based generation qua stochastic differential equations | [Paper](https://arxiv.org/abs/2011.13456) |
| 074 | Latent generative modeling và autoencoder bottleneck | [Paper](https://arxiv.org/abs/2112.10752) |
| 075 | Flow matching: học vector field thay denoising chain | [Paper](https://arxiv.org/abs/2210.02747) |
| 076 | Straightening transport paths và reflow | [Paper](https://arxiv.org/abs/2209.03003) |
| 077 | Consistency models: cùng quỹ đạo, nhiều noise levels | [Paper](https://arxiv.org/abs/2303.01469) |
| 078 | Spatially controlled generation với trainable residual branch | [Paper](https://arxiv.org/abs/2302.05543) |
| 079 | Classifier-free guidance và trade-off fidelity–diversity | [Paper](https://arxiv.org/abs/2207.12598) |
| 080 | Diffusion priors cho linear inverse problems | [Paper](https://arxiv.org/abs/2201.11793) |
## OCR and document structure

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 081 | Arbitrarily shaped text: progressive scale expansion | [Paper](https://arxiv.org/abs/1903.12473) |
| 082 | Scene text rectification: thin-plate splines và recognition gradients | [Paper](https://arxiv.org/abs/1808.06097) |
| 083 | Permuted autoregressive scene-text recognition | [Paper](https://arxiv.org/abs/2207.06966) |
| 084 | Iterative vision–language correction cho text recognition | [Paper](https://arxiv.org/abs/2103.06495) |
| 085 | Scene text recognition qua visual mixing không recurrent encoder | [Paper](https://arxiv.org/abs/2205.00159) |
| 086 | Image-to-text pretraining: vision encoder và causal text decoder | [Paper](https://arxiv.org/abs/2109.10282) |
| 087 | OCR-free document parsing và serialized structure | [Paper](https://arxiv.org/abs/2111.15664) |
| 088 | Document understanding: text, layout và patch alignment | [Paper](https://arxiv.org/abs/2204.08387) |
| 089 | Table structure recognition và canonical cell topology | [Paper](https://arxiv.org/abs/2110.00061) |
| 090 | Handwritten mathematical expressions: bidirectional sequence decoding | [Paper](https://arxiv.org/abs/2105.02412) |
## Scientific and structured vision

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 091 | Industrial anomaly detection với patch memory và coreset | [Paper](https://arxiv.org/abs/2106.08265) |
| 092 | Anomaly localization bằng Gaussian patch distributions | [Paper](https://arxiv.org/abs/2011.08785) |
| 093 | Logical anomaly detection và global structural constraints | [Paper](https://arxiv.org/abs/2206.12410) |
| 094 | 3D medical segmentation như data-driven system configuration | [Paper](https://arxiv.org/abs/1809.10486) |
| 095 | Cell instance segmentation qua star-convex polygons | [Paper](https://arxiv.org/abs/1806.03535) |
| 096 | Remote-sensing change detection và semantic token interaction | [Paper](https://arxiv.org/abs/2103.00208) |
| 097 | Hyperspectral representation: spectral neighborhoods và cross-layer fusion | [Paper](https://arxiv.org/abs/2107.02988) |
| 098 | Crowd counting như point-set prediction và one-to-one assignment | [Paper](https://arxiv.org/abs/2107.12746) |
| 099 | Articulated body geometry: shape, pose và differentiable skinning | [Paper](https://files.is.tue.mpg.de/black/papers/SMPL2015.pdf) |
| 100 | Scientific imaging: Fourier neural operators và function-space learning | [Paper](https://arxiv.org/abs/2010.08895) |
