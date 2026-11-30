# CVV2 — 100 chủ đề nghiên cứu

Mỗi bài đi từ giới hạn của cách cũ tới cơ chế mới; có hình trích từ paper, phương trình, mini-lab và ablation. Các nhóm là bản đồ học, không phải xếp hạng độ mới hay độ khó.

## Representation learning

- 001. [Masked modeling: visible-only encoder và mục tiêu tái dựng](001-mae.md) — [nguồn](https://arxiv.org/abs/2111.06377)
- 002. [Self-distillation không nhãn: centering, sharpening và teacher dynamics](002-dino.md) — [nguồn](https://arxiv.org/abs/2104.14294)
- 003. [Chống collapse bằng variance–invariance–covariance](003-vicreg.md) — [nguồn](https://arxiv.org/abs/2105.04906)
- 004. [Online clustering và optimal transport cho representation](004-swav.md) — [nguồn](https://arxiv.org/abs/2006.09882)
- 005. [Distillation ở mức patch và semantic tokenizer](005-ibot.md) — [nguồn](https://arxiv.org/abs/2111.07832)
- 006. [Curated data và dense features trong visual foundation encoders](006-dinov2.md) — [nguồn](https://arxiv.org/abs/2304.07193)
- 007. [Predictive representation trong latent space thay pixel reconstruction](007-ijepa.md) — [nguồn](https://arxiv.org/abs/2301.08243)
- 008. [Group-equivariant convolution và symmetry có cấu trúc](008-group-equivariance.md) — [nguồn](https://arxiv.org/abs/1602.07576)
- 009. [Token merging: correspondence, mass và attention efficiency](009-token-merging.md) — [nguồn](https://arxiv.org/abs/2210.09461)
- 010. [Scaling vision backbones: continuous position bias và normalization](010-swin-v2.md) — [nguồn](https://arxiv.org/abs/2111.09883)
## Learning under distribution shift

- 011. [Episodic few-shot recognition và geometry của prototypes](011-protonet.md) — [nguồn](https://arxiv.org/abs/1703.05175)
- 012. [Meta-learning hay supervised representation: tách nguồn cải thiện](012-meta-baseline.md) — [nguồn](https://arxiv.org/abs/2003.04390)
- 013. [Class-incremental recognition với exemplars và distillation](013-icarl.md) — [nguồn](https://arxiv.org/abs/1611.07725)
- 014. [Continual learning: Fisher information và stability–plasticity](014-ewc.md) — [nguồn](https://arxiv.org/abs/1612.00796)
- 015. [Domain-adversarial representation và gradient reversal](015-dann.md) — [nguồn](https://arxiv.org/abs/1505.07818)
- 016. [Test-time adaptation: entropy minimization và failure modes](016-tent.md) — [nguồn](https://arxiv.org/abs/2006.10726)
- 017. [Open-world recognition bằng energy và OOD calibration](017-energy-ood.md) — [nguồn](https://arxiv.org/abs/2010.03759)
- 018. [Open-set recognition và extreme-value tail modeling](018-openmax.md) — [nguồn](https://arxiv.org/abs/1511.06233)
- 019. [Long-tailed recognition: prior correction và balanced softmax](019-balanced-softmax.md) — [nguồn](https://arxiv.org/abs/2007.10740)
- 020. [Learning with noisy labels bằng loss mixture và co-training](020-dividemix.md) — [nguồn](https://arxiv.org/abs/2002.07394)
## Correspondence and depth

- 021. [Detector-free local correspondence với coarse-to-fine matching](021-loftr.md) — [nguồn](https://arxiv.org/abs/2104.00680)
- 022. [Feature assignment bằng graph attention và Sinkhorn transport](022-superglue.md) — [nguồn](https://arxiv.org/abs/1911.11763)
- 023. [Optical flow qua all-pairs correlation và recurrent refinement](023-raft.md) — [nguồn](https://arxiv.org/abs/2003.12039)
- 024. [Optical flow: pyramid, warping và cost volume](024-pwc-net.md) — [nguồn](https://arxiv.org/abs/1709.02371)
- 025. [Stereo depth: disparity cost volume và 3D aggregation](025-psmnet.md) — [nguồn](https://arxiv.org/abs/1803.08669)
- 026. [Monocular depth tự giám sát: reprojection, occlusion và scale ambiguity](026-monodepth2.md) — [nguồn](https://arxiv.org/abs/1806.01260)
- 027. [Dense depth với transformer: multi-scale fusion và scale-invariant targets](027-dpt.md) — [nguồn](https://arxiv.org/abs/2103.13413)
- 028. [Multi-view stereo: differentiable homography và variance cost volume](028-mvsnet.md) — [nguồn](https://arxiv.org/abs/1804.02505)
- 029. [Robust pose estimation qua differentiable RANSAC](029-dsac.md) — [nguồn](https://arxiv.org/abs/1611.05705)
- 030. [Interest points và descriptors qua homographic adaptation](030-superpoint.md) — [nguồn](https://arxiv.org/abs/1712.07629)
## Motion and temporal reasoning

- 031. [Tracking qua association của cả detections confidence thấp](031-bytetrack.md) — [nguồn](https://arxiv.org/abs/2110.06864)
- 032. [Tracking như duy trì object queries theo thời gian](032-trackformer.md) — [nguồn](https://arxiv.org/abs/2101.02702)
- 033. [Tracking any point: matching và occlusion-aware refinement](033-tapir.md) — [nguồn](https://arxiv.org/abs/2306.08637)
- 034. [Joint point tracking và tương tác giữa trajectories](034-cotracker.md) — [nguồn](https://arxiv.org/abs/2307.07635)
- 035. [Video object segmentation với multi-store memory](035-xmem.md) — [nguồn](https://arxiv.org/abs/2207.07115)
- 036. [Video attention: tách tương tác không gian và thời gian](036-timesformer.md) — [nguồn](https://arxiv.org/abs/2102.05095)
- 037. [Masked video modeling và temporal redundancy](037-videomae.md) — [nguồn](https://arxiv.org/abs/2203.12602)
- 038. [Temporal action localization bằng multiscale segment prediction](038-actionformer.md) — [nguồn](https://arxiv.org/abs/2202.07925)
- 039. [Event-based vision: tích lũy events và tái dựng recurrent](039-e2vid.md) — [nguồn](https://arxiv.org/abs/1906.07165)
- 040. [Video interpolation: intermediate flow và occlusion-aware synthesis](040-rife.md) — [nguồn](https://arxiv.org/abs/2011.06294)
## Restoration and inverse imaging

- 041. [Restoration không nonlinear activation: multiplicative gating](041-nafnet.md) — [nguồn](https://arxiv.org/abs/2204.04676)
- 042. [High-resolution restoration qua transposed channel attention](042-restormer.md) — [nguồn](https://arxiv.org/abs/2111.09881)
- 043. [Local-window transformer cho image restoration](043-swinir.md) — [nguồn](https://arxiv.org/abs/2108.10257)
- 044. [Blind super-resolution và mô hình hóa degradation thực tế](044-real-esrgan.md) — [nguồn](https://arxiv.org/abs/2107.10833)
- 045. [Multi-stage restoration và supervised feature refinement](045-mprnet.md) — [nguồn](https://arxiv.org/abs/2102.02808)
- 046. [Zero-reference enhancement với differentiable curve estimation](046-zero-dce.md) — [nguồn](https://arxiv.org/abs/2001.06826)
- 047. [Illumination-guided restoration và Retinex decomposition](047-retinexformer.md) — [nguồn](https://arxiv.org/abs/2303.06705)
- 048. [Large-mask inpainting với Fourier receptive field](048-lama.md) — [nguồn](https://arxiv.org/abs/2109.07161)
- 049. [Denoising khi cả input lẫn target đều nhiễu](049-noise2noise.md) — [nguồn](https://arxiv.org/abs/1803.04189)
- 050. [Blind-spot denoising và conditional independence](050-noise2self.md) — [nguồn](https://arxiv.org/abs/1901.11365)
## Computational photography and perception

- 051. [Learning RAW-to-RGB: packing Bayer và camera pipeline](051-raw-isp.md) — [nguồn](https://arxiv.org/abs/1805.01934)
- 052. [Burst super-resolution: alignment, fusion và subpixel information](052-deep-burst.md) — [nguồn](https://arxiv.org/abs/2101.10997)
- 053. [Ghost-free HDR từ nhiều exposure và context alignment](053-hdr-transformer.md) — [nguồn](https://arxiv.org/abs/2208.05114)
- 054. [Light-field depth: epipolar-plane geometry và angular views](054-epinet.md) — [nguồn](https://arxiv.org/abs/1804.02379)
- 055. [No-reference image quality với multi-scale representation](055-musiq.md) — [nguồn](https://arxiv.org/abs/2108.05997)
- 056. [Perceptual quality qua image–language comparisons](056-clip-iqa.md) — [nguồn](https://arxiv.org/abs/2207.12396)
- 057. [Saliency prediction: fixation density, center prior và likelihood](057-deepgaze.md) — [nguồn](https://arxiv.org/abs/1610.01563)
- 058. [Gaze estimation: eyes, face và screen-coordinate geometry](058-itracker.md) — [nguồn](https://arxiv.org/abs/1606.05814)
- 059. [Synthetic-image forensics và generalization sang generator mới](059-synthetic-detection.md) — [nguồn](https://arxiv.org/abs/1912.11035)
- 060. [Neural compression: rate–distortion và hyperprior entropy model](060-learned-compression.md) — [nguồn](https://arxiv.org/abs/1802.01436)
## 3D geometry and reconstruction

- 061. [Point-set learning và permutation invariance](061-pointnet.md) — [nguồn](https://arxiv.org/abs/1612.00593)
- 062. [Hierarchical point sets: local grouping và sampling density](062-pointnet-plus.md) — [nguồn](https://arxiv.org/abs/1706.02413)
- 063. [Point-cloud attention với relative spatial encoding](063-point-transformer.md) — [nguồn](https://arxiv.org/abs/2012.09164)
- 064. [Dynamic graph convolution và feature-space neighborhoods](064-dgcnn.md) — [nguồn](https://arxiv.org/abs/1801.07829)
- 065. [Neural radiance fields và differentiable volume rendering](065-nerf.md) — [nguồn](https://arxiv.org/abs/2003.08934)
- 066. [Multiresolution hash encoding và spatial interpolation](066-instant-ngp.md) — [nguồn](https://arxiv.org/abs/2201.05989)
- 067. [3D Gaussian splatting: projection, visibility và densification](067-gaussian-splatting.md) — [nguồn](https://arxiv.org/abs/2308.04079)
- 068. [Surface reconstruction với SDF và unbiased opacity conversion](068-neus.md) — [nguồn](https://arxiv.org/abs/2106.10689)
- 069. [Implicit signed-distance geometry và latent shape completion](069-deepsdf.md) — [nguồn](https://arxiv.org/abs/1901.05103)
- 070. [Geometry không calibration: point maps và global alignment](070-dust3r.md) — [nguồn](https://arxiv.org/abs/2312.14132)
## Generative modeling

- 071. [Diffusion: forward noise và denoising score objective](071-ddpm.md) — [nguồn](https://arxiv.org/abs/2006.11239)
- 072. [Diffusion sampling như deterministic trajectory](072-ddim.md) — [nguồn](https://arxiv.org/abs/2010.02502)
- 073. [Score-based generation qua stochastic differential equations](073-score-sde.md) — [nguồn](https://arxiv.org/abs/2011.13456)
- 074. [Latent generative modeling và autoencoder bottleneck](074-latent-diffusion.md) — [nguồn](https://arxiv.org/abs/2112.10752)
- 075. [Flow matching: học vector field thay denoising chain](075-flow-matching.md) — [nguồn](https://arxiv.org/abs/2210.02747)
- 076. [Straightening transport paths và reflow](076-rectified-flow.md) — [nguồn](https://arxiv.org/abs/2209.03003)
- 077. [Consistency models: cùng quỹ đạo, nhiều noise levels](077-consistency.md) — [nguồn](https://arxiv.org/abs/2303.01469)
- 078. [Spatially controlled generation với trainable residual branch](078-controlnet.md) — [nguồn](https://arxiv.org/abs/2302.05543)
- 079. [Classifier-free guidance và trade-off fidelity–diversity](079-cfg.md) — [nguồn](https://arxiv.org/abs/2207.12598)
- 080. [Diffusion priors cho linear inverse problems](080-ddrm.md) — [nguồn](https://arxiv.org/abs/2201.11793)
## OCR and document structure

- 081. [Arbitrarily shaped text: progressive scale expansion](081-psenet.md) — [nguồn](https://arxiv.org/abs/1903.12473)
- 082. [Scene text rectification RARE→ASTER: thin-plate splines và recognition gradients](082-aster.md) — [nguồn](https://arxiv.org/abs/1603.03915)
- 083. [Permuted autoregressive scene-text recognition](083-parseq.md) — [nguồn](https://arxiv.org/abs/2207.06966)
- 084. [Iterative vision–language correction cho text recognition](084-abinet.md) — [nguồn](https://arxiv.org/abs/2103.06495)
- 085. [Scene text recognition qua visual mixing không recurrent encoder](085-svtr.md) — [nguồn](https://arxiv.org/abs/2205.00159)
- 086. [Image-to-text pretraining: vision encoder và causal text decoder](086-trocr.md) — [nguồn](https://arxiv.org/abs/2109.10282)
- 087. [OCR-free document parsing và serialized structure](087-donut.md) — [nguồn](https://arxiv.org/abs/2111.15664)
- 088. [Document understanding: text, layout và patch alignment](088-layoutlmv3.md) — [nguồn](https://arxiv.org/abs/2204.08387)
- 089. [Table structure recognition và canonical cell topology](089-table-transformer.md) — [nguồn](https://arxiv.org/abs/2110.00061)
- 090. [Handwritten mathematical expressions: bidirectional sequence decoding](090-bttr.md) — [nguồn](https://arxiv.org/abs/2105.02412)
## Scientific and structured vision

- 091. [Industrial anomaly detection với patch memory và coreset](091-patchcore.md) — [nguồn](https://arxiv.org/abs/2106.08265)
- 092. [Anomaly localization bằng Gaussian patch distributions](092-padim.md) — [nguồn](https://arxiv.org/abs/2011.08785)
- 093. [Logical anomaly detection và global structural constraints](093-loco.md) — [nguồn](https://link.springer.com/content/pdf/10.1007/s11263-022-01578-9.pdf)
- 094. [3D medical segmentation như data-driven system configuration](094-nnunet.md) — [nguồn](https://arxiv.org/abs/1809.10486)
- 095. [Cell instance segmentation qua star-convex polygons](095-stardist.md) — [nguồn](https://arxiv.org/abs/1806.03535)
- 096. [Remote-sensing change detection và semantic token interaction](096-bit-change.md) — [nguồn](https://arxiv.org/abs/2103.00208)
- 097. [Hyperspectral representation: spectral neighborhoods và cross-layer fusion](097-spectralformer.md) — [nguồn](https://arxiv.org/abs/2107.02988)
- 098. [Crowd counting như point-set prediction và one-to-one assignment](098-p2pnet.md) — [nguồn](https://arxiv.org/abs/2107.12746)
- 099. [Articulated body geometry: shape, pose và differentiable skinning](099-smpl.md) — [nguồn](https://files.is.tue.mpg.de/black/papers/SMPL2015.pdf)
- 100. [Scientific imaging: Fourier neural operators và function-space learning](100-fourier-operator.md) — [nguồn](https://arxiv.org/abs/2010.08895)
