# Rà soát phạm vi Olympic AI

Ưu tiên ôn Olympic AI Vision/NLP một GPU; quyết định phạm vi, không tuyên bố các hướng bị bỏ không thể xuất hiện trong mọi kỳ thi.

Giữ 225/264 chương; bỏ 39 chương và code/HTML/crop tương ứng. Giữ ID cũ để links/progress còn ý nghĩa. Bản trước thay đổi vẫn có trong git history. Các chương cùng task được nối vào project chung; baseline có code không đồng nghĩa đã reproduction mọi paper.

| ID | Chủ đề bị bỏ | Lý do |
|---|---|---|
| cvv2-039 | Event-based vision: tích lũy events và tái dựng recurrent | Event-camera acquisition/reconstruction cần sensor stream và protocol riêng; ngoài tuyến ảnh/video thông dụng của bộ luyện. |
| cvv2-053 | Ghost-free HDR từ nhiều exposure và context alignment | Multi-exposure HDR phụ thuộc capture/alignment chuyên biệt; ưu tiên restoration/SR có dữ liệu và loss trực tiếp hơn. |
| cvv2-054 | Light-field depth: epipolar-plane geometry và angular views | Light-field angular views/epipolar acquisition chuyên dụng; stereo/depth đã giữ cơ chế correspondence cần luyện. |
| cvv2-060 | Neural compression: rate–distortion và hyperprior entropy model | Learned entropy coding/rate-distortion cần codec/evaluator chuyên dụng; ngoài mục tiêu task Vision/NLP hiện tại. |
| cvv2-065 | Neural radiance fields và differentiable volume rendering | Scene-scale neural rendering/surface reconstruction cần camera/renderer và pipeline riêng; bỏ khỏi lộ trình Olympic hiện tại, giữ point-set learning cơ bản. |
| cvv2-066 | Multiresolution hash encoding và spatial interpolation | Scene-scale neural rendering/surface reconstruction cần camera/renderer và pipeline riêng; bỏ khỏi lộ trình Olympic hiện tại, giữ point-set learning cơ bản. |
| cvv2-067 | 3D Gaussian splatting: projection, visibility và densification | Scene-scale neural rendering/surface reconstruction cần camera/renderer và pipeline riêng; bỏ khỏi lộ trình Olympic hiện tại, giữ point-set learning cơ bản. |
| cvv2-068 | Surface reconstruction với SDF và unbiased opacity conversion | Scene-scale neural rendering/surface reconstruction cần camera/renderer và pipeline riêng; bỏ khỏi lộ trình Olympic hiện tại, giữ point-set learning cơ bản. |
| cvv2-069 | Implicit signed-distance geometry và latent shape completion | Scene-scale neural rendering/surface reconstruction cần camera/renderer và pipeline riêng; bỏ khỏi lộ trình Olympic hiện tại, giữ point-set learning cơ bản. |
| cvv2-070 | Geometry không calibration: point maps và global alignment | Scene-scale neural rendering/surface reconstruction cần camera/renderer và pipeline riêng; bỏ khỏi lộ trình Olympic hiện tại, giữ point-set learning cơ bản. |
| cvv2-073 | Score-based generation qua stochastic differential equations | Score-SDE formalism chuyên sâu; small-image DDPM vẫn được giữ làm project generative cơ bản. |
| cvv2-074 | Latent generative modeling và autoencoder bottleneck | Latent diffusion cần pretraining autoencoder và generator lớn; không ưu tiên trong phạm vi một GPU và ít dữ liệu. |
| cvv2-076 | Straightening transport paths và reflow | Reflow/transport straightening phụ thuộc generative pipeline nhiều giai đoạn; giữ flow-matching concept ở chương 75. |
| cvv2-077 | Consistency models: cùng quỹ đạo, nhiều noise levels | Consistency distillation/training đòi teacher/trajectory protocol riêng; chưa có baseline thi trực tiếp trong bộ này. |
| cvv2-078 | Spatially controlled generation với trainable residual branch | ControlNet phụ thuộc pretrained diffusion backbone và control data; ngoài phạm vi scratch/task baselines hiện tại. |
| cvv2-080 | Diffusion priors cho linear inverse problems | Diffusion inverse-problem solver phụ thuộc pretrained prior và measurement model chuyên biệt. |
| cvv2-099 | Articulated body geometry: shape, pose và differentiable skinning | SMPL fitting/skinning cần body model và geometry supervision chuyên biệt; ngoài tuyến landmark 2D/point sets đã giữ. |
| cvv2-100 | Scientific imaging: Fourier neural operators và function-space learning | Fourier neural operator cho function-space/PDE benchmarks; chưa phải tuyến bài Vision/NLP ưu tiên của bộ luyện. |
| nlpv2-024 | Retrieval-enhanced language modeling ở mức chunk | RETRO yêu cầu LM pretraining và large retrieval corpus; giữ dense/late-interaction retrieval nhỏ. |
| nlpv2-027 | Adaptive retrieval và self-reflection tokens | Self-RAG yêu cầu reflection-token training và generative retrieval pipeline lớn. |
| nlpv2-028 | Recursive retrieval qua clustered document summaries | RAPTOR summary indexing là hệ thống LLM/document processing, phụ thuộc generative summarizer. |
| nlpv2-029 | Graph-based retrieval cho global sensemaking | GraphRAG indexing/global sensemaking là hệ thống LLM nhiều giai đoạn, ngoài scratch/task baselines. |
| nlpv2-047 | Program synthesis qua learned search guidance | Program synthesis DSL/search chuyên biệt; ưu tiên constrained decoding và numerical/candidate reasoning đã giữ. |
| nlpv2-048 | Identifier-aware code representation và generation | CodeT5 pretraining trên source-code corpus ngoài tuyến NLP tự nhiên hiện tại. |
| nlpv2-049 | Code representation với data-flow edges | GraphCodeBERT cần data-flow extraction và code pretraining đặc thù. |
| nlpv2-052 | Long-term language memory và learned compression | Compressive memory huấn luyện long-context LM chuyên sâu; giữ Transformer-XL/linear-attention nền tảng. |
| nlpv2-053 | LSH attention và reversible sequence layers | LSH/reversible attention tăng độ phức tạp implementation; ngoài ưu tiên baseline thi, giữ Transformer/Performer. |
| nlpv2-055 | Retention: parallel training và recurrent inference | Retention LM scaling/inference chuyên sâu; giữ các encoder scratch phổ thông và SSM nền tảng. |
| nlpv2-058 | Receptance-weighted recurrence và time-mixing language models | RWKV LM training/inference là tuyến architecture chuyên sâu ngoài priority của bộ luyện. |
| nlpv2-059 | Long convolutions, gating và subquadratic sequence modeling | Hyena long-convolution LM scaling ngoài tuyến bài ngắn/structured prediction hiện tại. |
| nlpv2-060 | Sparse mixture-of-experts: routing, capacity và load balance | Sparse MoE routing/distributed capacity phục vụ pretraining lớn hơn mục tiêu một GPU. |
| nlpv2-068 | Multilingual transfer, language imbalance và sparse experts | NLLB mining/multilingual MoE phụ thuộc data/compute quy mô lớn; giữ tokenization và low-resource transduction. |
| nlpv2-070 | Speech–text unification qua discrete unit representation | SpeechUT unification cần speech/text unit pretraining; ngoài phạm vi Vision/NLP hiện tại, cần bộ Audio riêng. |
| nlpv2-079 | Preference learning từ implicit reward tới direct objective | DPO preference alignment đòi preference pairs/reference policy; ngoài supervised task pipeline hiện tại. |
| nlpv2-085 | Training-data detection bằng low-probability token statistics | Membership inference/training-data provenance là privacy audit protocol, ngoài mục tiêu luyện task hiện tại. |
| nlpv2-086 | Privacy-preserving text learning và per-example gradient clipping | DP-SGD đòi privacy accountant và privacy/utility protocol; ngoài scope scoring của bộ luyện. |
| nlpv2-098 | Fine-grained factuality qua atomic facts và evidence | FActScore pipeline phụ thuộc atomic-fact extraction và evidence verification bằng hệ thống lớn; FEVER/evidence reasoning vẫn giữ. |
| nlpv2-099 | Visually rich document retrieval không phụ thuộc OCR text-only | ColPali cần pretrained multimodal document model và index riêng; giữ OCR/document basics và text late interaction. |
| nlpv2-100 | Mass knowledge editing và interactions giữa nhiều updates | Mass knowledge editing trên pretrained LM là mục tiêu chuyên biệt, ngoài scratch/adaptation baselines hiện tại. |
