# NLPv2 — 100 chủ đề nghiên cứu

Danh mục chọn theo cơ chế và họ vấn đề; không sắp theo lịch sử bài tập cá nhân, không giới hạn theo training 5 giờ. Từng bài sẽ đi vào giả định, phương trình, inference, hình paper và giới hạn thực nghiệm. Danh mục này không tuyên bố tất cả mô hình đều có thể train đầy đủ trên GPU thi.

## Syntax, semantics and discourse

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 001 | Dependency parsing: biaffine arc scoring và global tree constraints | [Paper](https://arxiv.org/abs/1611.01734) |
| 002 | Constituency parsing qua span scoring và CKY inference | [Paper](https://arxiv.org/abs/1805.01052) |
| 003 | Semantic dependency graphs: multi-head arcs thay tree constraint | [Paper](https://arxiv.org/abs/1808.09101) |
| 004 | Coreference resolution: span pruning và antecedent marginalization | [Paper](https://arxiv.org/abs/1707.07045) |
| 005 | Higher-order coreference qua iterative span refinement | [Paper](https://arxiv.org/abs/1804.05392) |
| 006 | AMR semantic parsing và graph linearization | [Paper](https://arxiv.org/abs/2010.09930) |
| 007 | Semantic role labeling và predicate–argument structure | [Paper](https://arxiv.org/abs/1703.04826) |
| 008 | Discourse parsing: elementary units, relations và document trees | [Paper](https://aclanthology.org/P14-1005.pdf) |
| 009 | Document-level joint extraction với dynamic span graphs | [Paper](https://arxiv.org/abs/1909.01379) |
| 010 | Unified information extraction và schema-conditioned structure | [Paper](https://arxiv.org/abs/2203.12277) |
## Structured information extraction

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 011 | Cascade relation extraction và overlapping triples | [Paper](https://arxiv.org/abs/1909.03227) |
| 012 | Token-pair linking và handshaking representation | [Paper](https://arxiv.org/abs/2010.13415) |
| 013 | Global features cho joint entity, relation và event extraction | [Paper](https://arxiv.org/abs/2005.00889) |
| 014 | Document-level relations như semantic segmentation | [Paper](https://arxiv.org/abs/2106.06295) |
| 015 | Distant supervision: bag-level selective attention và label noise | [Paper](https://aclanthology.org/P16-1200.pdf) |
| 016 | Entity linking: bi-encoder retrieval và cross-encoder disambiguation | [Paper](https://arxiv.org/abs/1911.03814) |
| 017 | Collective entity disambiguation và global coherence | [Paper](https://arxiv.org/abs/1704.04923) |
| 018 | Discontinuous và nested NER qua word–word relations | [Paper](https://arxiv.org/abs/2112.10070) |
| 019 | Document event extraction với entity-based directed acyclic graphs | [Paper](https://arxiv.org/abs/1904.07535) |
| 020 | Temporal relation extraction và multi-axis event ordering | [Paper](https://arxiv.org/abs/1808.07815) |
## Retrieval and knowledge access

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 021 | Late-interaction retrieval và token-level MaxSim | [Paper](https://arxiv.org/abs/2004.12832) |
| 022 | Learned sparse retrieval với vocabulary expansion | [Paper](https://arxiv.org/abs/2107.05720) |
| 023 | Hard-negative dense retrieval và asynchronous indexing | [Paper](https://arxiv.org/abs/2007.00808) |
| 024 | Retrieval-enhanced language modeling ở mức chunk | [Paper](https://arxiv.org/abs/2112.04426) |
| 025 | Fusion-in-Decoder và multi-passage evidence aggregation | [Paper](https://arxiv.org/abs/2007.01282) |
| 026 | Retrieval-augmented generation và latent document marginalization | [Paper](https://arxiv.org/abs/2005.11401) |
| 027 | Adaptive retrieval và self-reflection tokens | [Paper](https://arxiv.org/abs/2310.11511) |
| 028 | Recursive retrieval qua clustered document summaries | [Paper](https://arxiv.org/abs/2401.18059) |
| 029 | Graph-based retrieval cho global sensemaking | [Paper](https://arxiv.org/abs/2404.16130) |
| 030 | Unsupervised contrastive retrieval và negative design | [Paper](https://arxiv.org/abs/2112.09118) |
## Generation and transduction

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 031 | Abstractive summarization với pointer–generator mixture | [Paper](https://arxiv.org/abs/1704.04368) |
| 032 | Copy mechanism và extended output vocabulary | [Paper](https://arxiv.org/abs/1603.06393) |
| 033 | Coverage modeling để giảm under-translation và repetition | [Paper](https://arxiv.org/abs/1601.04811) |
| 034 | Non-autoregressive translation và latent fertility | [Paper](https://arxiv.org/abs/1711.02281) |
| 035 | Iterative masked generation và confidence-based refinement | [Paper](https://arxiv.org/abs/1904.09324) |
| 036 | Edit-based generation: deletion và insertion thay next-token loop | [Paper](https://arxiv.org/abs/1905.11006) |
| 037 | Grammatical error correction như token edit classification | [Paper](https://arxiv.org/abs/2005.12592) |
| 038 | Flexible text editing: tagging, reordering và span insertion | [Paper](https://arxiv.org/abs/2003.10687) |
| 039 | Text simplification với controllable generation và mined pairs | [Paper](https://arxiv.org/abs/2005.00352) |
| 040 | Lexically constrained generation và grid beam search | [Paper](https://arxiv.org/abs/1704.07138) |
## Programs, tables and numerical reasoning

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 041 | Text-to-SQL qua relation-aware schema encoding | [Paper](https://arxiv.org/abs/1911.04942) |
| 042 | Incremental constrained decoding bằng parser state | [Paper](https://arxiv.org/abs/2109.05093) |
| 043 | Grammar-based semantic parsing và transition systems | [Paper](https://arxiv.org/abs/1806.07897) |
| 044 | Table question answering với cell selection và aggregation | [Paper](https://arxiv.org/abs/2004.02349) |
| 045 | Numerical reasoning qua number graph và comparison operations | [Paper](https://arxiv.org/abs/1907.03950) |
| 046 | Math word problems: quantity graphs và expression-tree decoding | [Paper](https://arxiv.org/abs/2004.00443) |
| 047 | Program synthesis qua learned search guidance | [Paper](https://arxiv.org/abs/1611.01989) |
| 048 | Identifier-aware code representation và generation | [Paper](https://arxiv.org/abs/2109.00859) |
| 049 | Code representation với data-flow edges | [Paper](https://arxiv.org/abs/2009.08366) |
| 050 | Program decoding với partial execution constraints | [Paper](https://arxiv.org/abs/1807.03100) |
## Sequence architectures and memory

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 051 | Segment recurrence và relative positional attention | [Paper](https://arxiv.org/abs/1901.02860) |
| 052 | Long-term language memory và learned compression | [Paper](https://arxiv.org/abs/1911.05507) |
| 053 | LSH attention và reversible sequence layers | [Paper](https://arxiv.org/abs/2001.04451) |
| 054 | Linear attention qua positive random features | [Paper](https://arxiv.org/abs/2009.14794) |
| 055 | Retention: parallel training và recurrent inference | [Paper](https://arxiv.org/abs/2307.08621) |
| 056 | Structured state-space sequence models và convolution kernels | [Paper](https://arxiv.org/abs/2111.00396) |
| 057 | Selective state spaces và input-dependent recurrence | [Paper](https://arxiv.org/abs/2312.00752) |
| 058 | Receptance-weighted recurrence và time-mixing language models | [Paper](https://arxiv.org/abs/2305.13048) |
| 059 | Long convolutions, gating và subquadratic sequence modeling | [Paper](https://arxiv.org/abs/2302.10866) |
| 060 | Sparse mixture-of-experts: routing, capacity và load balance | [Paper](https://arxiv.org/abs/2101.03961) |
## Multilingual and discrete representation

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 061 | Unigram tokenization, segmentation uncertainty và subword regularization | [Paper](https://arxiv.org/abs/1804.10959) |
| 062 | Tokenization-free modeling với character downsampling | [Paper](https://arxiv.org/abs/2103.06874) |
| 063 | Byte-level text-to-text và computational trade-offs | [Paper](https://arxiv.org/abs/2105.13626) |
| 064 | Gradient-based subword tokenization và soft block selection | [Paper](https://arxiv.org/abs/2106.12672) |
| 065 | Morphological inflection với character transduction và feature bundles | [Paper](https://aclanthology.org/K16-2001.pdf) |
| 066 | Unsupervised translation: denoising và back-translation | [Paper](https://arxiv.org/abs/1710.11041) |
| 067 | Cross-lingual word alignment và orthogonal mapping | [Paper](https://arxiv.org/abs/1710.04087) |
| 068 | Multilingual transfer, language imbalance và sparse experts | [Paper](https://arxiv.org/abs/2207.04672) |
| 069 | Simultaneous translation: wait-k và latency–quality frontier | [Paper](https://arxiv.org/abs/1810.08398) |
| 070 | Speech–text unification qua discrete unit representation | [Paper](https://arxiv.org/abs/2210.03730) |
## Learning, adaptation and optimization

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 071 | Pattern-exploiting training và label verbalizers | [Paper](https://arxiv.org/abs/2001.07676) |
| 072 | Few-shot task adaptation và meta-learned classifiers | [Paper](https://arxiv.org/abs/1911.03863) |
| 073 | Sentence contrastive learning, dropout views và anisotropy | [Paper](https://arxiv.org/abs/2104.08821) |
| 074 | Data-efficient task learning bằng contrastive sentence pairs | [Paper](https://arxiv.org/abs/2209.11055) |
| 075 | Data selection qua importance resampling trong feature space | [Paper](https://arxiv.org/abs/2302.03169) |
| 076 | Multi-task gradient conflict và projection methods | [Paper](https://arxiv.org/abs/2001.06782) |
| 077 | Intermediate-layer distillation và task-specific compression | [Paper](https://arxiv.org/abs/1909.10351) |
| 078 | Low-rank adaptation và effective update subspaces | [Paper](https://arxiv.org/abs/2106.09685) |
| 079 | Preference learning từ implicit reward tới direct objective | [Paper](https://arxiv.org/abs/2305.18290) |
| 080 | Selective prediction: answerability, abstention và domain shift | [Paper](https://arxiv.org/abs/2006.09462) |
## Forensics, privacy and interpretability

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 081 | Authorship style-change detection và document segmentation | [Paper](https://pan.webis.de/clef25/pan25-web/style-change-detection.html) |
| 082 | AI-text detection qua curvature của log-probability | [Paper](https://arxiv.org/abs/2301.11305) |
| 083 | Text watermarking qua keyed token partitions và hypothesis testing | [Paper](https://arxiv.org/abs/2301.10226) |
| 084 | AI-text forensics dưới domain, decoding và adversarial shift | [Paper](https://arxiv.org/abs/2405.07940) |
| 085 | Training-data detection bằng low-probability token statistics | [Paper](https://arxiv.org/abs/2310.16789) |
| 086 | Privacy-preserving text learning và per-example gradient clipping | [Paper](https://arxiv.org/abs/1607.00133) |
| 087 | Text adversarial attacks qua directional derivative | [Paper](https://arxiv.org/abs/1712.06751) |
| 088 | Rationale extraction và faithfulness của explanations | [Paper](https://arxiv.org/abs/1911.03429) |
| 089 | Causal localization trong network qua corruption và restoration | [Paper](https://arxiv.org/abs/2202.05262) |
| 090 | Sparse feature dictionaries và mechanistic interpretability | [Paper](https://arxiv.org/abs/2309.08600) |
## Language science and grounded evaluation

| # | Chủ đề | Paper xuất phát |
| --- | --- | --- |
| 091 | Neural topic models với word-embedding geometry | [Paper](https://arxiv.org/abs/1907.04907) |
| 092 | Word-sense disambiguation qua context–gloss matching | [Paper](https://arxiv.org/abs/1908.07245) |
| 093 | Lexical complexity prediction: ordinal difficulty và context | [Paper](https://aclanthology.org/2021.semeval-1.1.pdf) |
| 094 | Automated essay scoring và ordinal quality modeling | [Paper](https://aclanthology.org/D16-1193.pdf) |
| 095 | Narrative completion và commonsense event coherence | [Paper](https://aclanthology.org/N16-1098.pdf) |
| 096 | Abductive reasoning: giải thích tốt nhất giữa hai observations | [Paper](https://arxiv.org/abs/1908.05739) |
| 097 | Fact verification: evidence retrieval và claim–evidence inference | [Paper](https://arxiv.org/abs/1803.05355) |
| 098 | Fine-grained factuality qua atomic facts và evidence | [Paper](https://arxiv.org/abs/2305.14251) |
| 099 | Visually rich document retrieval không phụ thuộc OCR text-only | [Paper](https://arxiv.org/abs/2407.01449) |
| 100 | Mass knowledge editing và interactions giữa nhiều updates | [Paper](https://arxiv.org/abs/2210.07229) |
