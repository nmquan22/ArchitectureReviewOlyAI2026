# NLPV2 — 100 chủ đề nghiên cứu

Mỗi bài đi từ giới hạn của cách cũ tới cơ chế mới; có hình trích từ paper, phương trình, mini-lab và ablation. Các nhóm là bản đồ học, không phải xếp hạng độ mới hay độ khó.

## Syntax, semantics and discourse

- 001. [Dependency parsing: biaffine arc scoring và global tree constraints](001-biaffine.md) — [nguồn](https://arxiv.org/abs/1611.01734)
- 002. [Constituency parsing qua span scoring và CKY inference](002-constituency.md) — [nguồn](https://arxiv.org/abs/1805.01052)
- 003. [Semantic dependency graphs: multi-head arcs thay tree constraint](003-semantic-dependency.md) — [nguồn](https://arxiv.org/abs/1807.01396)
- 004. [Coreference resolution: span pruning và antecedent marginalization](004-span-coref.md) — [nguồn](https://arxiv.org/abs/1707.07045)
- 005. [Higher-order coreference qua iterative span refinement](005-higher-coref.md) — [nguồn](https://arxiv.org/abs/1804.05392)
- 006. [AMR semantic parsing và graph linearization](006-amr.md) — [nguồn](https://aclanthology.org/2021.emnlp-demo.16/)
- 007. [Semantic role labeling và predicate–argument structure](007-semantic-role.md) — [nguồn](https://arxiv.org/abs/1703.04826)
- 008. [Discourse parsing: elementary units, relations và document trees](008-discourse.md) — [nguồn](https://aclanthology.org/P14-1002.pdf)
- 009. [Document-level joint extraction với dynamic span graphs](009-dygie.md) — [nguồn](https://arxiv.org/abs/1909.03546)
- 010. [Unified information extraction và schema-conditioned structure](010-uie.md) — [nguồn](https://arxiv.org/abs/2203.12277)
## Structured information extraction

- 011. [Cascade relation extraction và overlapping triples](011-casrel.md) — [nguồn](https://arxiv.org/abs/1909.03227)
- 012. [Token-pair linking và handshaking representation](012-tplinker.md) — [nguồn](https://arxiv.org/abs/2010.13415)
- 013. [Global features cho joint entity, relation và event extraction](013-oneie.md) — [nguồn](https://aclanthology.org/2020.acl-main.713.pdf)
- 014. [Document-level relations như semantic segmentation](014-docunet.md) — [nguồn](https://arxiv.org/abs/2106.03618)
- 015. [Distant supervision: bag-level selective attention và label noise](015-distant-re.md) — [nguồn](https://aclanthology.org/P16-1200.pdf)
- 016. [Entity linking: bi-encoder retrieval và cross-encoder disambiguation](016-blink.md) — [nguồn](https://arxiv.org/abs/1911.03814)
- 017. [Collective entity disambiguation và global coherence](017-global-entity.md) — [nguồn](https://arxiv.org/abs/1704.04920)
- 018. [Discontinuous và nested NER qua word–word relations](018-w2ner.md) — [nguồn](https://arxiv.org/abs/2112.10070)
- 019. [Document event extraction với entity-based directed acyclic graphs](019-doc2edag.md) — [nguồn](https://arxiv.org/abs/1904.07535)
- 020. [Temporal relation extraction và multi-axis event ordering](020-temporal.md) — [nguồn](https://arxiv.org/abs/1804.07828)
## Retrieval and knowledge access

- 021. [Late-interaction retrieval và token-level MaxSim](021-colbert.md) — [nguồn](https://arxiv.org/abs/2004.12832)
- 022. [Learned sparse retrieval với vocabulary expansion](022-splade.md) — [nguồn](https://arxiv.org/abs/2107.05720)
- 023. [Hard-negative dense retrieval và asynchronous indexing](023-ance.md) — [nguồn](https://arxiv.org/abs/2007.00808)
- 024. [Retrieval-enhanced language modeling ở mức chunk](024-retro.md) — [nguồn](https://arxiv.org/abs/2112.04426)
- 025. [Fusion-in-Decoder và multi-passage evidence aggregation](025-fid.md) — [nguồn](https://arxiv.org/abs/2007.01282)
- 026. [Retrieval-augmented generation và latent document marginalization](026-rag.md) — [nguồn](https://arxiv.org/abs/2005.11401)
- 027. [Adaptive retrieval và self-reflection tokens](027-self-rag.md) — [nguồn](https://arxiv.org/abs/2310.11511)
- 028. [Recursive retrieval qua clustered document summaries](028-raptor.md) — [nguồn](https://arxiv.org/abs/2401.18059)
- 029. [Graph-based retrieval cho global sensemaking](029-graphrag.md) — [nguồn](https://arxiv.org/abs/2404.16130)
- 030. [Unsupervised contrastive retrieval và negative design](030-contriever.md) — [nguồn](https://arxiv.org/abs/2112.09118)
## Generation and transduction

- 031. [Abstractive summarization với pointer–generator mixture](031-pointer-generator.md) — [nguồn](https://arxiv.org/abs/1704.04368)
- 032. [Copy mechanism và extended output vocabulary](032-copynet.md) — [nguồn](https://arxiv.org/abs/1603.06393)
- 033. [Coverage modeling để giảm under-translation và repetition](033-coverage.md) — [nguồn](https://arxiv.org/abs/1601.04811)
- 034. [Non-autoregressive translation và latent fertility](034-nat.md) — [nguồn](https://arxiv.org/abs/1711.02281)
- 035. [Iterative masked generation và confidence-based refinement](035-mask-predict.md) — [nguồn](https://arxiv.org/abs/1904.09324)
- 036. [Edit-based generation: deletion và insertion thay next-token loop](036-levenshtein.md) — [nguồn](https://arxiv.org/abs/1905.11006)
- 037. [Grammatical error correction như token edit classification](037-gector.md) — [nguồn](https://arxiv.org/abs/2005.12592)
- 038. [Flexible text editing: tagging, reordering và span insertion](038-felix.md) — [nguồn](https://arxiv.org/abs/2003.10687)
- 039. [Text simplification với controllable generation và mined pairs](039-muss.md) — [nguồn](https://arxiv.org/abs/2005.00352)
- 040. [Lexically constrained generation và grid beam search](040-constrained-beam.md) — [nguồn](https://arxiv.org/abs/1704.07138)
## Programs, tables and numerical reasoning

- 041. [Text-to-SQL qua relation-aware schema encoding](041-ratsql.md) — [nguồn](https://arxiv.org/abs/1911.04942)
- 042. [Incremental constrained decoding bằng parser state](042-picard.md) — [nguồn](https://arxiv.org/abs/2109.05093)
- 043. [Grammar-based semantic parsing và transition systems](043-tranx.md) — [nguồn](https://arxiv.org/abs/1810.02720)
- 044. [Table question answering với cell selection và aggregation](044-tapas.md) — [nguồn](https://arxiv.org/abs/2004.02349)
- 045. [Numerical reasoning qua number graph và comparison operations](045-numnet.md) — [nguồn](https://arxiv.org/abs/1910.06701)
- 046. [Math word problems: quantity graphs và expression-tree decoding](046-graph2tree.md) — [nguồn](https://aclanthology.org/2020.acl-main.362.pdf)
- 047. [Program synthesis qua learned search guidance](047-deepcoder.md) — [nguồn](https://arxiv.org/abs/1611.01989)
- 048. [Identifier-aware code representation và generation](048-codet5.md) — [nguồn](https://arxiv.org/abs/2109.00859)
- 049. [Code representation với data-flow edges](049-graphcodebert.md) — [nguồn](https://arxiv.org/abs/2009.08366)
- 050. [Program decoding với partial execution constraints](050-execution-guidance.md) — [nguồn](https://arxiv.org/abs/1807.03100)
## Sequence architectures and memory

- 051. [Segment recurrence và relative positional attention](051-transformer-xl.md) — [nguồn](https://arxiv.org/abs/1901.02860)
- 052. [Long-term language memory và learned compression](052-compressive.md) — [nguồn](https://arxiv.org/abs/1911.05507)
- 053. [LSH attention và reversible sequence layers](053-reformer.md) — [nguồn](https://arxiv.org/abs/2001.04451)
- 054. [Linear attention qua positive random features](054-performer.md) — [nguồn](https://arxiv.org/abs/2009.14794)
- 055. [Retention: parallel training và recurrent inference](055-retnet.md) — [nguồn](https://arxiv.org/abs/2307.08621)
- 056. [Structured state-space sequence models và convolution kernels](056-s4.md) — [nguồn](https://arxiv.org/abs/2111.00396)
- 057. [Selective state spaces và input-dependent recurrence](057-mamba.md) — [nguồn](https://arxiv.org/abs/2312.00752)
- 058. [Receptance-weighted recurrence và time-mixing language models](058-rwkv.md) — [nguồn](https://arxiv.org/abs/2305.13048)
- 059. [Long convolutions, gating và subquadratic sequence modeling](059-hyena.md) — [nguồn](https://arxiv.org/abs/2302.10866)
- 060. [Sparse mixture-of-experts: routing, capacity và load balance](060-switch.md) — [nguồn](https://arxiv.org/abs/2101.03961)
## Multilingual and discrete representation

- 061. Unigram tokenization, segmentation uncertainty và subword regularization — [nguồn](https://arxiv.org/abs/1804.10959)
- 062. Tokenization-free modeling với character downsampling — [nguồn](https://arxiv.org/abs/2103.06874)
- 063. Byte-level text-to-text và computational trade-offs — [nguồn](https://arxiv.org/abs/2105.13626)
- 064. Gradient-based subword tokenization và soft block selection — [nguồn](https://arxiv.org/abs/2106.12672)
- 065. Morphological inflection với character transduction và feature bundles — [nguồn](https://aclanthology.org/W16-2007.pdf)
- 066. Unsupervised translation: denoising và back-translation — [nguồn](https://arxiv.org/abs/1710.11041)
- 067. Cross-lingual word alignment và orthogonal mapping — [nguồn](https://arxiv.org/abs/1710.04087)
- 068. Multilingual transfer, language imbalance và sparse experts — [nguồn](https://arxiv.org/abs/2207.04672)
- 069. Simultaneous translation: wait-k và latency–quality frontier — [nguồn](https://arxiv.org/abs/1810.08398)
- 070. Speech–text unification qua discrete unit representation — [nguồn](https://arxiv.org/abs/2210.03730)
## Learning, adaptation and optimization

- 071. Pattern-exploiting training và label verbalizers — [nguồn](https://arxiv.org/abs/2001.07676)
- 072. Few-shot task adaptation và meta-learned classifiers — [nguồn](https://arxiv.org/abs/1911.03863)
- 073. Sentence contrastive learning, dropout views và anisotropy — [nguồn](https://arxiv.org/abs/2104.08821)
- 074. Data-efficient task learning bằng contrastive sentence pairs — [nguồn](https://arxiv.org/abs/2209.11055)
- 075. Data selection qua importance resampling trong feature space — [nguồn](https://arxiv.org/abs/2302.03169)
- 076. Multi-task gradient conflict và projection methods — [nguồn](https://arxiv.org/abs/2001.06782)
- 077. Intermediate-layer distillation và task-specific compression — [nguồn](https://arxiv.org/abs/1909.10351)
- 078. Low-rank adaptation và effective update subspaces — [nguồn](https://arxiv.org/abs/2106.09685)
- 079. Preference learning từ implicit reward tới direct objective — [nguồn](https://arxiv.org/abs/2305.18290)
- 080. Selective prediction: answerability, abstention và domain shift — [nguồn](https://arxiv.org/abs/2006.09462)
## Forensics, privacy and interpretability

- 081. Authorship style-change detection và document segmentation — [nguồn](https://ceur-ws.org/Vol-4283/paper413.pdf)
- 082. AI-text detection qua curvature của log-probability — [nguồn](https://arxiv.org/abs/2301.11305)
- 083. Text watermarking qua keyed token partitions và hypothesis testing — [nguồn](https://arxiv.org/abs/2301.10226)
- 084. AI-text forensics dưới domain, decoding và adversarial shift — [nguồn](https://arxiv.org/abs/2405.07940)
- 085. Training-data detection bằng low-probability token statistics — [nguồn](https://arxiv.org/abs/2310.16789)
- 086. Privacy-preserving text learning và per-example gradient clipping — [nguồn](https://arxiv.org/abs/1607.00133)
- 087. Text adversarial attacks qua directional derivative — [nguồn](https://arxiv.org/abs/1712.06751)
- 088. Rationale extraction và faithfulness của explanations — [nguồn](https://arxiv.org/abs/1911.03429)
- 089. Causal localization trong network qua corruption và restoration — [nguồn](https://arxiv.org/abs/2202.05262)
- 090. Sparse feature dictionaries và mechanistic interpretability — [nguồn](https://arxiv.org/abs/2309.08600)
## Language science and grounded evaluation

- 091. Neural topic models với word-embedding geometry — [nguồn](https://arxiv.org/abs/1907.04907)
- 092. Word-sense disambiguation qua context–gloss matching — [nguồn](https://arxiv.org/abs/1908.07245)
- 093. Lexical complexity prediction: ordinal difficulty và context — [nguồn](https://aclanthology.org/2021.semeval-1.1.pdf)
- 094. Automated essay scoring và ordinal quality modeling — [nguồn](https://aclanthology.org/D16-1193.pdf)
- 095. Narrative completion và commonsense event coherence — [nguồn](https://aclanthology.org/N16-1098.pdf)
- 096. Abductive reasoning: giải thích tốt nhất giữa hai observations — [nguồn](https://arxiv.org/abs/1908.05739)
- 097. Fact verification: evidence retrieval và claim–evidence inference — [nguồn](https://arxiv.org/abs/1803.05355)
- 098. Fine-grained factuality qua atomic facts và evidence — [nguồn](https://arxiv.org/abs/2305.14251)
- 099. Visually rich document retrieval không phụ thuộc OCR text-only — [nguồn](https://arxiv.org/abs/2407.01449)
- 100. Mass knowledge editing và interactions giữa nhiều updates — [nguồn](https://arxiv.org/abs/2210.07229)
