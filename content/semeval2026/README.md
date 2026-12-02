# SemEval 2026 — winner solutions, kiến trúc và quyết định thực nghiệm

**13 task · 26 system papers đối chiếu · 13 hình/bảng gốc · code từng cell · ablation có mục tiêu.**

Đọc trực tiếp toàn bộ trên trang: bài toán → track/thứ hạng → winner/runner-up hoặc đồng dẫn đầu → kỹ thuật → experiment → baseline nâng từng bước → khi nào đổi hướng → code. Hình có nguồn, trang PDF và nút phóng to; code có nút Copy.

> **Phân biệt bằng chứng:** bảng ranking ưu tiên official task overview; system paper được dùng để đọc architecture và experiments. Best system paper award không đồng nghĩa winner leaderboard. Dev/CV, official test, public/tentative và post-evaluation được ghi riêng. Bậc A0–A3, diagnostic rules và code minh họa là đề xuất thực hành, chưa được train để tái lập điểm paper. Nhiều top solutions dùng pretrained LLM/VLM, teacher hoặc API: trong luật scratch, chỉ chuyển cơ chế được phép.

Nguồn danh mục: [SemEval 2026 official tasks](https://semeval.github.io/SemEval2026/tasks.html) · [Proceedings ACL Anthology](https://aclanthology.org/volumes/2026.semeval-1/). Tra cứu và đọc nguồn ngày **03/12/2026**.

## Bản đồ 13 task

| Task | Chủ đề / tensor contract | Ưu tiên thực hành 5 giờ | Cơ chế nên học |
| --- | --- | --- | --- |
| 1 | Constrained humor generation — Keyword pair/news headline hoặc GIF → joke/caption đúng constraints; người đánh giá so cặp để lập Elo ranking. | Chọn subproblem phù hợp luật | Pairwise preferences · audience shift · Elo uncertainty |
| 2 | Longitudinal affect — Chuỗi essays/feeling words theo người → VA hiện tại (ST1), state change (2a), disposition change giữa hai groups (2b). | Cao | BiLSTM trajectories · user split · group differences |
| 3 | DimABSA / dimensional sentiment — Track A: (1) aspect cho sẵn → VA, chấm RMSE; (2) trích aspect–opinion + VA; (3) thêm category vào quadruplet, chấm cF1. Track B là DimStance. | Cao | Aspect VA · cF1 · retrieval demos · consensus |
| 4 | Narrative similarity — Track A: anchor story + B/C → chọn chuyện giống hơn; Track B học narrative representation phục vụ ranking. | Cao | Vote margins · component decomposition · routing |
| 5 | Word-sense plausibility — Story + ambiguous sentence + một word sense → plausibility rating 1–5; đánh giá accuracy within annotator SD và Spearman. | Chọn subproblem phù hợp luật | Joint regression–generation · annotator variance |
| 6 | Political evasion detection — Question–answer chính trị → clarity level (3 lớp) và evasion strategy (9 lớp) theo taxonomy hai tầng. | Chọn subproblem phù hợp luật | Coarse/fine taxonomy · asymmetric verification · gating |
| 7 | Cross-cultural everyday knowledge — Country/culture-specific question → short answer hoặc multiple-choice answer. Benchmark strictly evaluation-only, không dùng để train/few-shot/model modification. | Chọn subproblem phù hợp luật | Culture-aware QA · answer-text consensus · caching |
| 8 | Multi-turn RAG evaluation — A retrieve; B generate với reference passages; C retrieve+generate. Hội thoại có unanswerable, underspecified, non-standalone và unclear turns. | Chọn subproblem phù hợp luật | Answerability · candidate judges · query diversity |
| 9 | Multilingual polarization — ST1 polarization presence; ST2 polarization types; ST3 manifestations, trên 22 ngôn ngữ. Multi-label không tương đương softmax một class. | Cao | SFP vocabulary head · sigmoid · taxonomy |
| 10 | Conspiracy markers and detection — ST1 trích Actor/Action/Effect/Victim spans; ST2 phát hiện conspiracy endorsement. Hai target và metrics khác nhau. | Chọn subproblem phù hợp luật | Retrieval examples · negative gates · encoder–LLM fusion |
| 11 | Content versus formal logic — Syllogisms → validity; có English/multilingual và noisy premises. Đánh giá accuracy cùng total content effect (TCE), gộp thành combined score. | Chọn subproblem phù hợp luật | Content effects · synthetic structure · symbolic checks |
| 12 | Evidence-grounded causal reasoning — Target event + documents + 4 candidate causes → một tập options đúng, có thể nhiều đáp án. Exact set=1; nonempty proper subset gold=.5; có false positive=0. | Chọn subproblem phù hợp luật | Graph retrieval · option surprisal · precise set decoding |
| 13 | Machine-generated code — ST1/A: human–machine detection; B: generator attribution; C: fine-grained Human/AI/Hybrid/Adversarial classes. | Cao | Sliding-window MIL · stacking · domain shift |

## Thứ hạng gắn đúng track

| Task / track | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| 1 — Subtask A / Chinese / official statistical ranks | lmfaoooo: rank 1, Elo 1081 [1031,1127] | BAHAHA: rank 2, Elo 988 [945,1033] | Elo + 95% confidence intervals; rank có nhóm hòa |
| 2 — Subtask 2b / V&A average Pearson / submitted teams | UAlberta: 0.503 | NLPGroup8: 0.371 | Average Pearson r ↑ |
| 3 — Track A / Subtask 2 DimASTE / English restaurant | Takoyaki: 0.7021 | nchellwig: 0.6985 | Continuous F1 (cF1) ↑ |
| 4 — Track A / official test | COGNAC: 78.00% | FactUEP: 75.75% | Accuracy ↑ |
| 5 — Official final average of accuracy-within-SD and Spearman | SRCB: 0.895 (overview làm tròn) | UAlberta: 0.882 | Average ↑ |
| 6 — Subtask 1 clarity / official hidden test | TeleAI: 0.89 | AsymVerify: 0.85 | Macro-F1 ↑ |
| 7 — MCQ / new BLEnD language-region pairs / official table | GUIR: 94.81 | uir-cis-7: 94.28 | Average accuracy (%) ↑ |
| 8 — Subtask B / generation with reference passages | RaguTeam: 0.783 | AILS-NTUA: 0.770 | Conditioned harmonic mean ↑ |
| 9 — Subtask 1 / English / official table | UTokyo Tsuruoka Lab: 0.825 | PolDeck: 0.819 | Macro-F1 ↑ |
| 10 — Subtask 2 / conspiracy detection | NJUST_KMG: ~0.89 (paper 0.8874) | mdok-style: ~0.78 | F1 theo official overview ↑ |
| 11 — Subtask 1 English / official combined score | HABIB_TAZ: 100 / TCE 0 (đồng dẫn đầu) | YNU-HPCC: 100 / TCE 0 (đồng dẫn đầu) | Combined Score ↑; TCE ↓ |
| 12 — Official instance-based partial-credit score | AILS-NTUA: 0.95 | d-itlab: 0.91 | Mean partial-credit score ↑ |
| 13 — Subtask C / official macro-F1 | YoungDSMLKZ: 0.78546 | TeleAI: 0.73332 | Macro-F1 ↑ |

**Liên hệ bài bạn đang luyện:** Task 3 DimABSA được tách rõ given-aspect VA regression (RMSE) và structured tuple extraction (cF1). Task 2 có một ví dụ thật về Transformer features + BiLSTM, nhưng linear baseline vẫn rất mạnh; không suy một architecture hybrid luôn thắng trên ít dữ liệu.

## Cell 0 — import chung

Các code cell dưới đây là module nhỏ để học. Đọc tensor contract và comment trước khi nối vào DataLoader/training loop. Chúng không tự tải weights, không gọi API và không có benchmark outputs giả.

```python
from collections import Counter, defaultdict
import json
import unicodedata
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
```

## Task 1. MWAHAHA — generate nhiều chưa đủ, phải học chọn {#task-1}

**Input/output:** Keyword pair/news headline hoặc GIF → joke/caption đúng constraints; người đánh giá so cặp để lập Elo ranking.

**Ví dụ:** Hai joke đều dùng đủ hai từ bắt buộc nhưng chỉ một câu tạo được bất ngờ; accuracy kiểm tra constraint không đo được mức hài.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Subtask A / Chinese / official statistical ranks | lmfaoooo: rank 1, Elo 1081 [1031,1127] | BAHAHA: rank 2, Elo 988 [945,1033] | Elo + 95% confidence intervals; rank có nhóm hòa |

**Đọc ranking cho đúng:** Có nhiều đội cùng rank 1/rank 2. UIR_CIS có point Elo cao nhất 1120; Gemini baseline 1053 cũng rank 1. Không gọi lmfaoooo là độc nhất #1 hoặc BAHAHA là đội duy nhất #2. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.454/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**lmfaoooo.** Sinh candidate pool đa dạng bằng prompting/model/decoding, rồi dùng preference ranker dựa so sánh cặp của người. Họ so pointwise và pairwise, bỏ feature basis để ablate, và thử chuyển ranker giữa datasets. Điểm trọng tâm: tách người viết joke với bộ phận mô phỏng người đọc; sở thích của audience không hoàn toàn chuyển được giữa nguồn dữ liệu. [System paper](https://aclanthology.org/2026.semeval-1.15/)

**BAHAHA.** Generate-then-rank với tối đa 50 candidates qua 15 comedian-inspired styles; kết hợp LLM self-assessment với lựa chọn có human judgment trong một interface. Độ đa dạng giúp tránh nhiều bản nháp giống nhau, nhưng tính chủ quan và mức tham gia của người là điều kiện phải ghi khi đối chiếu hệ thống tự động. [System paper](https://aclanthology.org/2026.semeval-1.110/)

<figure><img alt="Table 1: pointwise, NoBasis và pairwise preference models. PDF trang 4; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-01.png"/><figcaption>Table 1: pointwise, NoBasis và pairwise preference models. PDF trang 4; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.15.pdf#page=4">Mở PDF gốc · trang 4</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| lmfaoooo: Reddit 10-fold CV preference accuracy | Pointwise 63% | Pairwise 83%; NoBasis 41% | Table 1: không phải Elo official. [Paper](https://aclanthology.org/2026.semeval-1.15/) |
| lmfaoooo: H.Arena 10-fold CV | Pointwise 45% | Pairwise 77% | Khả năng xếp so cặp tốt hơn ở nguồn này. [Paper](https://aclanthology.org/2026.semeval-1.15/) |
| Official A-zh: simple baseline vẫn cạnh tranh | Gemini baseline Elo 1053, rank 1 | Nhiều pipeline cũng rank 1 | Confidence intervals không cho kết luận mọi pipeline phức tạp đều hơn baseline. [Paper](https://aclanthology.org/2026.semeval-1.454/) |

### Điểm đáng học

Đây là bài học model selection cho generation: đánh giá candidate generator và selector riêng, giữ cùng candidate budget. Pairwise ranker học từ audience A có thể đảo thứ tự ở audience B; split theo prompt và kiểm tra transfer. Với luật scratch 5 giờ, nên thực hành ranking trên features/dữ liệu preference có sẵn hơn là dựng lại nhiều API lớn.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Constraint checker</h4><div class="stage-flow">required words / length / language → pass/fail</div><p>Chạy trước human preference evaluation.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>One generator + random pick</h4><div class="stage-flow">một prompt → N candidates</div><p>Baseline cùng số lượng candidates.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Pairwise selector</h4><div class="stage-flow">candidate features → preference score</div><p>Train trên so sánh cặp, group split theo prompt.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Diversity + calibrated ranking</h4><div class="stage-flow">style diversity → rank → audience validation</div><p>Tăng N chỉ khi selector vẫn tìm được chất lượng tăng thêm.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| N tăng nhưng Elo đứng yên | Đo diversity và oracle candidate quality | Nút thắt có thể là selector. |
| Ranker CV tốt nhưng transfer kém | Đổi validation theo audience/source | Không trộn cùng prompt qua folds. |
| Point Elo hơn nhưng CI overlap | Giữ kết luận thận trọng; thêm comparisons | Không xếp thứ tự tuyệt đối từ một số lẻ. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 1 — block cơ chế để học

Pairwise scorer tự viết để học preference loss. Không phải bộ features đầy đủ hoặc data/weights của lmfaoooo.

```python
class PairwiseHumorRanker(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(feature_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, joke_a, joke_b):
        return (self.score(joke_a) - self.score(joke_b)).squeeze(-1)

def preference_loss(score_difference, a_preferred):
    return F.binary_cross_entropy_with_logits(
        score_difference, a_preferred.float())

# Split comparisons by source prompt; near-duplicate jokes cannot cross folds.
# Candidate diversity and ranker quality are separate ablations.
# Pairwise win rates need uncertainty intervals, not only one point Elo.
```

## Task 2. Ecological essays — sequence bias chỉ có ích khi target đúng {#task-2}

**Input/output:** Chuỗi essays/feeling words theo người → VA hiện tại (ST1), state change (2a), disposition change giữa hai groups (2b).

**Ví dụ:** Hai người có cùng điểm cảm xúc hôm nay nhưng baseline cá nhân khác nhau; dự đoán “đang vui” khác dự đoán “vui hơn trước”.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Subtask 2b / V&A average Pearson / submitted teams | UAlberta: 0.503 | NLPGroup8: 0.371 | Average Pearson r ↑ |

**Đọc ranking cho đúng:** linear(prev) baseline 0.509 cao hơn winner. UAlberta #1 trong các đội nộp, không phải mô hình có raw score cao nhất bảng. Subtask 1 dùng r_comp, không thay bằng Pearson thường. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.451/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**UAlberta.** DistilBERT tạo vector cho từng entry rồi BiLSTM xử lý chuỗi theo user; ST2a thử Temporal Fusion Transformer và lịch sử cảm xúc. Với 2b, tổng hợp các entry của hai groups và dự đoán độ lệch trung bình. Code công khai phân biệt per-entry head với last-hidden-state head; cùng một BiLSTM nhưng tensor target khác sẽ là bài khác. [System paper](https://aclanthology.org/2026.semeval-1.87/)

**NLPGroup8.** Ensemble nhiều encoder cho ST1, hierarchical Transformer/decoder cho các bài temporal; sliding windows theo user để tạo training examples. Hệ thống đứng đầu thành phần valence ST1 nhưng thấp ở state-change 2a, minh họa representation tốt cho điểm tĩnh không tự giải quyết biến thiên theo thời gian. [System paper](https://aclanthology.org/2026.semeval-1.56/)

<figure><img alt="Tables 1–2: kết quả chính thức và độ ổn định 5 lần chạy. PDF trang 4; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-02.png"/><figcaption>Tables 1–2: kết quả chính thức và độ ổn định 5 lần chạy. PDF trang 4; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.87.pdf#page=4">Mở PDF gốc · trang 4</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| UAlberta official 2b, arousal | Linear baseline r=0.584 | UAlberta r=0.602 | Valence lại thấp hơn baseline; đừng chỉ chọn một dimension. [Paper](https://aclanthology.org/2026.semeval-1.87/) |
| Official 2b, average V&A | linear(prev) 0.509 | UAlberta 0.503; NLPGroup8 0.371 | Baseline vẫn là đối chiếu phải giữ. [Paper](https://aclanthology.org/2026.semeval-1.451/) |
| NLPGroup8 qua hai target | ST1 valence r_comp=0.688 | ST2a valence r=0.152 | Khác metric/target: chứng minh cần formulation đúng, không phải ablation gain. [Paper](https://aclanthology.org/2026.semeval-1.56/) |

### Điểm đáng học

Đây là ví dụ sát câu hỏi BiLSTM + Transformer của bạn: bias sequence có thể hữu ích, nhưng feature tĩnh, user effects và target incremental phải tách. Không suy luận “hybrid thắng” chỉ vì tên có Transformer và BiLSTM. Group split theo user, giữ thứ tự thời gian và phân biệt observations được cấp với tương lai cần dự báo.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Personal linear baseline</h4><div class="stage-flow">previous/group statistics → delta</div><p>Baseline linear(prev) có thể thắng nhiều neural models.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Per-entry encoder</h4><div class="stage-flow">text → BiLSTM/mean embeddings → VA</div><p>Đo static affect trước temporal modeling.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Group sequence model</h4><div class="stage-flow">entry vectors → packed BiLSTM → group VA</div><p>2b: so hai groups; không nhầm với 2a next-step forecasting.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Temporal fusion / ensemble</h4><div class="stage-flow">past covariates + user effects → forecast</div><p>Giữ user split và report seen/unseen users riêng.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Static VA tốt, delta kém | Đổi loss/target sang change và compare linear(prev) | Không chỉ tăng encoder depth. |
| Random row split đẹp bất thường | Split theo user, audit lịch sử tương lai | Các entry cùng người có thể lộ baseline cá nhân. |
| BiLSTM không hơn linear | Giữ linear, đọc feature variance và sample size | Kiểm tra valid lengths/packing trước tuning. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 2 — block cơ chế để học

Cell minh họa shared BiLSTM tổng hợp hai groups cho 2b, dùng packing để padding không đi vào hidden state. Không dùng tương lai chưa được cấp cho 2a.

```python
class GroupDifferenceRegressor(nn.Module):
    def __init__(self, feature_dim, hidden=128):
        super().__init__()
        self.rnn = nn.LSTM(feature_dim, hidden,
                           batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, 2)

    def encode_group(self, history_features, lengths):
        # A sequence from ONE observed group, padded on the right.
        packed = nn.utils.rnn.pack_padded_sequence(
            history_features, lengths.cpu(), batch_first=True,
            enforce_sorted=False)
        _, (hidden, _) = self.rnn(packed)
        state = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        return self.head(state)  # [B,2]: group valence / arousal

    def forward(self, group1, length1, group2, length2):
        return self.encode_group(group2, length2) - self.encode_group(group1, length1)

# For Subtask 2b, use the two groups explicitly supplied by the task.
# This is different from 2a forecasting an unseen next observation.
# Split by user; compare with provided linear baselines before adding capacity.
```

## Task 3. DimABSA — tách extraction khỏi regression và voting {#task-3}

**Input/output:** Track A: (1) aspect cho sẵn → VA, chấm RMSE; (2) trích aspect–opinion + VA; (3) thêm category vào quadruplet, chấm cF1. Track B là DimStance.

**Ví dụ:** “The pasta is delicious but the service is slow”: hai aspect có VA khác nhau; một vector sentiment cho cả câu không đủ.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Track A / Subtask 2 DimASTE / English restaurant | Takoyaki: 0.7021 | nchellwig: 0.6985 | Continuous F1 (cF1) ↑ |

**Đọc ranking cho đúng:** Theo overview Table 7. Không gộp 8 language–domain subsets thành một winner chung. English restaurant regression (Subtask 1) là bài RMSE riêng; cF1 không phải F1 nhị phân equivalent/different. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.452/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**Takoyaki.** Retrieve demonstrations tương tự từ training bằng BM25, chạy LLM nhiều lần/configurations, group tuples theo cấu trúc và agreement rồi sửa các error patterns có kiểm soát. Ví dụ Japanese cần chuẩn hóa ranh giới aspect/opinion và loại tuple nhiễu. Agreement được dùng để chọn tuple, còn VA phải aggregate sau khi align cấu trúc. [System paper](https://aclanthology.org/2026.semeval-1.219/)

**nchellwig / SCSG.** LoRA-adapted LLM sinh structured tuples nhiều lần; giữ tuple đạt majority consensus và gộp VA. Thử 5/10/15 executions, dùng vLLM để giảm chi phí inference. Nhiều lần suy luận hữu ích khi outputs bổ sung; chi phí gần tuyến tính theo số runs vẫn cần tính vào budget. [System paper](https://aclanthology.org/2026.semeval-1.6/)

<figure><img alt="Figure 1: demonstration retrieval, agreement ensemble và sửa lỗi. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-03.png"/><figcaption>Figure 1: demonstration retrieval, agreement ensemble và sửa lỗi. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.219.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| Takoyaki jpn-hot DimASQP: retrieval demos | Random ICL cF1 32.80 | Retrieval ICL 38.26 | Table 3: cùng subset, không lấy gain này cho English. [Paper](https://aclanthology.org/2026.semeval-1.219/) |
| Cùng ablation tiếp tục nâng | Retrieval 38.26 | + agreement 38.94; + correction 40.86 | Correction theo lỗi ngôn ngữ, không phải thay backbone. [Paper](https://aclanthology.org/2026.semeval-1.219/) |
| SCSG DimASQP average trên các subsets | Vanilla cF1 46.10 | SC5 46.88; SC10 47.23; SC15 47.37 | Table 2b: gain nhỏ dần, có trade-off precision/recall. [Paper](https://aclanthology.org/2026.semeval-1.6/) |

### Điểm đáng học

Với baseline scratch của bạn, làm Subtask 1 thật sạch trước: giữ aspect mask qua BPE, target VA đúng scale, chọn checkpoint bằng RMSE theo dimension. Sang extraction mới thêm span head/global pointer rồi tuple matching. Không average cả chuỗi JSON hoặc average VA của các aspect chưa align; phải group cùng aspect/opinion/category rồi mới gộp số.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Mean / lexicon VA</h4><div class="stage-flow">global/aspect prior → two scores</div><p>Báo RMSE V và A, cả in-domain và rare aspects.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Aspect-aware BiLSTM</h4><div class="stage-flow">BPE → packed BiLSTM → aspect attention → VA</div><p>Given-aspect regression là một baseline độc lập.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Structured extraction</h4><div class="stage-flow">span candidates → aspect/opinion pairs → VA</div><p>Đo extraction coverage riêng với VA error trên gold tuples.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Consensus + error correction</h4><div class="stage-flow">align tuples → vote → aggregate VA</div><p>Ngưỡng vote tune trên dev; kiểm tra recall khi tăng consensus.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| VA head tốt trên gold spans, cF1 thấp | Đổi sang span/tuple error analysis | Nút thắt có thể là extraction, không phải regression. |
| Vote tăng precision nhưng recall giảm | Giảm agreement threshold, theo dõi cPre/cRec | Không chỉ nhìn cF1 tổng. |
| Lỗi nhiều ở ranh giới BPE | Sửa word/subword/character mapping | Không normalize text sau khi đã gán spans. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 3 — block cơ chế để học

Aspect-attention regression head tự viết, dùng features từ encoder scratch. Nó chỉ giải given-aspect VA; không phải whole DimASTE/DimASQP winner.

```python
class AspectVAHead(nn.Module):
    def __init__(self, dim, low=1.0, high=9.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.regression = nn.Linear(2 * dim, 2)
        self.low, self.high = low, high

    def forward(self, tokens, valid_mask, aspect_mask):
        # tokens [B,L,D]; masks [B,L], True means a real token.
        aspect = (tokens * aspect_mask[..., None]).sum(1)
        aspect = aspect / aspect_mask.sum(1, keepdim=True).clamp_min(1)
        context, _ = self.attn(aspect[:, None], tokens, tokens,
                              key_padding_mask=~valid_mask,
                              need_weights=False)
        raw = self.regression(torch.cat([aspect, context[:, 0]], -1))
        return self.low + (self.high-self.low) * raw.sigmoid()

# With a scratch BiLSTM encoder: word/subword embeddings -> packed BiLSTM.
# Train masked MSE on gold VA. Track RMSE by dimension and by aspect.
# This head solves given-aspect regression, NOT triplet/quadruplet extraction.
```

## Task 4. Narrative similarity — chỉ dùng reasoning đắt ở ca khó {#task-4}

**Input/output:** Track A: anchor story + B/C → chọn chuyện giống hơn; Track B học narrative representation phục vụ ranking.

**Ví dụ:** Hai chuyện có từ ngữ khác nhau nhưng cùng course of action có thể giống hơn hai chuyện cùng chủ đề nhưng kết cục và hành động khác.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Track A / official test | COGNAC: 78.00% | FactUEP: 75.75% | Accuracy ↑ |

**Đọc ranking cho đúng:** Theo overview Table 4. Track B có ranking khác; không dùng Track A accuracy để kết luận embedding model thắng. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.429/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**COGNAC.** Vote nhiều phán đoán LLM; nếu agreement cao thì chốt, disagreement cao thì phân tích theme, course-of-action và outcome. Họ so component scoring với CoT và weights. Điều đáng học là interaction giữa routing và độ khó: decomposition giúp ca khó nhưng có thể làm hỏng ca dễ. [System paper](https://aclanthology.org/2026.semeval-1.290/)

**FactUEP.** Aspect decomposition và weak-signal gating để kết hợp structured narrative scores. Model kiểm tra các dấu hiệu narrative yếu thay vì xem mọi dimension ngang nhau. Cả hai hệ thống đều đặt một bộ quyết định giữa “đủ chắc để chốt” và “cần suy luận thêm”. [System paper](https://aclanthology.org/2026.semeval-1.147/)

<figure><img alt="Figure 1: accuracy theo vote margin, cơ sở cho routing. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-04.png"/><figcaption>Figure 1: accuracy theo vote margin, cơ sở cho routing. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.290.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| COGNAC dev: majority vote, GPT-4.1-mini | Easy subset accuracy 0.84 | Hard subset 0.58 | Table 2, subset định nghĩa theo vote agreement. [Paper](https://aclanthology.org/2026.semeval-1.290/) |
| COGNAC dev: scoring với best weights | Easy 0.76 | Hard 0.78 | Giúp hard nhưng kém majority trên easy; lý do dùng routing. [Paper](https://aclanthology.org/2026.semeval-1.290/) |
| COGNAC Track B embeddings | Full-text strategy 0.65 | Course-of-action strategy 0.67 | Table 3; dòng Test (CoA) 0.72 được báo riêng, không trộn các dòng. [Paper](https://aclanthology.org/2026.semeval-1.290/) |

### Điểm đáng học

Đừng suy “reasoning sâu hơn luôn tốt”. Lấy disagreement làm feature routing rồi đo accuracy và số calls cùng lúc. Một threshold được tune trên dev 200 ví dụ có thể overfit; thử nhiều folds hoặc plot performance theo vote-margin bins. Tránh story/source overlap qua split.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Lexical triplet</h4><div class="stage-flow">similarity(anchor,B) &gt; similarity(anchor,C)</div><p>Làm test swap B/C để phát hiện position bias.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Shared BiLSTM / bi-encoder</h4><div class="stage-flow">stories → embeddings → pairwise margin</div><p>So cùng embedding dimension và update budget.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Component representations</h4><div class="stage-flow">theme / actions / outcomes → weighted comparison</div><p>Ablate từng component, đặc biệt course of action.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Selective expensive route</h4><div class="stage-flow">vote margin thấp → component scoring</div><p>Giữ một baseline không routing và báo calls/example.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Decomposition chỉ giúp nhóm khó | Dùng routing theo disagreement | Định nghĩa nhóm bằng dev, không bằng gold test. |
| Swap B/C đổi câu trả lời vô lý | Average hai order hoặc sửa positional bias | Giữ target mapping tương ứng. |
| Dev rất cao nhưng test tụt | Group split theo story/source | Đọc domain shift trước capacity. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 4 — block cơ chế để học

Routing theo vote margin tự viết; expensive_comparator là callback do bạn cung cấp, không có API call ẩn.

```python
def narrative_route(votes, expensive_comparator, margin_threshold=0.4):
    counts = Counter(votes)
    ordered = counts.most_common()
    winner, first = ordered[0]
    second = ordered[1][1] if len(ordered) > 1 else 0
    margin = (first-second) / len(votes)
    if margin > margin_threshold:
        return winner, "direct"
    return expensive_comparator(), "decomposed"

# Comparator can score theme / course-of-action / outcome separately.
# Choose the threshold on validation and report calls per example.
# A high vote margin is not a calibrated probability of correctness.
```

## Task 5. Ambiguous stories — dự đoán phân bố, không chỉ một nghĩa đúng {#task-5}

**Input/output:** Story + ambiguous sentence + một word sense → plausibility rating 1–5; đánh giá accuracy within annotator SD và Spearman.

**Ví dụ:** “bugs” có thể chỉ côn trùng hoặc lỗi máy tính; phần ending đổi mức plausibility của từng sense, không bắt buộc chỉ một nghĩa hợp lý.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Official final average of accuracy-within-SD and Spearman | SRCB: 0.895 (overview làm tròn) | UAlberta: 0.882 | Average ↑ |

**Đọc ranking cho đúng:** SRCB paper báo official 89.45%, CV 90.15%. Không gộp CV vào official. Human performance ở overview là 0.864 theo quy trình đánh giá tương ứng, không phải mọi human annotator đều có một trần cố định. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.448/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**SRCB.** Qwen3-14B shared backbone với regression module và text-generation module; auxiliary supervision, data preprocessing và batch-wise Spearman objective được thử riêng. Dự đoán rating từ hai module rồi blend; còn so direct mean prediction với annotator-oriented prediction. [System paper](https://aclanthology.org/2026.semeval-1.246/)

**UAlberta.** Task decomposition: biến đánh giá plausibility thành các câu hỏi nhị phân đơn giản hơn rồi tổng hợp. Bằng cách buộc model xem sense, context và kết thúc story theo từng bước, họ đạt gần winner mà không cần cùng một architecture joint-head. Không nhầm “ít steps” với việc không có external LLM cost. [System paper](https://aclanthology.org/2026.semeval-1.340/)

<figure><img alt="Figure 1: joint regression và text generation. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-05.png"/><figcaption>Figure 1: joint regression và text generation. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.246.pdf#page=2">Mở PDF gốc · trang 2</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| SRCB application-stage variants | Regression only average 86.73% | Joint regression+generation blended 86.88% | Table 2; gain nhỏ, không phải 89.45 official. [Paper](https://aclanthology.org/2026.semeval-1.246/) |
| SRCB variant thêm data augmentation | 86.88% | 87.30% | Table 3; cùng direct-prediction setup. [Paper](https://aclanthology.org/2026.semeval-1.246/) |
| SRCB CV versus official | 5-fold CV best ensemble 90.15% | Official test 89.45% | Table 5, khác split; không phải controlled gain. [Paper](https://aclanthology.org/2026.semeval-1.246/) |

### Điểm đáng học

Một scalar target có annotator variance: sai 0.3 ở case mọi người đồng thuận khác sai 0.3 ở case mơ hồ. Dùng uncertainty để phân tích, nhưng đừng tự thay metric. Đối với scratch, so MSE/Huber/ordinal-distribution head và chọn theo metric đúng, rồi mới ghép auxiliary text loss.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Mean-rating prior</h4><div class="stage-flow">constant / sense frequency → rating</div><p>Đo scorer accuracy-within-SD thật chính xác.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Story–sense cross-encoder</h4><div class="stage-flow">[story; sense] → BiLSTM/Transformer → scalar</div><p>Giữ ending và sense description trong context.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Ordinal / distributional head</h4><div class="stage-flow">rating bins → expected score</div><p>Giữ continuous predictions khi chấm Spearman.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Multi-objective supervision</h4><div class="stage-flow">regression + explanation/generation loss</div><p>Ablate weights và kiểm tra gradient conflict.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| MSE giảm nhưng Spearman không tăng | Chọn checkpoint theo ranking metric | Kiểm tra score saturation và ties. |
| Explanation loss kéo regression xuống | Giảm auxiliary weight hoặc separate warmup | So cùng number of updates. |
| Điểm cao nhờ case mơ hồ | Báo lỗi theo annotator SD bins | Không chỉ nhìn tổng accuracy-within-SD. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 5 — block cơ chế để học

Joint objective minh họa một ordinal-rating head cộng generation loss; không copy nguyên SRCB training objective.

```python
def plausibility_joint_loss(token_logits, token_targets,
                            rating_logits, gold_mean, rating_values,
                            generation_weight=0.5):
    # token_logits [B,T,V], rating_logits [B,R], gold_mean [B].
    # rating_values contains the R allowed Likert values.
    generation = F.cross_entropy(
        token_logits.flatten(0, 1), token_targets.flatten(),
        ignore_index=-100)
    probabilities = rating_logits.softmax(-1)
    expected_rating = (probabilities * rating_values).sum(-1)
    regression = F.mse_loss(expected_rating, gold_mean)
    return regression + generation_weight * generation

# Educational joint objective, not the complete SRCB training loss.
# Sweep the auxiliary weight; never compare a CV score with official test.
# Predicting an annotator distribution is an additional proposed ablation.
```

## Task 6. CLARITY — hierarchy và confidence gate để tiết kiệm reasoning {#task-6}

**Input/output:** Question–answer chính trị → clarity level (3 lớp) và evasion strategy (9 lớp) theo taxonomy hai tầng.

**Ví dụ:** Một câu trả lời liên quan chủ đề chưa chắc trả lời câu hỏi; phải phân biệt ambiguous với clear reply, không chỉ overlap từ.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Subtask 1 clarity / official hidden test | TeleAI: 0.89 | AsymVerify: 0.85 | Macro-F1 ↑ |

**Đọc ranking cho đúng:** CSE-UOI cũng 0.85 sau làm tròn nhưng #3 trong bảng. Subtask 2 winner TeleAI 0.68; runner-up moswisarut 0.61. Không lấy giải best system paper của CSE-UOI thay thứ hạng leaderboard. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.449/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**TeleAI / CAMSR-CoT.** Gate dự đoán label và High/Medium/Low confidence; clear non-reply tự tin được chốt, ca non-reply không chắc đi 9-way correction, ca reply/OTHER đi reasoning phân biệt 6 lớp. Prompt có boundary examples, confusion guide và taxonomy mapping; final fine label được map lên coarse. [System paper](https://aclanthology.org/2026.semeval-1.206/)

**AsymVerify.** Verification không đối xứng cho hai kiểu lỗi: quá dễ chấp nhận một câu là clear và quá dễ coi một clear reply là ambiguous. Chỉ kích hoạt các pass xác minh ở ca cần thiết, thay vì luôn chạy ba pass. Paper báo cả macro-F1 và calls/example trên Ddev để thấy chi phí thực tế. [System paper](https://aclanthology.org/2026.semeval-1.202/)

<figure><img alt="Figure 1: confidence gate và ba nhánh reasoning. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-06.png"/><figcaption>Figure 1: confidence gate và ba nhánh reasoning. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.206.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| TeleAI dev: cùng pipeline, khác backbone | Qwen2.5-7B: ST1 0.481; ST2 0.288 | CAMSR-CoT best: 0.812 / 0.617 | Table 2; backbone và prompting budget là điều kiện quan trọng. [Paper](https://aclanthology.org/2026.semeval-1.206/) |
| AsymVerify Ddev n=308 | P1 macro-F1 55.9%, 1.00 calls/ex | P1+P2+P3 73.0%, 1.48 calls/ex | Table 7: routing gain và cost đi cùng nhau. [Paper](https://aclanthology.org/2026.semeval-1.202/) |
| AsymVerify: chi phí ba passes | Unconditional: 924 calls | Asymmetric: 457 calls (49.5%) | Table 8, single-candidate routing, không phải official score. [Paper](https://aclanthology.org/2026.semeval-1.202/) |

### Điểm đáng học

Self-reported confidence không phải xác suất đã calibrate. Một gate sai tự tin có thể khóa lỗi trước stage mạnh; luôn audit direct-path false accepts. Hierarchy nên được code thành mapping duy nhất để coarse/fine không mâu thuẫn, thay vì prompt hai câu độc lập rồi ghép nhãn tùy ý.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Pair classifier</h4><div class="stage-flow">[question; answer] → TF-IDF/BiLSTM → 3 labels</div><p>Macro-F1 và confusion theo class.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Fine labels + mapping</h4><div class="stage-flow">9-way classifier → fixed coarse mapping</div><p>Kiểm tra schema và consistency.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Boundary examples</h4><div class="stage-flow">mine clear/ambiguous confusions → verified data</div><p>Tập trung vào boundary có nhiều lỗi.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Selective verification</h4><div class="stage-flow">confidence + error type → limited extra pass</div><p>Báo route counts, false accepts và calls/example.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Fine label tốt, coarse mâu thuẫn | Sửa mapping taxonomy | Một source of truth cho hierarchy. |
| Gate chốt sai nhiều | Giảm acceptance / thêm verification đúng loại lỗi | Không chỉ tăng độ dài CoT. |
| Reasoning đắt mà gain nhỏ | Plot cost–F1 và route coverage | So unconditional với selective cùng backbone. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 6 — block cơ chế để học

Callback routing giữ đúng ba vai trò của paper; code API, prompt builder và parsing đã có link audit bên dưới.

```python
def political_evasion_route(gate_result, verify_nonreply, reason_reply,
                           non_reply_labels):
    label = gate_result["label"]
    confidence = gate_result["confidence"]
    if label in non_reply_labels and confidence == "High":
        return label, "accept_gate"
    if label in non_reply_labels:
        return verify_nonreply(), "nine_way_review"
    return reason_reply(), "reply_differentiation"

# These are the paper's routing roles, abstracted from its API calls.
# Track false accepts and route counts separately.
# Self-reported 'High' confidence is not a calibrated probability.
# Map the final fine label through the official taxonomy to get the coarse one.
```

## Task 7. BLEnD — tri thức văn hóa, cache và test-only protocol {#task-7}

**Input/output:** Country/culture-specific question → short answer hoặc multiple-choice answer. Benchmark strictly evaluation-only, không dùng để train/few-shot/model modification.

**Ví dụ:** “Người ở Iran thường ăn món đường phố nào?” phải giữ qualifier Iran; không vote đáp án theo mọi quốc gia có câu hỏi na ná.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| MCQ / new BLEnD language-region pairs / official table | GUIR: 94.81 | uir-cis-7: 94.28 | Average accuracy (%) ↑ |

**Đọc ranking cho đúng:** GUIR paper còn báo 97.47% trên bộ setting tổng thể riêng. Bảng ở đây theo overview Table 2 new BLEnD; không trộn versions hoặc unranked entries. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.455/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**GUIR.** Zero-shot CoT cho MCQ rồi cross-locale majority correction cho cùng normalized question stem và answer text; ca còn xung đột đi multi-agent debate. Cache tận dụng câu hỏi/đáp án lặp qua distractor variants. Các MCQ trong setting này dùng English nhưng đại diện nhiều culture; xử lý locale không chỉ là translation. [System paper](https://aclanthology.org/2026.semeval-1.438/)

**uir-cis-7.** Zero-shot chain-of-thought với chỉ dẫn rõ về context văn hóa và loại đáp án. Phương pháp đơn giản là đối chiếu hữu ích để xem phần lớn điểm đến từ knowledge của backbone hay từ các stage vote/debate bổ sung. Không được lấy benchmark test làm dữ liệu học để “cải thiện” model. [System paper](https://aclanthology.org/2026.semeval-1.399/)

<figure><img alt="Figure 2: pseudocode majority voting giữa các locale. PDF trang 4; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-07.png"/><figcaption>Figure 2: pseudocode majority voting giữa các locale. PDF trang 4; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.438.pdf#page=4">Mở PDF gốc · trang 4</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| GUIR Stage 1 API caching | 47,014 MCQ rows | 92.0% API calls được loại nhờ cache | Section 3.2, giảm cost; không phải accuracy gain. [Paper](https://aclanthology.org/2026.semeval-1.438/) |
| Official new BLEnD MCQ | GPT4.1 baseline 92.69 | GUIR 94.81; uir-cis-7 94.28 | Overview Table 2, cùng evaluation slice. [Paper](https://aclanthology.org/2026.semeval-1.455/) |
| GUIR: grouping safeguards | Không group mọi câu cùng chủ đề | Kmin=5, majority ratio≥0.50, answer có trong choices | Figure 2 là pseudocode thực, không một benchmark gain giả. [Paper](https://aclanthology.org/2026.semeval-1.438/) |

### Điểm đáng học

Đây là task evaluation-only: không chuyển các test rows thành train hoặc few-shot demos. Joint inference/cache chỉ áp dụng khi protocol cho phép, và phải match answer text vì option letters bị đảo. Nếu áp dụng ý tưởng cho Olympic, bảo đảm group key vẫn giữ quốc gia, thời điểm, thực thể; normalization quá mạnh có thể xóa tín hiệu văn hóa.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Protocol + normalization</h4><div class="stage-flow">đọc constraints → canonical question/answer</div><p>Xác minh legal data use trước lựa chọn model.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Single-pass QA</h4><div class="stage-flow">question + country + options → answer</div><p>Đo cultural slices, không chỉ mean.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Duplicate-aware cache</h4><div class="stage-flow">same stem + option texts → reuse</div><p>Không reuse letter A/B theo thứ tự cũ.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Allowed consistency checks</h4><div class="stage-flow">same qualified question → consensus → selective debate</div><p>Không xem mọi variant độc lập rồi báo số API không đúng.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Cache nhanh nhưng accuracy giảm | Kiểm tra option-text mapping và qualifiers | Không cache chỉ theo stem rút gọn. |
| Model mạnh English, yếu culture cụ thể | Báo per-culture gap; kiểm tra nguồn knowledge | Không train trên evaluation-only benchmark. |
| Debate sửa đúng rồi sửa sai | Tách coverage của trigger và precision của corrections | Giữ baseline nếu correction không ổn định. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 7 — block cơ chế để học

Consensus illustration bỏ tie-break coverage/alphabetical của paper; chỉ dùng với joint-inference protocol được phép và question key giữ nguyên văn hóa.

```python
def cross_variant_consensus(rows, minimum=5, ratio=0.5):
    # Each row: question_key, prediction_text, choices (answer texts).
    # A key MUST retain cultural qualifiers such as 'people from Iran'.
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_key"]].append(row)
    corrected = [row["prediction_text"] for row in rows]
    by_id = {id(row): i for i, row in enumerate(rows)}
    for group in groups.values():
        votes = Counter(row["prediction_text"] for row in group)
        answer, count = votes.most_common(1)[0]
        if len(group) < minimum or count / len(group) < ratio:
            continue
        for row in group:
            if answer in row["choices"]:
                corrected[by_id[id(row)]] = answer
    return corrected

# Illustration omits the paper's coverage/alphabetical tie-breaks.
# Match answer TEXT: option letters change when distractors are shuffled.
# Use only if benchmark rules permit joint inference over test questions.
```

## Task 8. MTRAGEval — tách lỗi retrieval khỏi lỗi trả lời {#task-8}

**Input/output:** A retrieve; B generate với reference passages; C retrieve+generate. Hội thoại có unanswerable, underspecified, non-standalone và unclear turns.

**Ví dụ:** “Còn cái đó thì sao?” cần resolve lịch sử; nếu corpus không có bằng chứng, câu trả lời hợp lý nhất có thể là không đủ thông tin.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Subtask B / generation with reference passages | RaguTeam: 0.783 | AILS-NTUA: 0.770 | Conditioned harmonic mean ↑ |

**Đọc ranking cho đúng:** B có gold/reference passages nên không đánh giá retriever. AILS #1 retrieval Task A, #2 generation Task B. Bảng paper Ragu báo chi tiết 0.7827 và baseline 0.6390. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.447/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**RaguTeam.** Bảy LLM tạo candidate responses với hai prompting strategies; GPT-4o-mini judge chọn một câu theo faithfulness và tính phù hợp. Có nhánh cố ý trả lời “không biết” khi evidence không đủ. Candidate diversity, category-aware prompts và judge là ba module khác nhau; không average nội dung câu trả lời như vector class logits. [System paper](https://aclanthology.org/2026.semeval-1.216/)

**AILS-NTUA.** Cho retrieval: đa dạng query rewrites trên một sparse retriever phù hợp corpus rồi nested RRF. Cho generation: trích evidence spans, tạo hai drafts rồi multi-judge calibrated selection. Paper nhấn mạnh query diversity thay vì chỉ thay nhiều retrievers; cần biết kết quả đang thuộc A, B hay C. [System paper](https://aclanthology.org/2026.semeval-1.175/)

<figure><img alt="Figure 1: candidate ensemble và judge selection. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-08.png"/><figcaption>Figure 1: candidate ensemble và judge selection. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.216.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| RaguTeam Task B official | Strong organiser baseline 0.6390 | Ensemble 0.7827 | Paper Table 2; toàn system, không isolated judge ablation. [Paper](https://aclanthology.org/2026.semeval-1.216/) |
| Overview Task B same scorer | RaguTeam 0.783 | AILS 0.770; YNU-HPCC 0.768 | Một metric tổng hợp, không phải exact-answer accuracy. [Paper](https://aclanthology.org/2026.semeval-1.447/) |
| A/B/C diagnostic | B: passages được cấp | C: retrieval errors cộng vào generation errors | Thiết kế evaluation giúp tách nút thắt, không phải reported numeric gain. [Paper](https://aclanthology.org/2026.semeval-1.447/) |

### Điểm đáng học

Chạy generate-with-gold-passages trước full RAG. Nếu gold evidence vẫn không giải được câu hỏi thì sửa prompt/decoder/answerability; nếu B tốt nhưng C kém thì quay lại retriever, history resolution và query rewriting. Judge có thể thiên vị style hoặc độ dài, nên phải kiểm tra unsupported claims và không chỉ tin một self-score.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Retrieve + extract</h4><div class="stage-flow">BM25 + history-resolved query → evidence sentences</div><p>Đo recall và answerability labels.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Gold-passage generator</h4><div class="stage-flow">reference evidence → answer/abstain</div><p>Ceiling của generation độc lập retrieval.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Multi-query retrieval</h4><div class="stage-flow">standalone rewrites → RRF → candidates</div><p>Giữ query gốc và kiểm tra drift.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Diverse answer selection</h4><div class="stage-flow">candidates → groundedness judge → selected answer</div><p>Tính cả generation và judging calls trong budget.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| B tốt nhưng C kém | Sửa recall/history rewriting | Không đổi LLM generator trước. |
| B cũng kém | Đọc evidence và answerability | Phân biệt thiếu evidence với instruction-following. |
| Judge thích câu dài nhưng bịa | Thêm faithfulness audit, giảm style bias | Không coi score judge là gold. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 8 — block cơ chế để học

Decoder minh họa yêu cầu unsupported-claim flags do một verifier cung cấp; flags không thể chứng nhận truth. Không phải evaluator HM3 chính thức.

```python
def select_grounded_candidate(candidates, judge_scores):
    # Candidate: text, answerability, unsupported_claims.
    # Judges/scores are supplied by the caller; this is a proposed decoder.
    allowed = [i for i, c in enumerate(candidates)
               if c["unsupported_claims"] == 0]
    if not allowed:
        return {"text": "Insufficient evidence.", "abstained": True}
    best = max(allowed, key=lambda i: judge_scores[i])
    chosen = candidates[best]
    return {"text": chosen["text"],
            "abstained": chosen["answerability"] == "unanswerable"}

# Detected unsupported claims are imperfect; this cannot certify truth.
# Evaluate generation with gold passages BEFORE changing retrieval.
# In full RAG, log retrieval coverage separately from answer quality.
```

## Task 9. POLAR — multi-label trong một forward pass {#task-9}

**Input/output:** ST1 polarization presence; ST2 polarization types; ST3 manifestations, trên 22 ngôn ngữ. Multi-label không tương đương softmax một class.

**Ví dụ:** Một bài đăng vừa political vừa racial polarization phải giữ cả hai nhãn; “none” là reference khi từng nhãn vắng mặt.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Subtask 1 / English / official table | UTokyo Tsuruoka Lab: 0.825 | PolDeck: 0.819 | Macro-F1 ↑ |

**Đọc ranking cho đúng:** PSK #3 English ST1 0.818. Hình SFP và code bên dưới thuộc ST2 multi-label, không gán điểm .825 của ST1 cho cơ chế SFP. Winner khác nhau theo ngôn ngữ/subtask. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.453/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**UTokyo Tsuruoka Lab.** Fine-tune causal LLM; ST2 single-forward-pass (SFP) lấy logits của một tập label tokens tại cùng answer position, trừ logit token “0” rồi tính độc lập từng nhãn. Tránh sinh JSON dài hoặc gọi LLM riêng cho từng type. Repo dùng BCEWithLogits trên relative logits; class mapping và tokenizer là phần của architecture. [System paper](https://aclanthology.org/2026.semeval-1.211/)

**PolDeck.** Hybrid ensemble và data augmentation cho multilingual polarization; kết hợp các models/representation có lỗi khác nhau theo ngôn ngữ. Chiến lược này là đối chiếu độ chính xác với SFP thiên hiệu suất: phải so quality, calls và token cost, không chỉ parameter count. [System paper](https://aclanthology.org/2026.semeval-1.120/)

<figure><img alt="Figure 1: SFP dự đoán nhiều nhãn ở một vị trí answer. PDF trang 1; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-09.png"/><figcaption>Figure 1: SFP dự đoán nhiều nhãn ở một vị trí answer. PDF trang 1; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.211.pdf#page=1">Mở PDF gốc · trang 1</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| English ST1 official | UTokyo 0.825 | PolDeck 0.819; PSK 0.818 | Overview Table 4; các số đã làm tròn. [Paper](https://aclanthology.org/2026.semeval-1.453/) |
| UTokyo ST2 validation, các method averages | Zero-shot 40.70 macro-F1 (%) | Các fine-tuned variants 54.46–58.56 | Table 2: số trung bình của 7 language slices, không toàn 22 official. [Paper](https://aclanthology.org/2026.semeval-1.211/) |
| SFP output contract | JSON/autoregressive output có nhiều bước | SFP lấy C relative logits ở một position | Kiểm tra one-token labels trước; đây là cơ chế hiệu suất, không numerical F1 ablation. [Paper](https://aclanthology.org/2026.semeval-1.211/) |

### Điểm đáng học

Nếu train scratch một encoder, một head C chiều sigmoid vốn đã làm cùng việc multi-label; không cần cố gắn vocabulary trick. SFP hữu ích khi backbone là causal LM có sẵn vocabulary projection. Token “1” ở vị trí standalone có thể khác token sau dấu cách, nên dùng IDs đúng tokenizer/context và xác minh mỗi label chỉ một token.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Independent linear heads</h4><div class="stage-flow">TF-IDF → C binary logits</div><p>Đo rare type và none-class behavior.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>BiLSTM multi-label</h4><div class="stage-flow">scratch embeddings → pooled encoder → sigmoid</div><p>BCE, không softmax across types.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Hierarchy consistency</h4><div class="stage-flow">presence ↔ type ↔ manifestation constraints</div><p>Đọc task schema và tune thresholds riêng.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Efficient LM adaptation</h4><div class="stage-flow">single-position vocabulary logits → BCE</div><p>Chỉ dùng SFP khi phù hợp causal-LM setting.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Chỉ ra được một type mỗi câu | Đổi softmax/argmax sang independent sigmoid | Kiểm tra nhãn multi-hot thật. |
| SFP labels bất thường | Audit token IDs và zero reference | Một token label không phải một chuỗi token bất kỳ. |
| Mean tăng nhưng một language tụt | Calibrate per-language và đọc support | Giữ báo cáo từng language/subtask. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 9 — block cơ chế để học

Relative-logit SFP là cơ chế đã đối chiếu repo gốc. Forward input ở đây là vocabulary logits, không logits của classifier thông thường.

```python
def single_forward_multilabel(vocabulary_logits, label_ids, zero_id):
    # vocabulary_logits [B,V] at ONE answer position.
    # Verify that every chosen label is represented by one token.
    reference = vocabulary_logits[:, zero_id:zero_id+1]
    binary_logits = vocabulary_logits[:, label_ids] - reference
    return binary_logits  # [B,C], positive means label beats '0'.

def sfp_training_loss(vocabulary_logits, label_ids, zero_id, targets):
    logits = single_forward_multilabel(vocabulary_logits, label_ids, zero_id)
    return F.binary_cross_entropy_with_logits(logits, targets.float())

# A scratch encoder can instead use an ordinary C-output linear head.
# The SFP trick is useful when reusing a causal LM's vocabulary projection.
# Independent sigmoid decisions permit multiple polarization types.
```

## Task 10. PsyCoMark — negative filter có thể khóa lỗi {#task-10}

**Input/output:** ST1 trích Actor/Action/Effect/Victim spans; ST2 phát hiện conspiracy endorsement. Hai target và metrics khác nhau.

**Ví dụ:** Một bản tin nhắc lại một conspiracy để phản bác không tự động là tác giả tán thành conspiracy đó.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Subtask 2 / conspiracy detection | NJUST_KMG: ~0.89 (paper 0.8874) | mdok-style: ~0.78 | F1 theo official overview ↑ |

**Đọc ranking cho đúng:** Overview Table 5 làm tròn; paper NJUST có mô tả metric dùng từ macro/weighted chưa nhất quán. Khi báo kết quả dùng scorer và định nghĩa official; không thay ST2 score bằng span F1 ST1. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.444/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**NJUST_KMG.** LLM lọc negatives rõ ràng; các ca còn lại dùng retrieved similar examples cho prompt và RoBERTa-large classifier, sau đó fusion. Reported weights 0.35 encoder/0.65 LLM và final threshold 0.73. Đây là nhiều điểm can thiệp nên cần xem ablation từng phần, đặc biệt recall của negative gate. [System paper](https://aclanthology.org/2026.semeval-1.128/)

**mdok-style.** QLoRA nhiều model sizes và self-training variants cho binary detection. Một model lớn hơn hoặc thêm self-training không chắc tốt hơn: validation và test shift cần được đo. Paper cung cấp bảng model alternatives trên official test, là đối chiếu đơn giản với pipeline nhiều stage của winner. [System paper](https://aclanthology.org/2026.semeval-1.64/)

<figure><img alt="Figure 2: retrieval, LLM và encoder cho conspiracy detection. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-10.png"/><figcaption>Figure 2: retrieval, LLM và encoder cho conspiracy detection. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.128.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| NJUST reported sequential ablation | + data processing 0.7812 | + class weight 0.8191 | Table 2; các stage được thêm tuần tự, không factorial ablation. [Paper](https://aclanthology.org/2026.semeval-1.128/) |
| NJUST tiếp tục nâng | + designed LLM prompt 0.8442 | + ensemble 0.8874 | Cần biết cùng scorer/split trước khi so với số round .89 overview. [Paper](https://aclanthology.org/2026.semeval-1.128/) |
| mdok-style alternatives | Gemma-3-1B-PT 0.73 | Gemma-3-1B self-training 0.75 | Table 1; không suy self-training luôn có ích mọi backbone. [Paper](https://aclanthology.org/2026.semeval-1.64/) |

### Điểm đáng học

Phân biệt đề cập với endorsement và đừng để model dựa chỉ vào keywords. Nếu gate loại hết một positive thì encoder/voting phía sau không cứu được; kiểm tra false-negative rate của gate trước khi tối ưu precision. Retrieval phải lấy training examples, loại near-duplicates và không đưa gold test labels vào prompt.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Lexical / short encoder</h4><div class="stage-flow">text → binary classifier</div><p>Counterexamples: quotation, denial, debunking.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>BiLSTM + CharCNN</h4><div class="stage-flow">word/subword + character cues → detection</div><p>Dùng char cues để bền trước spelling noise.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Retrieval-assisted</h4><div class="stage-flow">query embedding → train examples → classifier/prompt</div><p>Đo neighbor label purity và duplicate leakage.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Careful fusion / gating</h4><div class="stage-flow">encoder score + independent verifier → calibrated mix</div><p>Ưu tiên gate recall trước cost savings.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Keywords làm nhiều false positives | Thêm denial/quotation hard negatives | Không augment mù đổi stance. |
| Gate bỏ positive | Giảm negative acceptance, thêm uncertain path | Theo dõi gate recall tách final F1. |
| Few-shot prompt đẹp nhưng test kém | Audit retrieval sources và near-duplicate groups | Giữ cùng example count khi ablate. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 10 — block cơ chế để học

Retrieval helper tự viết lấy training-only neighbors. Nó là module ý tưởng, không tái lập prompt/backbone hoặc fusion weights của winner.

```python
def retrieve_training_examples(query, bank, labels, top_k=8):
    # query [B,D], bank [N,D], labels [N,C]. Bank is training-only.
    q = F.normalize(query, dim=-1)
    keys = F.normalize(bank, dim=-1)
    scores, ids = (q @ keys.T).topk(min(top_k, len(bank)), dim=-1)
    weights = scores.softmax(-1)
    evidence = (bank[ids] * weights[..., None]).sum(1)
    prior = (labels[ids].float() * weights[..., None]).sum(1)
    return evidence, prior, ids

# Concatenate [query, evidence, prior] for an ordinary classifier,
# or format the retrieved labeled rows as few-shot prompt examples.
# During training, exclude the query itself and related article duplicates.
# LLM negative filtering needs a false-negative audit: later stages cannot
# recover an item already discarded as definitely non-conspiratorial.
```

## Task 11. Formal reasoning — đừng để nội dung lấn logic {#task-11}

**Input/output:** Syllogisms → validity; có English/multilingual và noisy premises. Đánh giá accuracy cùng total content effect (TCE), gộp thành combined score.

**Ví dụ:** “Mọi A là B; mọi B là C” phải giữ cùng kết luận dù A/B/C là chim, đá hay tên vô nghĩa.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Subtask 1 English / official combined score | HABIB_TAZ: 100 / TCE 0 (đồng dẫn đầu) | YNU-HPCC: 100 / TCE 0 (đồng dẫn đầu) | Combined Score ↑; TCE ↓ |

**Đọc ranking cho đúng:** Overview Table 3 có nhiều đội đạt 100. Hai đội này là đồng dẫn đầu để đối chiếu, không dựng một runner-up #2 giả. Multilingual/noisy có thứ hạng khác; perfect English không chứng minh hết content effect. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.450/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**HABIB_TAZ.** Synthetic syllogistic data và nhiều objective để giảm bias content; thử Vanilla, Bias, DRO, MSE, KL và premise-selection objectives theo subtask. Bảng kết quả chỉ ra những cấu hình đều đạt trần ST1 nhưng khác nhiều ở noisy/multilingual. Cần ablate ở nơi chưa bão hòa thay vì tuyên bố mọi loss đều như nhau. [System paper](https://aclanthology.org/2026.semeval-1.139/)

**YNU-HPCC.** Dùng Qwen2-1.5B-Instruct cho English và XLM-RoBERTa-large cho multilingual; xử lý data/representation theo logic thay vì tin tính hợp lý thường thức. Paper báo perfect ST1 nhưng ST3 combined score chỉ 56.97, cho thấy transfer qua ngôn ngữ không tự có từ English ceiling. [System paper](https://aclanthology.org/2026.semeval-1.40/)

<figure><img alt="Table 2: cấu hình loss, accuracy, content effect và combined score. PDF trang 5; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-11.png"/><figcaption>Table 2: cấu hình loss, accuracy, content effect và combined score. PDF trang 5; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.139.pdf#page=5">Mở PDF gốc · trang 5</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| HABIB ST1 nhiều loss variants | Vanilla accuracy 100, TCE 0 | DRO/Bias/MSE variants vẫn 100, TCE 0 | Table 2: benchmark slice đã ở trần, không chứng minh gain. [Paper](https://aclanthology.org/2026.semeval-1.139/) |
| HABIB ST2: noisy-premise objective | Vanilla combined score 45.99 | KL+DRO+Bias (Large) 100 | Cùng paper Table 2; đổi cả cấu hình nên không gán toàn gain cho KL. [Paper](https://aclanthology.org/2026.semeval-1.139/) |
| YNU-HPCC language transfer | ST1 combined 100 | ST3 combined 56.97 | Khác evaluation slice, không phải English ablation. [Paper](https://aclanthology.org/2026.semeval-1.40/) |

### Điểm đáng học

Bài học đáng mang vào Olympic là structured parser + verifier và counterfactual renaming. Parse sai quantifier hoặc premise relevance thì theorem prover sẽ chứng minh nhầm bài. Kiểm tra premise consistency, existential import và timeout; “solver trả unknown” không được tự biến thành invalid.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Formal rules</h4><div class="stage-flow">A/E/I/O symbolic forms → validity</div><p>Một baseline CPU có thể rất mạnh nếu input đã parse.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Scratch structure parser</h4><div class="stage-flow">BiLSTM tags → quantifiers/terms/premises</div><p>Train từ synthetic forms hợp luật.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Counterfactual consistency</h4><div class="stage-flow">rename content / inject distractors → invariant validity</div><p>Group split theo logical structure để tránh memorization.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Verifier + repair</h4><div class="stage-flow">parse → solver → inspect inconsistent/unknown cases</div><p>Log parser error và solver error riêng.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| English accuracy đã 100 | Đánh giá noisy/multilingual/TCE | Không tốn epochs để tối ưu metric bão hòa. |
| Model đúng theo commonsense nhưng sai logic | Sinh content-incongruent examples | Giữ logical form cố định. |
| Verifier trả toàn valid | Check premise contradictions và vacuous truth | Đối chiếu existential conventions của dataset. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 11 — block cơ chế để học

Z3 checker nhận formulas đã parse. Đây là symbolic baseline đề xuất; không gán Z3 này cho HABIB/YNU-HPCC.

```python
def verify_logical_validity(premises, conclusion):
    # Inputs are already parsed Z3 Boolean/FOL formulas.
    # The parser is a separate learned or rule-based component.
    from z3 import Solver, Not, unsat, unknown
    solver = Solver()
    solver.set(timeout=2000)
    solver.add(*premises)
    solver.add(Not(conclusion))
    result = solver.check()
    if result == unknown:
        return "unknown"  # do not silently turn timeouts into invalidity.
    return "valid" if result == unsat else "invalid"

# Match the dataset's existential-import and quantifier conventions.
# Contradictory parsed premises entail everything in classical logic:
# check premise consistency before accepting a proof.
# Rename content words while keeping structure to measure content effects.
```

## Task 12. Abductive events — thêm một option sai mất toàn bộ điểm {#task-12}

**Input/output:** Target event + documents + 4 candidate causes → một tập options đúng, có thể nhiều đáp án. Exact set=1; nonempty proper subset gold=.5; có false positive=0.

**Ví dụ:** Mưa lớn và đê vỡ đều có thể là direct causes; thêm “chính sách giao thông” chỉ vì cùng bài báo có thể làm cả instance được 0 điểm.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Official instance-based partial-credit score | AILS-NTUA: 0.95 | d-itlab: 0.91 | Mean partial-credit score ↑ |

**Đọc ranking cho đúng:** Theo official overview Table 5. d-itlab system paper có snapshot public leaderboard xếp #3, khác qualified final bảng overview. HCMUS_RepeatedGames #3 final 0.90; không phải hai bảng mâu thuẫn về cùng tập đội. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.446/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**AILS-NTUA.** Hybrid document graph: dense + BM25 entry points, duyệt connected component và loại distractor docs; LLM reasoning trên evidence rồi post-hoc consistency cho options trùng/mâu thuẫn. So nhiều model families và self-consistency. Phần deterministic post-processing có thể bổ sung gain đáng kể sau model mạnh. [System paper](https://aclanthology.org/2026.semeval-1.252/)

**d-itlab.** Per-option surprisal, retrieval-guided evidence và multi-stage gating để chọn option set chính xác; tránh model chọn nguyên nhân nghe hợp lý theo prior nhưng không có evidence. Do limited time, họ chủ yếu dùng official dev cho internal train/validation, một điều kiện cần ghi khi đọc generalization. [System paper](https://aclanthology.org/2026.semeval-1.228/)

<figure><img alt="Figure 1: graph retrieval, abductive reasoning và consistency. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-12.png"/><figcaption>Figure 1: graph retrieval, abductive reasoning và consistency. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.252.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| AILS official-test configurations | Gemini 3 Flash raw 0.907 | + post-hoc consistency 0.943 | Table 4, cùng backbone. [Paper](https://aclanthology.org/2026.semeval-1.252/) |
| AILS multi-model ensemble | Raw 0.926 | + post-hoc consistency 0.952 | Paper làm tròn khác official overview .95. [Paper](https://aclanthology.org/2026.semeval-1.252/) |
| Official metric sensitivity | P là nonempty subset đúng: 0.5 | Thêm một false positive: 0.0 | Định nghĩa official; lý do cần conservative selection. [Paper](https://aclanthology.org/2026.semeval-1.446/) |

### Điểm đáng học

Đừng coi đây là softmax chọn một đáp án. Loss, thresholds và decoder phải phản ánh set prediction và chi phí false positive. Nếu evidence retrieval bỏ mất direct cause thì “lý luận kỹ hơn” chỉ có thể tăng prior hallucination. So các heuristics consistency bằng ablation giữ nguyên raw model outputs.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Lexical evidence + option scores</h4><div class="stage-flow">BM25 documents → score each cause</div><p>Đo evidence recall và một/multiple-answer slices.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Option-conditioned encoder</h4><div class="stage-flow">[event; option; evidence] → independent sigmoid</div><p>Không softmax across mutually nonexclusive causes.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Graph / distractor filtering</h4><div class="stage-flow">entity/event links → evidence subgraph</div><p>Kiểm tra direct cause versus background correlation.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Conservative set decoding</h4><div class="stage-flow">threshold + duplicate/exclusion consistency</div><p>Tune theo partial-credit scorer, không per-label accuracy.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Thêm option làm điểm giảm | Đổi threshold theo false-positive cost | Đọc official partial-credit formula trước loss design. |
| Model chọn cause ngoài evidence | Tách retrieval coverage và prior-induced errors | Không tăng reasoning context bằng docs nhiễu. |
| Post-hoc giúp nhưng không biết vì sao | Apply từng heuristic lên raw predictions cố định | Không retune toàn pipeline cùng lúc. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 12 — block cơ chế để học

Partial-credit function theo đúng công thức overview. Threshold selector chỉ là baseline; “None of the others” cần thêm mutual-exclusion logic.

```python
def aer_partial_credit(predicted, gold):
    predicted, gold = set(predicted), set(gold)
    if predicted == gold:
        return 1.0
    if predicted and predicted < gold:
        return 0.5
    return 0.0

def conservative_option_set(option_probabilities, threshold=0.75):
    chosen = [i for i, p in enumerate(option_probabilities) if p >= threshold]
    if not chosen:
        chosen = [int(np.argmax(option_probabilities))]
    return chosen

# An added false positive changes credit from 1 or .5 to ZERO.
# Tune thresholds on official dev scores, not plain label accuracy.
# The explicit 'None of the others' option must exclude all other choices.
```

## Task 13. AI code detection — xử lý file dài trước khi thêm model {#task-13}

**Input/output:** ST1/A: human–machine detection; B: generator attribution; C: fine-grained Human/AI/Hybrid/Adversarial classes.

**Ví dụ:** Một file có vài đoạn được AI sửa có thể bị bỏ qua nếu chỉ nhìn 512 token đầu; length và language shortcuts cũng có thể đánh lừa classifier.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Subtask C / official macro-F1 | YoungDSMLKZ: 0.78546 | TeleAI: 0.73332 | Macro-F1 ↑ |

**Đọc ranking cho đúng:** A/B có bảng khác. Paper winner làm tròn 0.7855; không dùng một dev F1 rất cao để thay score official C. Nguồn: [official overview](https://aclanthology.org/2026.semeval-1.445/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**YoungDSMLKZ.** Multi-stream: UniXcoder/ModernBERT supervised models, dynamic MIL trên windows cho file dài, classical handcrafted features và meta-stacking. Có routing/ưu tiên class để tận dụng nhánh mạnh ở Adversarial/AI/Human/Hybrid. Repo MIL phân loại từng chunk rồi max-pool logits; đây không phải mean-pool CLS của cả file. [System paper](https://aclanthology.org/2026.semeval-1.137/)

**TeleAI.** Data-centric full-parameter fine-tuning cùng multi-level ensemble; xử lý data quality, cân bằng các slices rồi fusion. Là đối chiếu quan trọng với winner nhiều nhánh: tăng compute chỉ hữu ích khi train/test generator, language, length distributions được kiểm soát. [System paper](https://aclanthology.org/2026.semeval-1.38/)

<figure><img alt="Figure 1: MIL encoder, handcrafted features và stacking. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2026/figures/task-13.png"/><figcaption>Figure 1: MIL encoder, handcrafted features và stacking. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2026.semeval-1.137.pdf#page=2">Mở PDF gốc · trang 2</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| YoungDSMLKZ official-test subsystem table | Language-routing LightGBM 0.4930 | Dynamic MIL-MaxPool + CatBoost 0.6331 | Table 2: subsystem comparison, không single-factor ablation. [Paper](https://aclanthology.org/2026.semeval-1.137/) |
| YoungDSMLKZ tiếp tục fusion | Meta-stacking only 0.6995 | Full ensemble 0.7855 | Nhiều nhánh thay đổi; không gán toàn gain cho MIL. [Paper](https://aclanthology.org/2026.semeval-1.137/) |
| Official C top two | YoungDSMLKZ 0.78546 | TeleAI 0.73332 | Overview Table 6, cùng metric/split. [Paper](https://aclanthology.org/2026.semeval-1.445/) |

### Điểm đáng học

Đo performance theo file length, programming language và problem/repository families. Random snippet split có thể rò style/source. Khi window bằng unfold, audit phần tail chưa đủ stride và padding chunks; pooling nhầm padding có thể làm một class thắng. Stacking phải dùng out-of-fold predictions, không train meta-head trên in-sample logits.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Lexical/code-style baseline</h4><div class="stage-flow">char n-grams + length/style → linear/GBDT</div><p>Đánh giá domain and length shift.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Short sequence encoder</h4><div class="stage-flow">tokens → small Transformer/BiLSTM → classes</div><p>Một baseline head-only để đo truncation loss.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Sliding-window MIL</h4><div class="stage-flow">chunks → shared encoder → per-chunk logits → pool</div><p>Ablate max/mean/logsumexp ở cùng token budget.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>OOF stacking</h4><div class="stage-flow">neural + lexical + metadata → meta-head</div><p>Chia folds theo problem/repository, calibration trên dev.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Sai nhiều ở file dài | Đổi head-only sang head+tail/sliding windows | Audit coverage tail và valid-chunk mask. |
| Dev cao, generator mới tụt | Group/domain split và held-out-generator checks | Đừng chỉ tăng epochs. |
| Stacking đẹp bất thường | Kiểm tra predictions có thật sự OOF | Meta-head không được thấy in-sample labels gián tiếp. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 13 — block cơ chế để học

Window starts và MIL max-logit pooling tự viết, có giữ tail cuối và mask padding. Đây là core mechanism, không full ensemble winner.

```python
def code_window_starts(length, window=512, stride=256):
    if length <= window:
        return [0]
    starts = list(range(0, length-window+1, stride))
    if starts[-1] != length-window:
        starts.append(length-window)  # keep the final partial tail.
    return starts

def mil_max_pool(chunk_logits, valid_chunks):
    # chunk_logits [B,W,C], valid_chunks [B,W]. At least one real chunk.
    masked = chunk_logits.masked_fill(~valid_chunks[..., None], -torch.inf)
    return masked.max(dim=1).values

# MIL classifies chunks before max pooling: max(logits), not mean(features).
# Compare head-only, head+tail and full sliding windows at equal token budget.
# Build stacking features out-of-fold and split by problem/repository family.
```

## Review code gốc — đã đọc module nào? {#code-audit}

Đọc tĩnh các file công khai dưới đây; chưa chạy lại training hoặc API của các đội. Link được ghim commit đọc ngày 03/12/2026. Source manifest lưu commit và blob SHA để phân biệt code snapshot với paper.

| File / block | Đã quan sát trong code | Bài học chuyển sang bài của mình |
| --- | --- | --- |
| [UAlberta-NLP/SemEval2026-EmoVA: distilBERT_BiLSTM.py:223](https://github.com/UAlberta-NLP/SemEval2026-EmoVA/blob/efbe9a32257ee148cb5a50a9513a3b7399de430b/distilBERT_BiLSTM.py#L223) | ModelSubtask1 trả per-time-step logits; ModelSubtask2B ở dòng 258 lấy hai last hidden states ghép lại. Không thể đổi target sequence→group mà giữ nguyên output interpretation. | Tensor contract và cách đọc hidden state quan trọng hơn nhãn 'hybrid Transformer–BiLSTM'. |
| [ther7777/semeval-2026-task6-camsr-cot: src/camsr_cot/pipeline.py:261](https://github.com/ther7777/semeval-2026-task6-camsr-cot/blob/9cd862020c9f4a98819da9cc2bce2525db0571ed/src/camsr_cot/pipeline.py#L261) | Gate phân direct_ids/step2_ids/step3_ids theo label và confidence High. Code còn cache/resume JSONL theo sample ID; đây là phần tiết kiệm chi phí và giúp audit route. | Selective computation: đọc false accepts và số calls của từng nhánh. |
| [howarudo/semeval-2026-task-9-utokyo-tsuruoka-lab: src/subtask_2_train_SFP.py:56](https://github.com/howarudo/semeval-2026-task-9-utokyo-tsuruoka-lab/blob/6fdbaa60f43994f2497213aef8831ba5ac07d731/src/subtask_2_train_SFP.py#L56) | shift_logits_with_zero_reference lấy logits các label tokens trừ token 0. SFPTrainer.compute_loss dòng 135 dùng BCE ở answer position, không softmax một nhãn hay sinh JSON từng token. | Một causal LM có thể được huấn luyện như multi-label classifier bằng vocabulary projection. |
| [YoungDSMLKZ/YoungDSMLKZ-SemEval-13-c-solution: notebooks/mil_model.py:52](https://github.com/YoungDSMLKZ/YoungDSMLKZ-SemEval-13-c-solution/blob/92c1c6d7fecfb4a5e5489f4e61a377b061270fd7/notebooks/mil_model.py#L52) | MilUnixCoder.forward tạo windows bằng unfold, giới hạn chunks bằng head+tail, phân loại từng CLS rồi max trên logits. Audit phần tail không khớp stride và padding trước khi dùng lại. | MIL ở cấp logit khác mean-pool feature; không bỏ mất coverage của file dài. |

## Một vòng thực hành 5 giờ

| Thời gian | Việc làm | Kết quả cần có |
| --- | --- | --- |
| 0–30 phút | Chốt contract, split, metric và 10 ví dụ | Scorer sanity checks, baseline không neural |
| 30–100 phút | Train một baseline nhỏ ổn định | Validation theo class/domain/length; lưu checkpoint |
| 100–180 phút | Chọn một lỗi lớn và một thay đổi | Ablation chỉ đổi một yếu tố, cùng budget |
| 180–240 phút | Đọc error groups; kiểm tra seed/calibration | Phân biệt gain thật với variance/leakage |
| 240–300 phút | Chốt model, inference và output contract | Không đổi toàn architecture sát deadline |

Không cố dựng lại mọi API/LLM top solution trong 5 giờ. Chọn subproblem có dữ liệu và weights hợp luật; nếu luật scratch thì bỏ teacher, pretrained embeddings và các dịch vụ sinh dữ liệu không được phép. Các mốc giờ là kế hoạch học, không phải thời gian train đã đo.

## Nguồn tham khảo và credit hình {#sources}

- **2026.semeval-1.6:** nchellwig at SemEval-2026 Task 3: Self-Consistent Structured Generation (SCSG) for Dimensional Aspect-Based Sentiment Analysis using Large Language Models. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.6/)
- **2026.semeval-1.15:** lmfaoooo at SemEval-2026 Task 1: Humor Is an Audience. Preference Modeling for Constrained Humor Generation. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.15/)
- **2026.semeval-1.38:** TeleAI at SemEval-2026 Task 13: Data-Centric Full-Parameter Fine-Tuning with Multi-Level Ensembling for Generated Code Detection. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.38/)
- **2026.semeval-1.40:** YNU-HPCC at SemEval-2026 Task 11: Mitigating Content Effects in Syllogistic Reasoning with Qwen2-1.5B-Instruct and XLM-RoBERTa-Large for English and Multilingual TasksMultilingual Tasks. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.40/)
- **2026.semeval-1.56:** NLPGroup8 at SemEval-2026 Task 2: Diverse Ensembles and Hierarchical Transformers for Emotional State Prediction. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.56/)
- **2026.semeval-1.64:** mdok-style at SemEval-2026 Task 10: Finetuning LLMs for Conspiracy Detection. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.64/)
- **2026.semeval-1.87:** UAlberta at SemEval-2026 Task 2: Temporal Fusion Models for Predicting Affect Over Time. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.87/)
- **2026.semeval-1.110:** BAHAHA at SemEval-2026 Task 1: Multi-Style Humor Generation via Comedian-Inspired Prompting and LLM Self-Assessment. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.110/)
- **2026.semeval-1.120:** PolDeck at SemEval-2026 Task 9: Multilingual Online Polarization Detection via Hybrid Model Ensembling and Data Augmentation. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.120/)
- **2026.semeval-1.128:** NJUSTKMG at SemEval 2026 Task 10 PsyCoMark—Subtask 2:Conspiracy Detection. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.128/)
- **2026.semeval-1.137:** YoungDSMLKZ at SemEval-2026 Task 13: MIL-UniXcoder with Meta-Stacking and Handcrafted Features for AI-Generated Code Detection. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.137/)
- **2026.semeval-1.139:** HABIB_TAZ at SemEval-2026 Task 11: Disentangling Formal Logic from Content via Synthetic Training and Multi-Objective Optimization. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.139/)
- **2026.semeval-1.147:** FactUEP at SemEval-2026 Task 4: Structured Narrative Similarity Scoring with Aspect Decomposition and Weak-Signal Gating. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.147/)
- **2026.semeval-1.175:** AILS-NTUA at SemEval-2026 Task 8: Query Diversity via Nested Reciprocal Rank Fusion and Evidence-Guided Agentic Generation for Multi-Turn RAG. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.175/)
- **2026.semeval-1.202:** AsymVerify at SemEval-2026 Task 6: Asymmetric Confidence-Gated Verification for Political Evasion Detection. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.202/)
- **2026.semeval-1.206:** TeleAI at SemEval-2026 Task 6: A Confidence-Aware Multi-Stage Reasoning Framework with Chain-of-Thought. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.206/)
- **2026.semeval-1.211:** UTokyo Tsuruoka Lab at SemEval-2026 Task 9: Efficient Single Forward Pass Inference for Multi-Label Polarization Classification. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.211/)
- **2026.semeval-1.216:** RaguTeam at SemEval-2026 Task 8: Meno and Friends in a Judge-Orchestrated LLM Ensemble for Faithful Multi-Turn Response Generation. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.216/)
- **2026.semeval-1.219:** Takoyaki at SemEval-2026 Task 3: Ensembling LLM Predictions using Demonstration Retrieval for Dimensional Aspect-based Sentiment Analysis. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.219/)
- **2026.semeval-1.228:** d-itlab at SemEval-2026 Task 12: Per-Option Surprisal and Multi-Stage Gating for Precision-Oriented Causal Reasoning. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.228/)
- **2026.semeval-1.246:** SRCB at SemEval-2026 Task 5 A Multi-Target Finetuning Framework for Large Language Models with Joint Regression and Text Generation. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.246/)
- **2026.semeval-1.252:** AILS-NTUA at SemEval-2026 Task 12: Graph-Based Retrieval and Reflective Prompting for Abductive Event Reasoning. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.252/)
- **2026.semeval-1.290:** COGNAC at SemEval-2026 Task 4: Evaluating Narrative Components with LLMs for Hard Story Similarity Cases. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.290/)
- **2026.semeval-1.340:** UAlberta at SemEval-2026 Task 5: Disambiguating Stories via Task Decomposition. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.340/)
- **2026.semeval-1.399:** uir-cis-7 at SemEval-2026 Task 7: Zero-Shot Chain-of-Thought Reasoning for Cross-Cultural Daily Knowledge. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.399/)
- **2026.semeval-1.429:** SemEval-2026 Task 4: Narrative Story Similarity and Narrative Representation Learning. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.429/)
- **2026.semeval-1.438:** GUIR at SemEval-2026 Task 7: Probing Cultural Knowledge in LLMs via Multi-Agent Debate. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.438/)
- **2026.semeval-1.444:** SemEval-2026 Task 10: PsyCoMark – Psycholinguistic Conspiracy Marker Extraction and Detection. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.444/)
- **2026.semeval-1.445:** SemEval-2026 Task 13: Detecting Machine-Generated Code with Multiple Programming Languages, Generators, and Application Scenarios. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.445/)
- **2026.semeval-1.446:** SemEval-2026 Task 12: Abductive Event Reasoning: Towards Real-World Event Causal Inference for Large Language Models. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.446/)
- **2026.semeval-1.447:** SemEval-2026 Task 8: MTRAGEval: Evaluating Multi-Turn RAG Conversations. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.447/)
- **2026.semeval-1.448:** SemEval-2026 Task 5: Rating Plausibility of Word Senses in Ambiguous Stories through Narrative Understanding. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.448/)
- **2026.semeval-1.449:** SemEval-2026 Task 6: CLARITY – Unmasking Political Question Evasions. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.449/)
- **2026.semeval-1.450:** SemEval-2026 Task 11: Disentangling Content and Formal Reasoning in Large Language Models. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.450/)
- **2026.semeval-1.451:** SemEval-2026 Task 2: Predicting Variation in Emotional Valence and Arousal over Time from Ecological Essays. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.451/)
- **2026.semeval-1.452:** SemEval-2026 Task 3: Dimensional Aspect-Based Sentiment Analysis (DimABSA). [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.452/)
- **2026.semeval-1.453:** SemEval-2026 Task 9: Detecting Multilingual, Multicultural and Multievent Online Polarization. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.453/)
- **2026.semeval-1.454:** SemEval-2026 Task 1: MWAHAHA, Models Write Automatic Humor And Humans Annotate. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.454/)
- **2026.semeval-1.455:** SemEval-2026 Task 7: Everyday Knowledge Across Diverse Languages and Cultures. [ACL Anthology / PDF](https://aclanthology.org/2026.semeval-1.455/)

Các hình/bảng thuộc tác giả paper; mỗi crop ghi trang và giữ nguyên nội dung. File `research/semeval2026/figures.json` lưu tọa độ crop cùng SHA-256. Không dùng ảnh tạo sinh để thay diagram hoặc số liệu khoa học.
