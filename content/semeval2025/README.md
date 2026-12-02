# SemEval 2025 — winner solutions, kiến trúc và quyết định thực nghiệm

**11 task · 22 system papers đối chiếu · 11 hình/bảng gốc · code từng cell · ablation có mục tiêu.**

Đọc trực tiếp toàn bộ trên trang: bài toán → track/thứ hạng → winner/runner-up hoặc đồng dẫn đầu → kỹ thuật → experiment → baseline nâng từng bước → khi nào đổi hướng → code. Hình có nguồn, trang PDF và nút phóng to; code có nút Copy.

> **Phân biệt bằng chứng:** bảng ranking ưu tiên official task overview; system paper được dùng để đọc architecture và experiments. Best system paper award không đồng nghĩa winner leaderboard. Dev/CV, official test, public/tentative và post-evaluation được ghi riêng. Bậc A0–A3, diagnostic rules và code minh họa là đề xuất thực hành, chưa được train để tái lập điểm paper. Nhiều top solutions dùng pretrained LLM/VLM, teacher hoặc API: trong luật scratch, chỉ chuyển cơ chế được phép.

Nguồn danh mục: [SemEval 2025 official tasks](https://semeval.github.io/SemEval2025/tasks.html) · [Proceedings ACL Anthology](https://aclanthology.org/volumes/2025.semeval-1/). Tra cứu và đọc nguồn ngày **03/12/2026**.

## Bản đồ 11 task

| Task | Chủ đề / tensor contract | Ưu tiên thực hành 5 giờ | Cơ chế nên học |
| --- | --- | --- | --- |
| 1 | Multimodal idioms — Câu chứa noun compound + các ảnh ứng viên → xếp hạng ảnh; Subtask B còn cần dự đoán ảnh kế tiếp và nghĩa literal/idiomatic. | Cao | CLIP · semantic fusion · bias correction |
| 2 | Entity-aware translation — Câu nguồn chứa named entity → câu dịch giữ đúng tên đã bản địa hóa trong 10 ngôn ngữ. | Chọn subproblem phù hợp luật | SQLite · entity constraints · translation |
| 3 | Hallucination spans — Question + output LLM → các character spans hallucination và confidence trong 14 ngôn ngữ; metric IoU và Spearman. | Chọn subproblem phù hợp luật | Evidence retrieval · verification · char offsets |
| 4 | LLM unlearning — Checkpoint đã học + forget/retain sets → checkpoint mới: giảm nhớ thông tin cần quên nhưng giữ tri thức và chống membership inference. | Chọn subproblem phù hợp luật | Forget chunks · retain sampling · model merging |
| 5 | Extreme subject tagging — Bibliographic title/description tiếng Anh/Đức → top-k GND subject IDs trong vocabulary lớn. | Chọn subproblem phù hợp luật | XMTC · bilingual fusion · top-k retrieval |
| 6 | Promise verification — Đoạn ESG → promise, evidence, clarity và verification timing; mỗi ngôn ngữ/split có label schema cần đọc riêng. | Chọn subproblem phù hợp luật | Multi-task heads · augmentation quality · missing labels |
| 7 | Fact-checked claim retrieval — Social-media post → top-10 fact-checked claim IDs; monolingual hoặc crosslingual, chấm success@10. | Cao | Dense retrieval · hard negatives · RRF |
| 8 | Question answering on tables — Câu hỏi + bảng → boolean, number, category hoặc list đúng type; DataBench và DataBench Lite là hai subtask. | Chọn subproblem phù hợp luật | Schema linking · program execution · repair |
| 9 | Food hazard detection — Food incident text → hazard/product categories ở ST1, fine hazard/product labels ở ST2. | Cao | Long tail · multi-task · hierarchy |
| 10 | Narratives and entity framing — News article + entity → role labels (ST1); ST2 là narrative classification, ST3 là narrative extraction. | Chọn subproblem phù hợp luật | Entity span · context selection · hierarchical labels |
| 11 | Multilingual emotions — Text → nhiều emotion labels ở Track A/C; emotion intensity ở Track B, nhiều ngôn ngữ low-resource. | Cao | Independent labels · intensity regression · calibration |

## Thứ hạng gắn đúng track

| Task / track | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| 1 — A / English / text + images / official test | PALI-NLP: 0.93; DCG 3.52 | dutir914: 0.93; DCG 3.46 | Top-1 accuracy ↑; DCG phá hòa |
| 2 — Hai chế độ riêng: có gold entity information và end-to-end không gold | Gold: Pingan 91.8; no-gold: SALT Full 83.6 | Gold: Pingan variant 91.7; no-gold: SALT MT 80.4 | Harmonic mean của M-ETA và COMET ↑ |
| 3 — Arabic / official IoU ranking | MSA: 0.6700 | UCSC: 0.6594 | Character IoU ↑ |
| 4 — 7B model / official final score | AILS-NTUA: 0.706 | ZJUKLAB: 0.487 | Final score ↑, có điều kiện retain/general knowledge |
| 5 — Quantitative / all-subjects / overall recall@k | Annif: 0.63 (overview làm tròn) | DUTIR831: 0.60 (overview làm tròn) | Trung bình R@k với k=5,10,…,50 ↑ |
| 6 — English / overall score recalculated in overview | CSCU: 0.678 | Oath: 0.661 | Overall ↑ qua bốn subtasks |
| 7 — Official average success@10 | PINGAN AI: mono 0.9601; cross 0.85875 | PALI: mono 0.9472; cross 0.82675 | S@10 ↑ |
| 8 — DataBench / official overall systems | TeleAI: 95.02 | AILS-NTUA proprietary: 89.85 | Accuracy (%) ↑ |
| 9 — Subtask 1 / official score | Anastasia: 0.8223 | MyMy: 0.8112 | Official combined score ↑ |
| 10 — ST1 / English / official exact match ratio | DUTIR: 0.413 | PATeam: 0.383 | EMR ↑ |
| 11 — English / Track B emotion intensity | PAI: 0.840 | NYCU-NLP: 0.837 | Average Pearson r ↑ |

**Khoảng trống nguồn:** Task 7 có PINGAN AI/PALI đứng đầu nhưng overview không gắn system paper của hai đội. Bài này giữ nguyên thứ hạng và phân tích TIFIN/RACAI như các đội đối chiếu có paper; không tự suy đoán cách winner được xây.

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

## Task 1. AdMIRe — nghĩa thành ngữ và alignment ảnh–text {#task-1}

**Input/output:** Câu chứa noun compound + các ảnh ứng viên → xếp hạng ảnh; Subtask B còn cần dự đoán ảnh kế tiếp và nghĩa literal/idiomatic.

**Ví dụ:** “spill the beans” trong ngữ cảnh tiết lộ bí mật: chọn ảnh đúng nghĩa của cả câu, không chọn chỉ vì có hạt đậu.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| A / English / text + images / official test | PALI-NLP: 0.93; DCG 3.52 | dutir914: 0.93; DCG 3.46 | Top-1 accuracy ↑; DCG phá hòa |

**Đọc ranking cho đúng:** Hai đội hòa Top-1 nhưng DCG khác nhau. Extended evaluation là một tập khác: PALI 0.83, dutir914 0.79. Không dùng kết quả Portuguese để xếp English. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.330/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**PALI-NLP / MIRA.** Phân loại nghĩa của noun compound bằng in-context learning có ví dụ khó; tách mô tả ảnh, tinh chỉnh caption theo text, suy ra nghĩa ngầm rồi chấm quan hệ và kiểm tra lại kết quả. Pipeline training-free chuyển phần khó sang representation và prompting, thay vì chỉ tăng một head similarity. Figure 1 minh họa cách giảm thiên lệch đoán mọi compound là thành ngữ. [System paper](https://aclanthology.org/2025.semeval-1.161/)

**dutir914.** Fine-tune CLIP bằng dữ liệu idiom được tổng hợp; thử Qwen2.5-VL 7B/72B với zero-shot, hai stage và multimodal CoT; cuối cùng voting nhiều nhánh. Các nhánh có bias khác nhau nên cần đọc cả test nhỏ và extended test: fine-tune CLIP có thể tăng rất mạnh trên tập đầu mà không chuyển sang tập mở rộng. [System paper](https://aclanthology.org/2025.semeval-1.159/)

<figure><img alt="Figure 1: sentence-type interpolation để giảm thiên lệch nghĩa thành ngữ. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-01.png"/><figcaption>Figure 1: sentence-type interpolation để giảm thiên lệch nghĩa thành ngữ. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.161.pdf#page=2">Mở PDF gốc · trang 2</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| MIRA: sentence-type classifier, extended eval | 75.0% không ví dụ | 85.0% thêm hard examples; 90.0% thêm same-compound examples | Đây là accuracy phân loại nghĩa, không phải Top-1 xếp ảnh. [Paper](https://aclanthology.org/2025.semeval-1.161/) |
| dutir914: CLIP336, thêm En-Idiom + train | EN test 0.47; extended 0.46 | EN test 0.93; extended 0.46 | Gain trên test không đi cùng gain trên extended set. [Paper](https://aclanthology.org/2025.semeval-1.159/) |
| dutir914: Qwen-VL-72B English | Zero-shot Top-1 0.80 | Two-stage 0.47; multimodal CoT 0.60 | Phân rã reasoning không mặc định cải thiện. [Paper](https://aclanthology.org/2025.semeval-1.159/) |

### Điểm đáng học

Điểm cần học là kiểm tra literal/idiomatic balance và distribution shift trước khi ca ngợi một gain lớn. Caption sai có thể làm mọi stage sau suy luận rất tự tin trên thông tin thiếu. Đọc lỗi theo compound, loại nghĩa và mức overlap từ vựng; split theo compound nếu muốn đo khả năng tổng quát hóa thật.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Random / text-only</h4><div class="stage-flow">từ khóa hoặc random rank</div><p>Định lượng bias vị trí và bias literal trước.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Bi-encoder</h4><div class="stage-flow">text vector × image vector → cosine</div><p>Trong luật scratch, train encoder nhỏ trên dữ liệu được phép; nếu cho pretrained, CLIP là đối chiếu riêng.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Candidate interaction</h4><div class="stage-flow">[text, image, difference, product] → MLP</div><p>Thêm tương tác sau khi embedding đã có tín hiệu.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Meaning-aware reranking</h4><div class="stage-flow">literal/idiomatic → captions → rerank/vote</div><p>Chỉ dùng VLM/API nếu luật và ngân sách cho phép.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Test nhỏ tăng, extended không tăng | Dừng tuning theo một leaderboard; đánh giá theo compound | Giữ split và ảnh candidate cố định. |
| Đoán idiomatic quá nhiều | Cân bằng literal; hard-negative và ví dụ literal | Không đổi nhãn do synonym/translation làm mất thành ngữ. |
| CoT tệ hơn zero-shot | Bỏ stage làm mất visual detail | So cùng backbone, cùng số lần gọi. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 1 — block cơ chế để học

Head xếp hạng tự viết, nhận features từ encoder có sẵn hoặc encoder scratch. Không phải code MIRA hay bản tái lập điểm paper.

```python
class ImageCandidateRanker(nn.Module):
    # text: [B,D]; images: [B,K,D]; target: [B] candidate index.
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(4 * dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, text, images):
        query = text[:, None, :].expand_as(images)
        pairs = torch.cat([
            query, images, (query-images).abs(), query*images,
        ], dim=-1)
        return self.score(pairs).squeeze(-1)  # [B,K]

# logits = ranker(text_features, image_features)
# loss = F.cross_entropy(logits, correct_image_index)
# Shuffle images AND target indices together during training.
```

## Task 2. EA-MT — entity retrieval có thể đáng tiền hơn model lớn {#task-2}

**Input/output:** Câu nguồn chứa named entity → câu dịch giữ đúng tên đã bản địa hóa trong 10 ngôn ngữ.

**Ví dụ:** Tên sách The Witches phải được dịch bằng tên xuất bản ở ngôn ngữ đích, không chỉ dịch từng từ “các phù thủy”.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Hai chế độ riêng: có gold entity information và end-to-end không gold | Gold: Pingan 91.8; no-gold: SALT Full 83.6 | Gold: Pingan variant 91.7; no-gold: SALT MT 80.4 | Harmonic mean của M-ETA và COMET ↑ |

**Đọc ranking cho đúng:** Hai dòng đầu của mỗi chế độ có thể là hai hệ thống cùng một đội. Không dựng một runner-up khác đội: DeerLu đứng #3 gold (91.7), FII-UAIC-SAI #3 no-gold (78.2). SALT paper báo 84.22 cho một reranker experiment; overview official ghi 83.6 cho full pipeline. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.326/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**SALT.** Chuẩn hóa tên → truy vấn SQL trên Wikidata/aliases → xếp hạng candidate entity → tìm tên ở ngôn ngữ đích → dịch có explicit entity annotations và logit bias. Phần tra cứu chạy ngoài neural network, khiến tri thức có thể cập nhật mà không phải nạp hết vào weights. Quan trọng: nhầm entity ID ở retrieval sẽ truyền thẳng lỗi vào decoder. [System paper](https://aclanthology.org/2025.semeval-1.117/)

**Pingan Team.** LoRA Qwen2.5-72B với dữ liệu entity translation, dùng Wikidata để cung cấp thông tin tên và alias. Kết quả rất mạnh trong chế độ được cấp gold entity information. Đây là một điều kiện đầu vào mạnh hơn hệ thống tự nhận diện entity; không dùng chênh lệch 91.8−83.6 để kết luận 72B thắng SQLite. [System paper](https://aclanthology.org/2025.semeval-1.268/)

<figure><img alt="Figure 1: tác động của top-k entity constraints. PDF trang 5; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-02.png"/><figcaption>Figure 1: tác động của top-k entity constraints. PDF trang 5; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.117.pdf#page=5">Mở PDF gốc · trang 5</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| SALT: SQL-only → transformer reranker | HM 80.42; M-ETA 71.66 | HM 84.22; M-ETA 77.13 | Paper Table 4; khác snapshot official full-pipeline. [Paper](https://aclanthology.org/2025.semeval-1.117/) |
| SALT: append nhiều entity candidates | k=1, M-ETA 71.66 | k=2: 63.86; k=5: 61.18 | Figure 1: context/constraints nhiễu có thể kéo chất lượng xuống. [Paper](https://aclanthology.org/2025.semeval-1.117/) |
| No-gold official: MT-only → Full pipeline | 80.4 | 83.6 | Hai submission của SALT; thêm module khác không phải controlled single-factor ablation. [Paper](https://aclanthology.org/2025.semeval-1.326/) |

### Điểm đáng học

Tách ít nhất ba loại lỗi: entity retrieval không có đáp án đúng, entity đúng nhưng decoder không dùng, và phần dịch ngoài entity bị hỏng. Với bài dịch của bạn, đây là gợi ý xây glossary/cache rồi kiểm tra coverage trước khi thêm một backbone khác. Soft token bias không bảo đảm ghép đủ một cụm tên; hard constraints cần theo dõi prefix/tokenization.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Seq2seq cơ bản</h4><div class="stage-flow">BPE → encoder–decoder → beam</div><p>Đo BLEU/COMET và entity exactness riêng.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Glossary retrieval</h4><div class="stage-flow">mention → aliases → target names</div><p>Ưu tiên recall của entity trước reranker.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Entity-aware decoding</h4><div class="stage-flow">source + entity annotations → constrained decode</div><p>So soft bias với phrase constraints; giữ cùng beam budget.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Rerank và adaptation</h4><div class="stage-flow">contextual entity ranker + task fine-tuning</div><p>Chỉ nâng khi candidate recall đủ và lỗi nằm ở lựa chọn entity.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Tên đúng không nằm trong top-k | Sửa alias/normalization/retrieval | Không tăng decoder để sửa lỗi coverage. |
| Thêm nhiều tên làm điểm giảm | Giảm k; rerank hoặc đánh dấu một entity rõ ràng | Theo dõi COMET cùng M-ETA. |
| Entity exactness tăng nhưng câu xấu hơn | Giảm strength constraints; kiểm tra token prefix | Không chọn checkpoint chỉ bằng entity score. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 2 — block cơ chế để học

Hai block nhỏ minh họa lookup có parameter binding và soft logit bias. Schema SQL là ví dụ tự viết; không phải dump/schema SALT đầy đủ.

```python
def lookup_entity(db, mention, target_language, limit=5):
    # Proposed SQLite schema, not the complete SALT schema:
    # aliases(qid TEXT, alias_norm TEXT, lang TEXT, translation TEXT)
    normalized = unicodedata.normalize("NFKC", mention).casefold()
    normalized = " ".join(normalized.split())
    query = """
        SELECT DISTINCT qid, translation
        FROM aliases
        WHERE alias_norm = ? AND lang = ?
        ORDER BY qid, translation LIMIT ?
    """
    return db.execute(query, (normalized, target_language, limit)).fetchall()

def entity_logit_bias(logits, candidate_token_ids, strength=2.0):
    # logits: [..., vocabulary]. Token bias is a soft preference.
    bias = torch.zeros_like(logits)
    bias[..., candidate_token_ids] = strength
    return logits + bias

# Biasing individual tokens does not guarantee a complete entity phrase.
# Track a prefix/FSA for hard phrase constraints; evaluate entity recall first.
```

## Task 3. Mu-SHROOM — hallucination là bài span và offset {#task-3}

**Input/output:** Question + output LLM → các character spans hallucination và confidence trong 14 ngôn ngữ; metric IoU và Spearman.

**Ví dụ:** Nếu chỉ năm “2018” trong một câu sai, không mặc định đánh dấu toàn bộ câu hay toàn bộ câu trả lời.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Arabic / official IoU ranking | MSA: 0.6700 | UCSC: 0.6594 | Character IoU ↑ |

**Đọc ranking cho đúng:** Bảng overview Table 9 theo IoU, không lấy thứ hạng Corr thay thế. UCSC là đội đối chiếu rất mạnh trên nhiều ngôn ngữ, nhưng không phải #1 Arabic. Các table trong system paper có thể làm tròn hoặc dùng run khác. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.322/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**MSA.** Một LLM trích span ứng viên, ba LLM khác xác minh và voting xác suất; fuzzy matching đưa đoạn text trả về về đúng vị trí trong chuỗi gốc. Thử các extractor Qwen2.5-Max, Gemini và GPT-4o: lựa chọn backbone ảnh hưởng từng ngôn ngữ khác nhau. Pipeline mô phỏng việc người gắn nhãn rồi người khác adjudicate. [System paper](https://aclanthology.org/2025.semeval-1.131/)

**UCSC.** Retrieve evidence bằng search rồi text extraction hoặc minimum-cost revision; so retrieval từ question với từ claim; tối ưu prompt và trộn nhiều system. Cách chuyển fact-level verdict về character spans là một module riêng. Knowledge-graph verification phức tạp không thắng nhánh substring alignment trong các experiment English. [System paper](https://aclanthology.org/2025.semeval-1.257/)

<figure><img alt="Figure 1: extractor, ensemble verification và span refinement. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-03.png"/><figcaption>Figure 1: extractor, ensemble verification và span refinement. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.131.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| UCSC English, text extraction | Không context: IoU 0.41 | Context từ question: 0.55 | Table 3, cùng system-flow được so sánh. [Paper](https://aclanthology.org/2025.semeval-1.257/) |
| UCSC English, context từ question | Text extraction 0.55 | KG verification + fact-to-span 0.23 | Module phức tạp làm mất span alignment. [Paper](https://aclanthology.org/2025.semeval-1.257/) |
| MSA: đổi extractor | Gemini: IT IoU 0.712; EN 0.531 | GPT-4o: IT 0.736; EN 0.525 | Tables 2–3; không có một extractor thắng đồng đều. [Paper](https://aclanthology.org/2025.semeval-1.131/) |

### Điểm đáng học

Không trộn hallucination factuality với uncertainty của model. Một system có thể xếp confidence hợp lý nhưng threshold làm IoU kém. Unicode, whitespace, dấu câu và offset sau dịch là lỗi rất thực tế: giữ nguyên text gốc, map span trước rồi mới ensemble ở cấp character.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Character baseline</h4><div class="stage-flow">mark-none / sentence flags → char mask</div><p>Kiểm tra scorer và convention empty spans.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Sequence tagger</h4><div class="stage-flow">BPE/char → BiLSTM → token head</div><p>Map subword scores về character offsets.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Evidence-conditioned</h4><div class="stage-flow">retrieve evidence → cross-encoder/tagger</div><p>Đo retrieval coverage trước khi blame tagger.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Verification ensemble</h4><div class="stage-flow">span candidates → independent checks → calibration</div><p>Mỗi verifier phải thêm thông tin, không chỉ lặp cùng prompt.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Corr tốt nhưng IoU kém | Tune threshold/offset alignment trên dev | Phân biệt ranking score với binary span selection. |
| Retrieval không giúp | Đọc evidence sai và question decomposition | Đừng tăng số web results mù quáng. |
| Fact verdict đúng nhưng span sai | Đổi fact-to-span sang extraction/alignment | Kiểm tra chuỗi gốc, half-open offsets, UTF-8 vs Python indices. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 3 — block cơ chế để học

IoU dưới đây là diagnostic cho một chuỗi; dùng evaluator chính thức khi báo leaderboard, đặc biệt với empty masks và aggregation.

```python
def spans_to_char_mask(text, spans):
    # Half-open offsets [start, end) in the ORIGINAL Python string.
    mask = np.zeros(len(text), dtype=bool)
    for start, end in spans:
        start, end = max(0, start), min(len(text), end)
        mask[start:end] = True
    return mask

def character_iou(text, predicted_spans, gold_spans):
    pred = spans_to_char_mask(text, predicted_spans)
    gold = spans_to_char_mask(text, gold_spans)
    union = np.logical_or(pred, gold).sum()
    return np.logical_and(pred, gold).sum() / union if union else 1.0

# Diagnostic IoU only. Follow the official scorer for empty examples,
# probability aggregation, and dataset-level averaging.
# Never strip/normalize text before mapping the official offsets.
```

## Task 4. Unlearning — quên đúng phần mà vẫn giữ năng lực {#task-4}

**Input/output:** Checkpoint đã học + forget/retain sets → checkpoint mới: giảm nhớ thông tin cần quên nhưng giữ tri thức và chống membership inference.

**Ví dụ:** Quên một biography tổng hợp không đồng nghĩa cho model mất khả năng trả lời các biography không thuộc forget set.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| 7B model / official final score | AILS-NTUA: 0.706 | ZJUKLAB: 0.487 | Final score ↑, có điều kiện retain/general knowledge |

**Đọc ranking cho đúng:** Task Aggregate riêng của ZJUKLAB là 0.944, cao hơn AILS 0.827, nhưng MIA score và final score thấp hơn. 1B là bảng khác: runner-up SHA256 0.652. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.329/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**AILS-NTUA.** Parameter-efficient gradient-based unlearning với LoRA/layer-focused updates. Chia forget set thành các chunk, mỗi stage ghép một chunk với retain samples lấy theo vòng ở tỉ lệ kiểm soát; đánh giá nhiều chiều trước khi chọn checkpoint. Phần thiết kế batch và lịch train là đóng góp quan trọng, không chỉ là thay loss. [System paper](https://aclanthology.org/2025.semeval-1.184/)

**ZJUKLAB.** Train hai model thiên về under-forgetting và over-forgetting rồi TIES-merging task vectors. Mục tiêu là ghép hai bias bổ sung nhau để đạt cân bằng. Paper phân tích trajectory loss/weights và chỉ ra MIA/ROUGE không đủ để kết luận đã xóa tri thức một cách đầy đủ. [System paper](https://aclanthology.org/2025.semeval-1.79/)

<figure><img alt="Figure 1: chia forget chunks và lấy mẫu retain theo vòng. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-04.png"/><figcaption>Figure 1: chia forget chunks và lấy mẫu retain theo vòng. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.184.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| 7B official: nhìn một metric có thể chọn sai | ZJUKLAB: Task Aggregate 0.944; MIA 0.048 | AILS: Task Aggregate 0.827; MIA 0.847 | Final 0.487 → 0.706; không phải controlled architecture gain. [Paper](https://aclanthology.org/2025.semeval-1.329/) |
| Chuyển model size | 7B AILS final 0.706 | 1B AILS final 0.688 | Không dùng để suy luận scaling khi checkpoint/data điều kiện khác. [Paper](https://aclanthology.org/2025.semeval-1.329/) |
| Chunking và sampling | Forget toàn bộ một lượt là baseline cần so | Sequential chunks + cyclic retain là thiết kế của winner | Paper có nhiều cấu hình; giữ tỉ lệ và số update khi tự ablate. [Paper](https://aclanthology.org/2025.semeval-1.184/) |

### Điểm đáng học

Bài này học cách nhìn Pareto trade-off, không phải công thức “negative CE là quên”. Dừng sớm khi retain/general knowledge tụt; đọc lỗi ở forget và retain tách biệt. Trong Olympic không có checkpoint cần repair/unlearn thì không nên dành 5 giờ triển khai cả pipeline này; cơ chế batching, L2/KL preservation và merging vẫn đáng hiểu.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Đo trước khi sửa</h4><div class="stage-flow">original checkpoint → forget/retain/MIA scores</div><p>Đảm bảo model thực sự biết nội dung cần quên.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Gradient baseline</h4><div class="stage-flow">retain CE − λ forget CE</div><p>Kiểm tra collapse và tác động ngoài forget set.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Chunked adaptation</h4><div class="stage-flow">forget partitions + cyclic retain → PEFT</div><p>Giữ update budget để so lịch train.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Complementary merge</h4><div class="stage-flow">under-forget + over-forget → merge</div><p>Chỉ merge khi hai trajectory cho lỗi bổ sung.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Forget tốt, retain rơi mạnh | Giảm learning rate/λ; tăng retain ratio; dừng sớm | Đừng tối ưu riêng regurgitation. |
| MIA tốt nhưng vẫn trả lời đúng forget facts | Bổ sung QA probes và semantic checks | MIA không chứng nhận xóa tri thức. |
| Merge tăng dev nhưng bất ổn | So nhiều seed và layer/vector choices | Hai model phải cùng initialization/schema. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 4 — block cơ chế để học

Generator minh họa chunking và retain cycling; loss gradient-difference là baseline giáo dục, không đại diện đầy đủ loss winner.

```python
def sequential_forget_mix(forget_rows, retain_rows, chunk_size, ratio=4):
    # Deterministic illustration of chunking and cyclic retain sampling.
    # Shuffle with a recorded seed BEFORE calling this helper.
    cursor = 0
    for start in range(0, len(forget_rows), chunk_size):
        chunk = forget_rows[start:start + chunk_size]
        count = ratio * len(chunk)
        retain = [retain_rows[(cursor+i) % len(retain_rows)]
                  for i in range(count)]
        cursor = (cursor + count) % len(retain_rows)
        yield chunk, retain

def gradient_difference_loss(forget_ce, retain_ce, strength=0.1):
    return retain_ce - strength * forget_ce

# This loss is an educational baseline, not the winner's full objective.
# Select checkpoints with forget, retain, MIA AND general-knowledge metrics.
```

## Task 5. Subject indexing — nhãn lớn cần retrieval và fusion có cấu trúc {#task-5}

**Input/output:** Bibliographic title/description tiếng Anh/Đức → top-k GND subject IDs trong vocabulary lớn.

**Ví dụ:** Một record về machine translation có thể đồng thời mang nhiều subject; các alias Anh/Đức phải về cùng GND ID.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Quantitative / all-subjects / overall recall@k | Annif: 0.63 (overview làm tròn) | DUTIR831: 0.60 (overview làm tròn) | Trung bình R@k với k=5,10,…,50 ↑ |

**Đọc ranking cho đúng:** tib-core là bảng khác: RUC Team #1, Annif #2. Qualitative evaluation cũng khác: DNB-AI #1, Annif #4. Không gọi một đội thắng mọi tiêu chí. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.328/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**Annif.** Dịch metadata và vocabulary thành hai nhánh monolingual; tạo synthetic records rồi kết hợp Bonsai/Omikuji, MLLM và XTransformer. Ensemble tối ưu weights, sau đó ghép dự đoán hai ngôn ngữ về subject IDs chung. Đây là ví dụ baseline XMTC truyền thống vẫn cạnh tranh với hệ thống dùng LLM nhiều hơn. [System paper](https://aclanthology.org/2025.semeval-1.315/)

**DUTIR831.** Ba stage: tổng hợp/lọc dữ liệu, train LLM học taxonomy và preference của TIBKAT, rồi hoàn tất subject terms bằng multi-sampling, retrieval và reranking. Pipeline tập trung vào coverage của label vocabulary trước khi chọn top-k; tránh nhầm một tên subject tự sinh với ID được evaluator chấp nhận. [System paper](https://aclanthology.org/2025.semeval-1.52/)

<figure><img alt="Figure 1: dịch metadata và tổng hợp dữ liệu cho Annif. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-05.png"/><figcaption>Figure 1: dịch metadata và tổng hợp dữ liệu cho Annif. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.315.pdf#page=2">Mở PDF gốc · trang 2</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| Đổi evaluation slice | All-subjects: Annif #1, DUTIR831 #2 | tib-core: RUC #1, Annif #2 | Cho thấy ranking phụ thuộc candidate vocabulary. [Paper](https://aclanthology.org/2025.semeval-1.328/) |
| Annif: qualitative versus quantitative | All-subjects quantitative #1 | Qualitative #4 | Scorer dựa gold và đánh giá chuyên gia đo các mặt khác nhau. [Paper](https://aclanthology.org/2025.semeval-1.315/) |
| Annif config English BM ensemble | MLLM weight 0.1623 | Bonsai weight 0.8377 | Đọc projects.toml: thành phần truyền thống giữ trọng số lớn; không phải một ablation gain. [Paper](https://aclanthology.org/2025.semeval-1.315/) |

### Điểm đáng học

Đầu ra là một ranked set nên đo Recall@k/candidate coverage trước khi train một classifier dày cho mọi nhãn. Các score từ hai mô hình không tự cùng scale; phải normalize hoặc dùng rank fusion. Không dùng top-k gold ở test làm candidate universe.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Lexical retrieval</h4><div class="stage-flow">TF-IDF title/description → subject neighbors</div><p>Một baseline nhanh để phát hiện sai mapping ID.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Trainable bi-encoder</h4><div class="stage-flow">record encoder × label encoder</div><p>Sample negatives và theo dõi rare labels.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Rerank candidates</h4><div class="stage-flow">top-N IDs → cross-encoder / candidate head</div><p>Coverage là ceiling của reranker.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Bilingual fusion</h4><div class="stage-flow">German + English branches → calibrated union</div><p>Chỉ thêm synthetic records sau khi kiểm tra label noise.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Gold không có trong top-N | Tăng coverage/cải thiện label descriptions | Không chỉ thêm depth vào reranker. |
| Mô hình sinh label ngoài taxonomy | Constrain bằng IDs/candidate list | Giữ bảng alias–ID nhất quán. |
| Fusion kém single | Calibrate weights, kiểm tra missing branch | So precision ở k nhỏ với recall ở k lớn. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 5 — block cơ chế để học

Weighted subject fusion tự viết, chỉ hợp khi scores đã được hiệu chỉnh. Annif có cấu hình và backend đầy đủ trong repo gốc.

```python
def fuse_subject_scores(score_lists, weights, top_k=50):
    # Each list contains (subject_id, comparable_score) pairs.
    # Normalize/calibrate scores on validation before weighted fusion.
    total = sum(weights)
    scores = defaultdict(float)
    for candidates, weight in zip(score_lists, weights):
        for subject_id, score in candidates:
            scores[subject_id] += weight / total * score
    return sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:top_k]

# Keep GND identifiers, not surface strings: bilingual names can be aliases.
# Evaluate the full vocabulary and tib-core separately.
# For a missing language branch, recalibrate rather than insert arbitrary 0s.
```

## Task 6. PromiseEval — augmentation có thể đổi cả nhãn {#task-6}

**Input/output:** Đoạn ESG → promise, evidence, clarity và verification timing; mỗi ngôn ngữ/split có label schema cần đọc riêng.

**Ví dụ:** “Chúng tôi hướng tới giảm phát thải” là lời hứa; một con số đã đạt không tự chứng minh lời hứa tương lai đã hoàn thành.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| English / overall score recalculated in overview | CSCU: 0.678 | Oath: 0.661 | Overall ↑ qua bốn subtasks |

**Đọc ranking cho đúng:** Baseline official đạt 0.677, gần như winner. CYUT 0.649 theo bảng tổng hợp; không dùng tuyên bố #1 public English của system paper để thay thứ hạng recalculated. Đây là leaderboard các đội, không phải baseline bị loại khỏi so sánh chất lượng. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.321/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**CSCU.** So zero-shot/six-shot GPT-4o, SVM trên multilingual E5 embeddings và DistilBERT fine-tune; thêm paraphrase hoặc synthetic augmentation. Six-shot tốt nhất chung, SVM là đối chiếu rẻ. Họ chạy nhiều lần và đọc tay augmentation để thấy label-preserving instructions vẫn tạo nhiễu. [System paper](https://aclanthology.org/2025.semeval-1.252/)

**Oath Breakers.** DeBERTa-based classification với augmentation hướng lớp, contrastive representation và tuning riêng các subtask. Cần tách các bảng experiment nội bộ với bảng official cuối bài; một gain clarity trong thử nghiệm không đồng nghĩa điểm official tăng tương ứng. [System paper](https://aclanthology.org/2025.semeval-1.225/)

<figure><img alt="Table 1: ablation augmentation, mô hình và độ lệch chuẩn. PDF trang 4; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-06.png"/><figcaption>Table 1: ablation augmentation, mô hình và độ lệch chuẩn. PDF trang 4; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.252.pdf#page=4">Mở PDF gốc · trang 4</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| CSCU: SVM, promise identification | Score 0.6949 | Synthetic augmentation 0.7216 | Table 1, trung bình nhiều run; khác overall official. [Paper](https://aclanthology.org/2025.semeval-1.252/) |
| CSCU: DistilBERT, promise identification | 0.6752 | Paraphrase 0.6646 | Augmentation có trường hợp làm giảm. [Paper](https://aclanthology.org/2025.semeval-1.252/) |
| CSCU: audit paraphrase labels | 400 mẫu dự kiến giữ nhãn | 14/400 bị đổi nhãn | Observation kiểm tra tay, không phải model metric. [Paper](https://aclanthology.org/2025.semeval-1.252/) |

### Điểm đáng học

Nếu dữ liệu chỉ vài nghìn câu, một SVM/TF-IDF hoặc embedding baseline đáng chạy trước SSL lớn. Augmentation phải giữ đúng promise/evidence/timing; thêm hoặc bỏ một từ tương lai có thể đổi target. Chia dữ liệu theo report/company để tránh các đoạn gần trùng xuyên split; missing labels phải được mask thay vì gán đại một class.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Lexical classifier</h4><div class="stage-flow">TF-IDF → SVM/LR, từng subtask</div><p>Đo bốn score riêng; baseline có thể rất sát top.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Shared BiLSTM</h4><div class="stage-flow">embedding → BiLSTM → 4 heads</div><p>Chia sẻ representation nhưng giữ label mapping riêng.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Targeted augmentation</h4><div class="stage-flow">minority errors → verified paraphrases</div><p>Audit một mẫu trước khi tăng số synthetic.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Consistency + ensemble</h4><div class="stage-flow">paired edits / 2 seeds → calibrated fusion</div><p>Chỉ thêm khi gain vượt seed/API variation.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Overall không tăng dù promise tốt | Đọc clarity/timing và label imbalance | Không chỉ nhìn một binary F1. |
| Paraphrase làm điểm giảm | Đọc tay các trường hợp đổi modality/time | Giảm noise trước khi tăng model. |
| Baseline ngang winner | Giữ baseline và chạy nhiều seed | Không gọi chênh 0.001 là tiến bộ chắc chắn. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 6 — block cơ chế để học

Shared heads minh họa multi-task và mask missing targets; class_counts là ví dụ cần đối chiếu schema từng task.

```python
class PromiseHeads(nn.Module):
    def __init__(self, feature_dim, class_counts=(2, 2, 3, 3)):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Linear(feature_dim, count) for count in class_counts
        ])

    def forward(self, features):
        return [head(features) for head in self.heads]

def masked_multitask_ce(logit_list, labels):
    # labels: [B,4], -100 means an unavailable target.
    losses = []
    for task_id, logits in enumerate(logit_list):
        observed = labels[:, task_id] != -100
        if observed.any():
            losses.append(F.cross_entropy(
                logits[observed], labels[observed, task_id]))
    return torch.stack(losses).mean()

# Verify class counts and label mapping against each language's data.
# Missing clarity labels must not silently become a real class.
```

## Task 7. Claim retrieval — phải biết ceiling của top-k trước rerank {#task-7}

**Input/output:** Social-media post → top-10 fact-checked claim IDs; monolingual hoặc crosslingual, chấm success@10.

**Ví dụ:** Bài đăng tiếng Việt và fact-check tiếng Anh có thể nói cùng sự kiện nhưng dùng từ hoàn toàn khác.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Official average success@10 | PINGAN AI: mono 0.9601; cross 0.85875 | PALI: mono 0.9472; cross 0.82675 | S@10 ↑ |

**Đọc ranking cho đúng:** Overview không có system-paper citation cho hai đội đầu trong bảng này. Không bịa kiến trúc của họ: phân tích kỹ thuật dưới đây dùng TIFIN India (#3 mono) và RACAI (#4 mono/#3 cross), là các hệ thống mạnh có paper công khai. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.323/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**TIFIN India — đội có paper đối chiếu.** Dịch posts sang English, fine-tune Stella embedding bằng hard negatives, retrieve candidates rồi LLM rerank và RRF. Paper thử nhiều reranker có sẵn: reranker không hợp domain có thể làm giảm mạnh success@10. Dịch và finetune góp phần lớn hơn việc ráp thêm một reranker mặc định. [System paper](https://aclanthology.org/2025.semeval-1.299/)

**RACAI — đội có paper đối chiếu.** bge-multilingual-gemma2 embedding; so prompt engineering, soft prompt, QLoRA và LoRA; dùng Matryoshka objective ở nhiều chiều embedding. In-batch negatives cần loại duplicate post/fact. LoRA rank nhỏ cạnh tranh rank lớn trên dev, phù hợp bài học giữ capacity và batch semantics có kiểm soát. [System paper](https://aclanthology.org/2025.semeval-1.77/)

<figure><img alt="Figure 1: soft prompt cho query encoder. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-07.png"/><figcaption>Figure 1: soft prompt cho query encoder. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.77.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| TIFIN mono test pipeline | Stella 0.8159 | + prompt 0.8305; + translated posts 0.8837 | Table 5, các cấu hình pipeline; không cộng gain sang crosslingual. [Paper](https://aclanthology.org/2025.semeval-1.299/) |
| TIFIN tiếp tục nâng | Finetuned + translated posts 0.9217 | + reranking + RRF 0.938 | Reported mono test configurations. [Paper](https://aclanthology.org/2025.semeval-1.299/) |
| RACAI dev mono / cross | Base 0.85 / 0.71 | LoRA r16: 0.955 / 0.927; r64: 0.958 / 0.927 | Tăng rank không giúp cross dev trong bảng này. [Paper](https://aclanthology.org/2025.semeval-1.77/) |

### Điểm đáng học

Một reranker không thể sửa gold đã rơi khỏi candidate union. Đo S@100 hoặc recall@N, phân lỗi retrieval/rerank và kiểm tra positives trùng trong batch trước. RRF tránh ghép trực tiếp cosine với BM25 ở scale khác nhau; tuy vậy union nhiều query nhiễu vẫn có thể kém query gốc.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>BM25 / TF-IDF</h4><div class="stage-flow">query → lexical top-10</div><p>Chạy nhanh, đo exact/near-duplicate leakage.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Bi-encoder</h4><div class="stage-flow">shared encoder → normalized dot product</div><p>Train contrastive với positive pairs đúng.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Hard negatives</h4><div class="stage-flow">mine confusable claims → contrastive retrain</div><p>Không mine lại false negatives chưa gán nhãn.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Query fusion + rerank</h4><div class="stage-flow">lexical + dense + rewritten queries → RRF → rerank</div><p>Chỉ rerank sau khi candidate recall đủ cao.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Gold ngoài top-N | Sửa retriever/translation/negative sampling | Reranker chưa phải nút thắt. |
| Reranker làm S@10 giảm | So domain, language và candidate distributions | Đừng mặc định pretrained reranker luôn tốt hơn cosine. |
| LoRA r64 không hơn r16 | Giữ rank nhỏ và tăng batch hợp lệ | So cùng updates, negatives và seed. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 7 — block cơ chế để học

RRF là cơ chế dùng rộng rãi, minh họa cách ghép rankings; không gán block này cho hai đội không có system paper.

```python
def reciprocal_rank_fusion(rankings, smoothing=60, top_k=10):
    scores = defaultdict(float)
    for ranked_ids in rankings:
        seen = set()
        for rank, document_id in enumerate(ranked_ids, start=1):
            if document_id in seen:
                continue
            seen.add(document_id)
            scores[document_id] += 1.0 / (smoothing + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], str(doc)))[:top_k]

# RRF combines ranks, so BM25 and cosine need no shared score scale.
# Before reranking, measure whether gold appears in the candidate union.
# For contrastive training, avoid duplicate positives as false negatives.
```

## Task 8. Tabular QA — schema tốt và thực thi đúng hơn đoán đáp án {#task-8}

**Input/output:** Câu hỏi + bảng → boolean, number, category hoặc list đúng type; DataBench và DataBench Lite là hai subtask.

**Ví dụ:** “Giá vé nhỏ nhất?” cần min trên đúng cột; “những hành khách dưới 30 tuổi” cần lọc và trả list tên đúng kiểu.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| DataBench / official overall systems | TeleAI: 95.02 | AILS-NTUA proprietary: 89.85 | Accuracy (%) ↑ |

**Đọc ranking cho đúng:** Overview có phân nhóm open/proprietary/small-open; AILS thắng nhóm proprietary, không phải toàn bảng. TeleAI paper Table 3 báo 93.87 cho một cấu hình majority-voting, khác official winner 95.02. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.324/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**TeleAI / TableReasoner.** Tóm bảng thành schema có global statistics và example values; schema linking, phân tích/refine query, sinh chương trình rồi thực thi để trả lời. Lỗi code/quan sát được đưa về vòng iterative thinking. Kết hợp SFT và voting, nhưng schema là một trong các module có ablation tác động lớn. [System paper](https://aclanthology.org/2025.semeval-1.240/)

**AILS-NTUA.** Language-to-code prompting: model sinh logic thao tác bảng, Main Module thực thi rồi Error-Fixing Module dùng feedback để sửa. Họ so prompt bỏ thành phần, nhiều backbone và số lỗi sửa được; model tốt ở generation không bảo đảm đúng type/list handling ở output. [System paper](https://aclanthology.org/2025.semeval-1.188/)

<figure><img alt="Figure 1: TableReasoner, schema linking và thực thi chương trình. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-08.png"/><figcaption>Figure 1: TableReasoner, schema linking và thực thi chương trình. PDF trang 3; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.240.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| TableReasoner: bỏ table schema | 89.85 test accuracy | 84.48 | Table 2: giảm 5.37 điểm trong cấu hình ablation này. [Paper](https://aclanthology.org/2025.semeval-1.240/) |
| TeleAI: cấu hình bổ sung | 90.61 | + fine-tuning 92.53; + majority-voting k=5 93.87 | Table 3, không thay số official 95.02. [Paper](https://aclanthology.org/2025.semeval-1.240/) |
| AILS: error repair, Claude 3.5 Sonnet | Main Module 83.52 | Full system 85.63; sửa 11/16 lỗi | Paper Table 3; khác final proprietary submission. [Paper](https://aclanthology.org/2025.semeval-1.188/) |

### Điểm đáng học

Chia lỗi thành query hiểu sai, schema/cột sai, runtime error và answer serialization. Thêm model lớn trước khi kiểm tra “false” bị ép thành True hoặc list sai format rất lãng phí. Nếu không được dùng pretrained, nên chọn subproblem restricted SQL/schema linking và train parser nhỏ; pipeline API top solution không tự trở thành baseline scratch 5 giờ.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Typed oracle tests</h4><div class="stage-flow">schema + vài câu rule-based → đáp án</div><p>Test boolean, NaN, list, empty selection và duplicate rows.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Schema linking</h4><div class="stage-flow">query + column descriptions → column scores</div><p>Đo recall cột liên quan.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Executable parser</h4><div class="stage-flow">question → constrained SQL/program → execute</div><p>Tách accuracy parser với execution correctness.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Feedback repair / vote</h4><div class="stage-flow">runtime observations → bounded retry</div><p>Đặt giới hạn số vòng và lưu execution traces.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Code chạy nhưng answer sai | Đọc cột, filter, aggregation và type | Runtime success không phải semantic correctness. |
| Bảng dài vượt context | Schema + column retrieval trước | Không nhét toàn bộ bảng vào prompt. |
| Retry tốn nhiều mà không tăng điểm | Phân loại semantic vs runtime errors | Chỉ repair khi feedback chứa thông tin mới. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 8 — block cơ chế để học

Block tập trung vào output contract. Không có eval/exec code do LLM sinh trong ví dụ này; engine thực thi là module riêng.

```python
def typed_table_answer(value, answer_type):
    if answer_type == "boolean":
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        text = str(value).strip().lower()
        if text not in {"true", "false"}:
            raise ValueError("Expected an explicit boolean")
        return text == "true"
    if answer_type == "number":
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("Non-finite answer")
        return number
    if answer_type == "category":
        return str(value)
    if answer_type.startswith("list["):
        subtype = answer_type[5:-1]
        return [typed_table_answer(item, subtype) for item in value]
    raise ValueError(answer_type)

# Preserve order and duplicates unless the official evaluator says otherwise.
# In particular: bool("false") is True, so do not cast booleans blindly.
```

## Task 9. Food hazards — long tail, hierarchy và ensemble bổ sung {#task-9}

**Input/output:** Food incident text → hazard/product categories ở ST1, fine hazard/product labels ở ST2.

**Ví dụ:** “Phô mai bị thu hồi do Salmonella” cần phân biệt tên sản phẩm cụ thể với product category và hazard category.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| Subtask 1 / official score | Anastasia: 0.8223 | MyMy: 0.8112 | Official combined score ↑ |

**Đọc ranking cho đúng:** ST2 winner là SRCB 0.5473; MyMy #2 0.5278. Không lấy winner ST1 thay cho ST2. Coarse/fine và các nhánh hazard/product có metric riêng. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.325/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**Anastasia.** Kết hợp metadata với title/text; thử nhiều độ dài và augmentation light/heavy; fine-tune DeBERTa-v3-large/RoBERTa-large theo single-task và multi-task rồi weighted voting. Weights chọn trên validation, nên phải đọc split và augmentation cùng lúc; gain của cả ensemble không quy về một layer đơn lẻ. [System paper](https://aclanthology.org/2025.semeval-1.20/)

**MyMy.** Tăng dữ liệu tri thức bằng Gemini và các nguồn food-domain, fine-tune PubMedBERT/ModernBERT rồi ensemble các nhánh bổ sung. PubMedBERT đơn đã mạnh, còn thêm model không luôn tăng từng head. Kết quả đồng thời coarse/fine cho phép đọc xem synthetic data giúp lớp hiếm hay chỉ lớp phổ biến. [System paper](https://aclanthology.org/2025.semeval-1.112/)

<figure><img alt="Figure 1: weighted voting cho các encoder food hazard. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-09.png"/><figcaption>Figure 1: weighted voting cho các encoder food hazard. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.20.pdf#page=2">Mở PDF gốc · trang 2</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| MyMy ST1: PubMedBERT → ensemble | 0.7931 | 0.8112 | Paper Table 3, cùng reported test comparison. [Paper](https://aclanthology.org/2025.semeval-1.112/) |
| MyMy ST2: PubMedBERT → ensemble | 0.5204 | 0.5278 | Gain nhỏ hơn ST1; không cộng gain giữa subtasks. [Paper](https://aclanthology.org/2025.semeval-1.112/) |
| MyMy ST1: ModernBERT single | 0.7737 | Thấp hơn PubMedBERT 0.7931 | Model mới hơn không mặc định hợp domain hơn. [Paper](https://aclanthology.org/2025.semeval-1.112/) |

### Điểm đáng học

Với long tail, theo dõi macro metrics theo support buckets và kiểm tra fine label có xuất hiện trong train hay không. Augmentation phải được split/group trước khi sinh để tránh paraphrases gần trùng sang validation. Hierarchy giúp consistency nhưng hard mask theo coarse sai có thể xóa mọi cơ hội sửa fine label.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>TF-IDF + linear</h4><div class="stage-flow">incident → coarse hazard/product</div><p>Một baseline nhanh cho imbalance và noise.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Shared BiLSTM</h4><div class="stage-flow">text → encoder → 4 heads</div><p>Tách loss theo head, mask missing labels.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Hierarchy / reweight</h4><div class="stage-flow">fine logits + soft parent prior</div><p>Ablate từng cơ chế; không bật cùng focal, weights, oversampling.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Targeted data + fusion</h4><div class="stage-flow">rare-class augmentation + complementary seeds</div><p>Chọn weights trên validation sạch.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Micro tốt, macro kém | Đọc rare classes và support buckets | Kiểm tra class mapping, không chỉ tăng epochs. |
| Augmentation tăng dev bất thường | Kiểm tra near-duplicates xuyên split | Group trước khi augmentation. |
| Hierarchy kéo điểm xuống | Giảm soft-prior strength / bỏ hard mask | Đọc coarse errors lan sang fine. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 9 — block cơ chế để học

Soft hierarchy head là ablation đề xuất, không phải kiến trúc weighted-voting của winner.

```python
class HierarchicalFoodHead(nn.Module):
    def __init__(self, dim, n_categories, n_fine_labels):
        super().__init__()
        self.coarse = nn.Linear(dim, n_categories)
        self.fine = nn.Linear(dim, n_fine_labels)

    def forward(self, features, fine_to_coarse, strength=0.25):
        coarse = self.coarse(features)
        fine = self.fine(features)
        parent_prior = coarse.log_softmax(-1)[:, fine_to_coarse]
        return coarse, fine + strength * parent_prior

# Soft hierarchy is a proposed ablation, not Anastasia's architecture.
# Train coarse/fine CE on observed labels; tune strength on validation.
# Hard masking can make a wrong parent prediction impossible to recover.
```

## Task 10. Narratives — entity-centered context tốt hơn toàn bài dài {#task-10}

**Input/output:** News article + entity → role labels (ST1); ST2 là narrative classification, ST3 là narrative extraction.

**Ví dụ:** Cùng một entity có thể được mô tả như protagonist trong bài này và antagonist trong bài khác; entity name đơn lẻ không đủ.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| ST1 / English / official exact match ratio | DUTIR: 0.413 | PATeam: 0.383 | EMR ↑ |

**Đọc ranking cho đúng:** DUTIR paper dùng phần trăm: 41.28 và 38.30. Overview làm tròn thành .413/.383. Các ngôn ngữ khác có winner khác; ST2/ST3 không cùng target. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.331/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**DUTIR.** Dịch đa ngôn ngữ sang English để tăng data, augmentation tập trung rare entity roles, QLoRA nhiều LLM và ensemble correction bằng GLM-4-Plus. Thử bỏ translation, augmentation và correction để biết mỗi nhánh đóng góp gì. Entity được đánh dấu rõ trong context, giữ đúng trường hợp một bài có nhiều entity. [System paper](https://aclanthology.org/2025.semeval-1.25/)

**PATeam.** Hai stage: semantic segmentation lấy đoạn liên quan đến target entity/narrative rồi fine-tune Phi-4/Qwen2.5 để sinh nhãn. Train trên full article kém hơn dữ liệu được xử lý. Họ thử language grouping và model theo ngôn ngữ; không có một model thống trị mọi ngôn ngữ. [System paper](https://aclanthology.org/2025.semeval-1.276/)

<figure><img alt="Figure 1: dịch/augmentation, fine-tuning và ensemble correction. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-10.png"/><figcaption>Figure 1: dịch/augmentation, fine-tuning và ensemble correction. PDF trang 2; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.25.pdf#page=2">Mở PDF gốc · trang 2</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| DUTIR English: translation ablation | Full EM 41.28 | w/o translation 38.30 | Table 3; cùng experiment setup. [Paper](https://aclanthology.org/2025.semeval-1.25/) |
| DUTIR English: ensemble correction | Full 41.28 | w/o correction 37.87 | Lớn hơn gain augmentation trong bảng này. [Paper](https://aclanthology.org/2025.semeval-1.25/) |
| DUTIR English: data augmentation | Full 41.28 | w/o augmentation 40.43 | Đừng gán toàn gain cho synthetic data. [Paper](https://aclanthology.org/2025.semeval-1.25/) |

### Điểm đáng học

Task này nối trực tiếp entity spans với document classification. Bước lựa chọn context cần đo recall: nếu bỏ mất câu nói về target thì LLM phía sau không cứu được. Multi-label exact match rất khắt khe; một nhãn thừa cũng làm cả instance sai, nên phải theo dõi cardinality và micro-F1 bên cạnh EMR.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Entity window</h4><div class="stage-flow">vài câu quanh entity → classifier</div><p>Kiểm tra entity offset trước và sau BPE.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Target-aware BiLSTM</h4><div class="stage-flow">entity pooled vector + context → roles</div><p>Dùng BCE cho multi-label, không ép softmax một nhãn.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Context retrieval</h4><div class="stage-flow">entity query → relevant paragraphs → cross-attention</div><p>Đo evidence recall và truncation rate.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Hierarchy + cross-lingual</h4><div class="stage-flow">coarse/fine roles + translation/multilingual train</div><p>Giữ evaluation tách theo language và target entity.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Model đoán theo tên entity | Entity-disjoint split; anonymization ablation | Kiểm tra shortcuts tên/ngôn ngữ. |
| Bài dài làm điểm giảm | Đổi sang entity-centered windows | Đo evidence coverage, không chỉ length. |
| micro-F1 tăng, EMR giảm | Tune thresholds/cardinality trên validation | Đọc false-positive labels. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 10 — block cơ chế để học

Entity-role head tự viết nhận token features và entity mask; không tái lập instruction-tuned LLM của hai đội.

```python
class EntityRoleHead(nn.Module):
    def __init__(self, dim, role_count):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, role_count))

    def forward(self, token_features, valid_mask, entity_mask):
        # [B,L,D], [B,L], [B,L]; entity_mask is non-empty.
        entity = (token_features * entity_mask[..., None]).sum(1)
        entity = entity / entity_mask.sum(1, keepdim=True).clamp_min(1)
        context = (token_features * valid_mask[..., None]).sum(1)
        context = context / valid_mask.sum(1, keepdim=True).clamp_min(1)
        return self.head(torch.cat([entity, context, entity*context], -1))

# Multi-label roles -> BCEWithLogitsLoss, not one-label argmax.
# Build entity masks AFTER tokenization and retain article/entity IDs.
```

## Task 11. Emotion — multi-label, intensity và ensemble không cùng head {#task-11}

**Input/output:** Text → nhiều emotion labels ở Track A/C; emotion intensity ở Track B, nhiều ngôn ngữ low-resource.

**Ví dụ:** Một câu có thể vừa joy vừa surprise; cường độ của chúng là số liên tục, không phải chọn một cảm xúc duy nhất.

| Evaluation slice | Winner / đồng dẫn đầu | Runner-up / đối chiếu | Metric |
| --- | --- | --- | --- |
| English / Track B emotion intensity | PAI: 0.840 | NYCU-NLP: 0.837 | Average Pearson r ↑ |

**Đọc ranking cho đúng:** Theo overview Table 3 (làm tròn). Với Track A, NYCU báo English macro-F1 0.8225, là metric khác; không ghép thành một bảng accuracy chung. Nguồn: [official overview](https://aclanthology.org/2025.semeval-1.327/) (bảng được nêu ở phần experiment khi cần).

### Hai solution nên đọc

**PAI.** Nhiều LLM được prompt/fine-tune tạo predictions; thử neural network, XGBoost, LightGBM, regression và voting để fusion. Dev English/PTBR cho thấy voting không phải lúc nào cũng thắng mọi head, nhưng thường hữu ích. Nhấn mạnh tính chủ quan của nhãn và sự khác biệt tiêu chí giữa language datasets. [System paper](https://aclanthology.org/2025.semeval-1.150/)

**NYCU-NLP.** Fine-tune Gemma-2 27B, Mistral-small-3 22B, Phi-4 14B rồi ensemble. Cho cả binary emotion presence và continuous intensity. Họ báo một ví dụ rất đáng nhớ: ensemble kém best single trên dev nhưng tăng official evaluation — quyết định phải xem variance và cách chọn model, không suy từ một bảng dev nhỏ. [System paper](https://aclanthology.org/2025.semeval-1.149/)

<figure><img alt="Tables 1–2: so sánh single model và fusion trên dev. PDF trang 4; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh." src="../../research/semeval2025/figures/task-11.png"/><figcaption>Tables 1–2: so sánh single model và fusion trên dev. PDF trang 4; đây là hình/bảng cắt từ paper, không phải sơ đồ tự sinh. <a href="https://aclanthology.org/2025.semeval-1.150.pdf#page=4">Mở PDF gốc · trang 4</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

### Experiments đã báo cáo — có cả thử nghiệm không thành công

| Experiment / điều kiện | Baseline / trước | Biến thể / sau | Giới hạn diễn giải & nguồn |
| --- | --- | --- | --- |
| NYCU Track A English dev | Mistral macro-F1 0.8546 | Ensemble 0.8473 | Ensemble thất bại trên dev. [Paper](https://aclanthology.org/2025.semeval-1.149/) |
| NYCU Track A English evaluation | Mistral macro-F1 0.8134 | Ensemble 0.8225 | Khác split với dòng trên; không xem là controlled dev gain. [Paper](https://aclanthology.org/2025.semeval-1.149/) |
| PAI Track B dev English | Best listed single 0.812 | Voting 0.835; XGBoost 0.826 | Dev Pearson; không thay số official English 0.840. [Paper](https://aclanthology.org/2025.semeval-1.150/) |

### Điểm đáng học

Nhớ tách sigmoid/BCE cho presence và regression cho intensity. Nếu chỉ có vài nghìn câu, thử threshold theo nhãn, calibration và 2 seeds trước khi bỏ pipeline đang ổn để pretrain lớn. Với cross-lingual transfer cần giữ nguyên schema cảm xúc và báo per-language macro metrics, không để ngôn ngữ lớn lấn điểm ngôn ngữ nhỏ.

### Kiến trúc nâng từng bước — kế hoạch tự thử

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Lexical multi-label</h4><div class="stage-flow">TF-IDF → independent LR heads</div><p>Majority/zero-label baseline và per-class support.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>BiLSTM + attention</h4><div class="stage-flow">scratch embeddings → BiLSTM → sigmoid / VA head</div><p>Presence và intensity dùng loss khác nhau.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Label calibration</h4><div class="stage-flow">per-label thresholds / bounded regression</div><p>Tune trên held-out labels đủ support.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Complementary ensemble</h4><div class="stage-flow">BiLSTM + small Transformer / 2 seeds</div><p>Đo tương quan lỗi trước khi thêm model thứ ba.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát validation / audit | Thử tiếp | Kiểm tra trước |
| --- | --- | --- |
| Luôn dự đoán nhãn phổ biến | Class-wise PR/F1, thresholds, balancing | Không chỉ nhìn accuracy trên multi-label. |
| Dev ensemble kém single | So variance, calibration và lỗi bổ sung | Không chọn weights trực tiếp trên test. |
| Intensity loss giảm, Pearson không tăng | Chọn checkpoint theo metric đúng | Đọc ranking, scale và saturation theo từng emotion. |

<div class="decision-note"><strong>Điều kiện giữ nâng cấp:</strong> cùng split, scorer và compute budget; gain đủ lớn so với biến thiên seed/run. Nếu mapping, coverage hoặc metric sai thì sửa trước. Đây là chẩn đoán đề xuất, không phải kết luận nhân quả từ paper.</div>

### Cell 11 — block cơ chế để học

Threshold sweep chỉ dành cho multi-label presence. Track B cần regression/correlation; không áp threshold này cho intensity.

```python
def tune_multilabel_thresholds(probabilities, targets):
    # Validation only: [N,C] probabilities and binary gold labels.
    thresholds = np.full(probabilities.shape[1], 0.5)
    for label in range(probabilities.shape[1]):
        best_score = -1.0
        for threshold in np.linspace(0.1, 0.9, 17):
            prediction = probabilities[:, label] >= threshold
            truth = targets[:, label].astype(bool)
            tp = np.logical_and(prediction, truth).sum()
            fp = np.logical_and(prediction, ~truth).sum()
            fn = np.logical_and(~prediction, truth).sum()
            score = 2 * tp / max(2 * tp + fp + fn, 1)
            if score > best_score:
                best_score = score
                thresholds[label] = threshold
    return thresholds

# Report threshold selection on a held-out fold, especially for rare emotions.
# Emotion intensity (Track B) needs regression, not these binary thresholds.
```

## Review code gốc — đã đọc module nào? {#code-audit}

Đọc tĩnh các file công khai dưới đây; chưa chạy lại training hoặc API của các đội. Link được ghim commit đọc ngày 03/12/2026. Source manifest lưu commit và blob SHA để phân biệt code snapshot với paper.

| File / block | Đã quan sát trong code | Bài học chuyển sang bài của mình |
| --- | --- | --- |
| [xinyuem1/mira: models/multi_step_pipeline.py:5](https://github.com/xinyuem1/mira/blob/9f07275339745b3588a2317b8e3c730d39833cce/models/multi_step_pipeline.py#L5) | Các hàm cross_modal_refinement, latent_meaning_inference và relation_scoring là wrappers gọi inference engine. File rất ngắn, không đủ để coi repo là reproduction hoàn chỉnh; kiểm tra backend, imports, API và parsing trước khi chạy. | Tách caption refinement, latent meaning và scoring thành module; không gộp toàn bộ vào một similarity head. |
| [LSX-UniWue/Semeval-2025-Task-2: src/utils/entity_retrieval.py:24](https://github.com/LSX-UniWue/Semeval-2025-Task-2/blob/320cfb641da5e18871efc0c8f4533ced0d0a55db/src/utils/entity_retrieval.py#L24) | retrieve_entities chuẩn hóa tên và truy vấn SQL để lấy candidates. Đọc schema và language filtering trước decoder; một tên tiếng Anh có thể trỏ nhiều entity IDs. | Entity retrieval là module độc lập và cần recall@k riêng. |
| [NatLibFi/Annif-LLMs4Subjects: projects.toml:42](https://github.com/NatLibFi/Annif-LLMs4Subjects/blob/6112d8a131b066196803beb75952a71d0295c871/projects.toml#L42) | backend ensemble và sources cấu hình weighted fusion rõ ràng. Nhánh English BM đặt Bonsai 0.8377, MLLM 0.1623; BMX bổ sung XTransformer. | Đọc config cũng là đọc architecture: base models, weights, vocabulary và language routes. |
| [ccx06/TableReasoner: table_agent.py:82](https://github.com/ccx06/TableReasoner/blob/e953f724442f5b8554eb21c54ddd5b2414299747/table_agent.py#L82) | act_pipeline tổ chức schema/query/program steps; execute_qa ở dòng 195 và simple_voting ở dòng 305 là hai block cần đọc tiếp. Đây là pipeline thực thi có feedback, không chỉ answer bằng prose. | Tách schema linking, program generation, execution feedback và output typing để ablate từng lỗi. |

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

- **2025.semeval-1.20:** Anastasia at SemEval-2025 Task 9: Subtask 1, Ensemble Learning with Data Augmentation and Focal Loss for Food Risk Classification.. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.20/)
- **2025.semeval-1.25:** DUTIR at SemEval-2025 Task 10: A Large Language Model-based Approach for Entity Framing in Online News. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.25/)
- **2025.semeval-1.52:** DUTIR831 at SemEval-2025 Task 5: A Multi-Stage LLM Approach to GND Subject Assignment for TIBKAT Records. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.52/)
- **2025.semeval-1.77:** RACAI at SemEval-2025 Task 7: Efficient adaptation of Large Language Models for Multilingual and Crosslingual Fact-Checked Claim Retrieval. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.77/)
- **2025.semeval-1.79:** ZJUKLAB at SemEval-2025 Task 4: Unlearning via Model Merging.. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.79/)
- **2025.semeval-1.112:** MyMy at SemEval-2025 Task 9: A Robust Knowledge-Augmented Data Approach for Reliable Food Hazard Detection. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.112/)
- **2025.semeval-1.117:** SALT at SemEval-2025 Task 2: A SQL-based Approach for LLM-Free Entity-Aware-Translation. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.117/)
- **2025.semeval-1.131:** MSA at SemEval-2025 Task 3: High Quality Weak Labeling and LLM Ensemble Verification for Multilingual Hallucination Detection. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.131/)
- **2025.semeval-1.149:** NYCU-NLP at SemEval-2025 Task 11: Assembling Small Language Models for Multilabel Emotion Detection and Intensity Prediction. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.149/)
- **2025.semeval-1.150:** PAI at SemEval-2025 Task 11: A Large Language Model Ensemble Strategy for Text-Based Emotion Detection. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.150/)
- **2025.semeval-1.159:** dutir914 at SemEval-2025 Task 1: An integrated approach for Multimodal Idiomaticity Representations. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.159/)
- **2025.semeval-1.161:** PALI-NLP at SemEval 2025 Task 1: Multimodal Idiom Recognition and Alignment. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.161/)
- **2025.semeval-1.184:** AILS-NTUA at SemEval-2025 Task 4: Parameter-Efficient Unlearning for Large Language Models using Data Chunking. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.184/)
- **2025.semeval-1.188:** AILS-NTUA at SemEval-2025 Task 8: Language-to-Code prompting and Error Fixing for Tabular Question Answering. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.188/)
- **2025.semeval-1.225:** Oath Breakers at SemEval-2025 Task 06: PromiseEval. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.225/)
- **2025.semeval-1.240:** TeleAI at SemEval-2025 Task 8: Advancing Table Reasoning Framework with Large Language Models. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.240/)
- **2025.semeval-1.252:** CSCU at SemEval-2025 Task 6: Enhancing Promise Verification with Paraphrase and Synthesis Augmentation: Effects on Model Performance. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.252/)
- **2025.semeval-1.257:** UCSC at SemEval-2025 Task 3: Context, Models and Prompt Optimization for Automated Hallucination Detection in LLM Output. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.257/)
- **2025.semeval-1.268:** pingan-team at SemEval-2025 Task 2: LoRA-Augmented Qwen2.5 with Wikidata-Driven Entity Translation. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.268/)
- **2025.semeval-1.276:** PATeam at SemEval-2025 Task 10: Two-stage News Analytical Framework: Target-oriented Semantic Segmentation and Sequence Generation LLMs for Cross-Lingual Entity and Narrative Analysis. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.276/)
- **2025.semeval-1.299:** TIFIN India at SemEval-2025: Harnessing Translation to Overcome Multilingual IR Challenges in Fact-Checked Claim Retrieval. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.299/)
- **2025.semeval-1.315:** Annif at SemEval-2025 Task 5: Traditional XMTC augmented by LLMs. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.315/)
- **2025.semeval-1.321:** SemEval-2025 Task 6: Multinational, Multilingual, Multi-Industry Promise Verification. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.321/)
- **2025.semeval-1.322:** SemEval-2025 Task 3: Mu-SHROOM, the Multilingual Shared-task on Hallucinations and Related Observable Overgeneration Mistakes. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.322/)
- **2025.semeval-1.323:** SemEval-2025 Task 7: Multilingual and Crosslingual Fact-Checked Claim Retrieval. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.323/)
- **2025.semeval-1.324:** SemEval-2025 Task 8: Question Answering over Tabular Data. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.324/)
- **2025.semeval-1.325:** SemEval-2025 Task 9: The Food Hazard Detection Challenge. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.325/)
- **2025.semeval-1.326:** SemEval-2025 Task 2: Entity-Aware Machine Translation. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.326/)
- **2025.semeval-1.327:** SemEval-2025 Task 11: Bridging the Gap in Text-Based Emotion Detection. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.327/)
- **2025.semeval-1.328:** SemEval-2025 Task 5: LLMs4Subjects - LLM-based Automated Subject Tagging for a National Technical Library’s Open-Access Catalog. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.328/)
- **2025.semeval-1.329:** SemEval-2025 Task 4: Unlearning sensitive content from Large Language Models. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.329/)
- **2025.semeval-1.330:** SemEval-2025 Task 1: AdMIRe - Advancing Multimodal Idiomaticity Representation. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.330/)
- **2025.semeval-1.331:** SemEval 2025 Task 10: Multilingual Characterization and Extraction of Narratives from Online News. [ACL Anthology / PDF](https://aclanthology.org/2025.semeval-1.331/)

Các hình/bảng thuộc tác giả paper; mỗi crop ghi trang và giữ nguyên nội dung. File `research/semeval2025/figures.json` lưu tọa độ crop cùng SHA-256. Không dùng ảnh tạo sinh để thay diagram hoặc số liệu khoa học.
