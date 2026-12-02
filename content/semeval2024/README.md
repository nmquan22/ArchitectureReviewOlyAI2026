# SemEval 2024 — từ winner solution tới quyết định thực nghiệm

**10 task · 20 system papers · 13 hình gốc · code từng block · chiến thuật 5 giờ.**

Đọc trọn bài ngay trên trang. Mỗi task nối **bài toán → solution dẫn đầu → experiment trong paper → kiến trúc nâng từng bước → khi nào đổi hướng → code minh họa**. Hình có thể bấm phóng to, kèm nguồn và trang PDF. Code có nút Copy.

> **Cách đọc kết quả:** thứ hạng phải gắn với track/ngôn ngữ; điểm dev, official test và thí nghiệm sau deadline được tách rõ. Các bậc A0–A3 và bảng “khi nào đổi hướng” là đề xuất thực hành, không phải kết quả mình đã train. Phần lớn top solutions dùng pretrained weights/API; nếu thi from-scratch, chỉ chuyển cơ chế và cách kiểm định được phép.

**Thứ tự học đề xuất:** Task 7 → 8 → 4 → 3 → 1 → 10; Task 2/6 bổ sung robustness và stacking; Task 5/9 đọc formulation và evaluation.

**Import chung cho các block neural:**

```python
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
```

Các head nhận features từ encoder do bạn cung cấp; chúng không phải full training notebook tái lập leaderboard. [Notebook các block](../../research/semeval2024/important-blocks.ipynb).

## Bản đồ 10 task

| Task | Bài toán / output | Ưu tiên ôn | Điều đáng lấy |
| --- | --- | --- | --- |
| 1 | Semantic textual relatedness: hai câu → điểm [0,1] | Cao | Bi-/cross-encoder, hồi quy, Spearman, TAPT |
| 2 | Clinical NLI: trial + statement → entail/contradict | Vừa | Kiểm định giữ nghĩa/đổi nghĩa, dữ liệu phản thực |
| 3 | Emotion-cause: hội thoại → các cặp cảm xúc/nguyên nhân | Cao | Hierarchical encoder, pair grid, multi-task |
| 4 | Persuasion in memes: text/image → nhãn phân cấp | Cao | Multi-label, hierarchy, fusion và ablation từng modality |
| 5 | Civil procedure: case + answer → đúng/sai | Thấp hơn | Chuyển binary sang multiple choice, tổng hợp dự đoán |
| 6 | SHROOM: reference + output → hallucination/probability | Vừa | Đúng reference, calibration, stacking OOF |
| 7 | NumEval: số trong text → đáp án/số/headline | Rất cao | Option-conditioned evidence, numeric features, calculator |
| 8 | AI text: phân loại nguồn hoặc tìm boundary người-máy | Rất cao | Token head, BiLSTM, loss và decode có ràng buộc |
| 9 | BRAINTEASER: câu đố + options → lựa chọn | Thấp hơn | Multiple choice, group evaluation, character reasoning |
| 10 | EDiReF: hội thoại → emotion/trigger của emotion flip | Cao | Feature cửa sổ, XGBoost, rule baseline |

Nguồn danh mục: [SemEval-2024 official tasks](https://semeval.github.io/SemEval2024/tasks.html). Task 3 và Task 10 đều có emotion nhưng mục tiêu và dữ liệu khác nhau; không gộp thành một bài sentiment classification.

## Winner và runner-up đúng track

| Track được review | Top 1 / đồng dẫn đầu | Top 2 / đội đối chiếu | Metric |
| --- | --- | --- | --- |
| 1-A: tổng hợp ngôn ngữ, các đội được xếp hạng | AAdaM: 0.800 | NRK: 0.781 | Spearman ↑ |
| 2: base F1 | FZI-WIM: 0.80 | Lisbon CL: 0.80, đồng dẫn đầu | F1 ↑ |
| 3-2: MECPE | Samsung: 0.3774 | NUS-Emo: 0.3460 | Weighted F1 ↑ |
| 4-English-2a | HierarchyEverywhere: 0.74592 | NLPNCHU: 0.70677 | Hierarchical F1 ↑ |
| 5: answer correctness | HW-TSC: 0.8231 | MAINDZ: 0.7747 | F1 ↑ |
| 6: model-aware | HaRMoNEE: 0.813 | Halu-NLP: 0.806 | Accuracy ↑ |
| 7-2: NQuAD | YNU-HPCC: 89.71% | JN666: 79.40% | Accuracy ↑ |
| 8-C: mixed-text boundary | TM-TREK: 15.68 | AIpom: 15.94 | MAE ↓ |
| 9: Sentence Puzzle, overall | Abdelhak: 0.983 | HW-TSC: 0.967 | Instance accuracy ↑ |
| 10-B: Hinglish flip reasoning | TW-NLP: ~0.79 | Innovators: ~0.79, hạng 2 | Trigger F1 ↑ |

**Lưu ý thứ hạng:** Task 1 có các dòng NR với điểm cao hơn (PALI 0.819); AAdaM là #1 trong nhóm được xếp hạng, không phải điểm thô cao nhất mọi submission. Task 2 là hai đội đồng dẫn đầu theo base F1; không dựng một runner-up giả. Task 10 có nhiều đội cùng hạng 2 và số đã làm tròn. NUS-Emo tự báo 34.71%, còn overview Task 3 ghi 34.60%; bảng trên theo overview. Task 4 phải dùng bảng official test, không dùng bảng post-SemEval. Nguồn: [272] Table 3-4; [271] Table 3; [277] Table 4; [275] Table 5; [276] Table 1; [273] Table 1; [213] Table 6; [279] Table 12; [274] Table 4; [270] Table 5.

---

## Task 1. Relatedness: dữ liệu và cách train quan trọng hơn một head lạ {#task-1}

**Tensor / task contract:** sentence_a, sentence_b → relatedness ∈ [0,1]; metric Spearman.

**Ví dụ minh họa:** “Tôi đang bị cảm.” + “Chúc bạn mau khỏe.” → có liên quan dù không phải paraphrase.

**Input/output:** hai câu → mức liên quan. Relatedness rộng hơn paraphrase: hai câu có thể cùng ngữ cảnh mà không đồng nghĩa. Chấm Spearman, nên cần thứ tự điểm hợp lý. [[272] Paper](https://aclanthology.org/2024.semeval-1.272/)

**AAdaM:** cross-encoder AfroXLMR-large + regression head. Dùng MLM trên text của task (TAPT), warmup bằng bản dịch SemRel/STS-B, rồi train trên nhãn thật. So sánh full fine-tuning với MAD-X language/task adapters. Điểm đáng nhớ: dữ liệu dịch nhiễu được học trước, dữ liệu thật học sau; TAPT và augmentation không thắng đồng đều ở mọi ngôn ngữ. [[114] Paper](https://aclanthology.org/2024.semeval-1.114/)

**NRK:** nhiều BERT-like cross-encoders, domain adaptation bằng MLM, rồi weighted averaging các điểm hồi quy. Trọng số chọn trên dev. English dev: single tốt nhất trong bảng 0.828, ensemble 0.840; nhưng Algerian Arabic: 0.664 → 0.659. Ensemble thêm model yếu có thể kéo điểm xuống. [[13] Paper](https://aclanthology.org/2024.semeval-1.13/)

<figure><img alt="Hình cắt: NRK Figure 2, PDF trang 3. Đọc luồng: pretrained model → thích nghi miền → cross-encoder → weighted averaging." src="../../research/semeval2024/figures/t1-nrk.png"/><figcaption>Hình cắt: NRK Figure 2, PDF trang 3. Đọc luồng: pretrained model → thích nghi miền → cross-encoder → weighted averaging. <a href="https://aclanthology.org/2024.semeval-1.13.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

| Thử nghiệm trong paper | Trước | Sau | Cách hiểu |
| --- | --- | --- | --- |
| AAdaM: arq dev, full FT + STS-B warmup, thêm TAPT | 62.05 | 68.25 | Giữ cùng nhánh warmup; không cộng gain này cho mọi ngôn ngữ |
| NRK: English dev, best listed single → ensemble | 0.828 | 0.840 | Gain +0.012 trên dev |
| NRK: arq dev, best single → ensemble | 0.664 | 0.659 | Có ablation thất bại |

**Block cần đọc:** AAdaM [train_ft.py:114](https://github.com/uds-lsv/AAdaM/blob/master/train_ft.py#L114) dựng cross-encoder; :128-141 warmup rồi train thật. [eval_adapter.py:119](https://github.com/uds-lsv/AAdaM/blob/master/eval_adapter.py#L119) xếp language adapter rồi task adapter. Liên hệ MRPC: đổi target/loss, giữ được phần pair representation; không suy từ pretrained sang from-scratch một cách trực tiếp.

### Kiến trúc nâng từng bước

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Lexical baseline</h4><div class="stage-flow">TF-IDF(A), TF-IDF(B) → cosine</div><p>Đo tín hiệu từ vựng trước khi dùng neural model.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Shared BiLSTM</h4><div class="stage-flow">Embedding → BiLSTM → pooling → pair head</div><p>Hai câu dùng chung encoder; ghép u, v, |u−v|, u×v.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Cross-encoder nhỏ</h4><div class="stage-flow">[A; SEP; B] → Transformer → regression</div><p>Thử khi hai câu cần tương tác chi tiết; giữ cùng budget.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Adaptation / ensemble</h4><div class="stage-flow">MLM(train text) → STR → average 2 seeds</div><p>Chỉ thêm khi còn ngân sách; kiểm tra từng ngôn ngữ.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát trên validation | Thử nghiệm tiếp theo | Điều phải kiểm tra trước |
| --- | --- | --- |
| MSE giảm nhưng Spearman không tăng | Checkpoint theo thứ hạng; đọc các cặp đảo thứ tự | Đổi metric chọn model trước khi tăng capacity. |
| Model sai nhiều với overlap thấp | Thử cross-encoder; phân nhóm overlap và độ dài | Giữ tokenizer/split để biết gain từ interaction. |
| Ensemble thấp hơn best single | Bỏ từng model; so tương quan lỗi | Giữ single nếu model mới chỉ kéo trung bình xuống. |

<div class="decision-note"><strong>Quy tắc dừng:</strong> chỉ giữ nâng cấp khi gain lặp lại trên validation hợp lệ và nằm trong ngân sách. Nếu metric/coverage/mapping đang sai, sửa chúng trước khi tăng model. Các dấu hiệu trên là chẩn đoán đề xuất, không chứng minh quan hệ nhân quả.</div>

### Code minh họa: Pair fusion: dùng sau BiLSTM hoặc Transformer

Tự viết để học Task 1/2/5. u và v là vector câu [B,D]. Ghép độ lệch và tương tác rồi hồi quy. Đây là baseline bi-encoder đề xuất; AAdaM dùng cross-encoder đọc hai câu cùng nhau.

```python
import torch
from torch import nn
import torch.nn.functional as F

class PairHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * dim, dim), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(dim, 1))

    def forward(self, u, v):
        z = torch.cat([u, v, (u-v).abs(), u*v], dim=-1)
        return self.net(z).squeeze(-1).sigmoid()

# For STR: loss = F.mse_loss(pred, relatedness)
# Select checkpoints by validation Spearman, not MSE only.
```

## Task 2. NLI: đúng câu gốc chưa đủ, phải đúng khi câu bị sửa {#task-2}

**Tensor / task contract:** trial report(s), statement → entailment/contradiction; thêm consistency và faithfulness.

**Ví dụ minh họa:** “Có 20 bệnh nhân” → “hai mươi người” giữ nghĩa; đổi thành “30 bệnh nhân” thay đổi thông tin.

**Input/output:** một/hai clinical trial reports và một nhận định → entailment/contradiction. Đánh giá thêm consistency với sửa giữ nghĩa và faithfulness với sửa đổi nghĩa. [[271] Paper](https://aclanthology.org/2024.semeval-1.271/)

**FZI-WIM:** GPT-4 sinh rationale; lọc những mẫu mà kết luận khác gold; LoRA Mixtral-8x7B-Instruct. Khi inference, lấy nhiều reasoning samples rồi majority vote, bắt đầu 10 và có thể tăng tới 25 khi hòa. Đây là một nhánh distillation cần teacher, không phù hợp luật cấm teacher. [[184] Paper](https://aclanthology.org/2024.semeval-1.184/)

**Lisbon CL:** Mistral-7B-Instruct-v0.2, 4-bit LoRA; augmentation bằng phủ định và paraphrase, gồm phần người kiểm duyệt. Mở rộng lên 11,011 mẫu synthetic không đạt kết quả tổng thể tốt nhất. Nhóm manual + synthetic được chọn cho submission cân bằng các tiêu chí. [[185] Paper](https://aclanthology.org/2024.semeval-1.185/)

<figure><img alt="Hình cắt: FZI-WIM Figure 2, PDF trang 3. Luồng teacher tạo dữ liệu → lọc theo gold → LoRA student → nhiều lần suy luận và bỏ phiếu." src="../../research/semeval2024/figures/t2-fzi.png"/><figcaption>Hình cắt: FZI-WIM Figure 2, PDF trang 3. Luồng teacher tạo dữ liệu → lọc theo gold → LoRA student → nhiều lần suy luận và bỏ phiếu. <a href="https://aclanthology.org/2024.semeval-1.184.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

| FZI-WIM, official test | Base F1 | Consistency | Faithfulness |
| --- | --- | --- | --- |
| Label-only, greedy | 0.7867 | 0.7364 | 0.8102 |
| CoT, greedy | 0.7869 | 0.7217 | 0.8970 |
| Self-consistent CoT | 0.8000 | 0.7292 | 0.9039 |

**Kinh nghiệm:** thêm rationale hầu như không tăng base F1 ở nhánh greedy, nhưng tăng faithfulness. Eligibility có context dài là nhóm khó; suy luận số là lỗi hay gặp ở các section khác. Lisbon báo lỗi cao với text được nối thêm, một kiểu họ chưa đưa vào augmentation. Các gain này không chứng minh mọi CoT đều hiệu quả.

### Kiến trúc nâng từng bước

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Pair classifier</h4><div class="stage-flow">[evidence; statement] → BiLSTM → CE</div><p>Baseline phân loại hai nhãn, group split theo trial/anchor.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Evidence selection</h4><div class="stage-flow">statement → retrieve sentences → classifier</div><p>Thử khi context dài bị truncation hoặc nhiều câu không liên quan.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Counterfactual training</h4><div class="stage-flow">original + preserving/altering edits → CE</div><p>Mỗi thay đổi phải có nhãn đúng; không phủ định cơ học mù quáng.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Consistency / self-consistency</h4><div class="stage-flow">paired predictions → robustness; optional vote</div><p>Đo đúng và nhất quán riêng; LLM sampling chỉ khi luật cho phép.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát trên validation | Thử nghiệm tiếp theo | Điều phải kiểm tra trước |
| --- | --- | --- |
| Đúng câu gốc, sai khi paraphrase | Thêm sửa giữ nghĩa đã xác minh | Theo dõi consistency và accuracy, không chỉ một metric. |
| Sai sau khi đổi số/phủ định | Đọc evidence, sinh counterfactual có nhãn kiểm tra | Đổi hướng sang numeric/negation errors thay vì tăng context. |
| Dữ liệu synthetic nhiều hơn nhưng điểm giảm | Đọc và lọc mẫu; ưu tiên chất lượng/coverage | Dừng augmentation đại trà khi label noise lấn gain. |

<div class="decision-note"><strong>Quy tắc dừng:</strong> chỉ giữ nâng cấp khi gain lặp lại trên validation hợp lệ và nằm trong ngân sách. Nếu metric/coverage/mapping đang sai, sửa chúng trước khi tăng model. Các dấu hiệu trên là chẩn đoán đề xuất, không chứng minh quan hệ nhân quả.</div>

### Code minh họa: NLI robustness: tách giữ nghĩa và đổi nghĩa

Tự viết để học Task 2. Consistency chỉ đo sự nhất quán, không thay thế accuracy. Với thay đổi label, đo riêng trên anchor dự đoán đúng để không thưởng cho hai dự đoán sai. Đây là chẩn đoán minh họa, dùng evaluator chính thức để báo điểm thi.

```python
def robustness_diagnostics(y0, pred0, y1, pred1):
    y0, p0, y1, p1 = map(np.asarray, (y0, pred0, y1, pred1))
    same = y0 == y1
    changed_correct_anchor = (y0 != y1) & (p0 == y0)
    def mean_or_nan(values):
        return float(np.mean(values)) if len(values) else float('nan')
    return {
        'preserving_consistency': mean_or_nan(p0[same] == p1[same]),
        'altering_correct': mean_or_nan(
            p1[changed_correct_anchor] == y1[changed_correct_anchor]),
        'perturbed_accuracy': mean_or_nan(p1 == y1),
    }
```

## Task 3. Emotion-cause: tách nhiệm vụ rồi đo lỗi lan truyền {#task-3}

**Tensor / task contract:** utterances/speakers/modalities → (emotion utterance, emotion class, cause utterance); có nhánh cause span.

**Ví dụ minh họa:** U2: “Tớ còn vé dự phòng.”; U3: “May quá!” → (U3, joy, U2).

**Input/output:** hội thoại nhiều lượt → (emotion utterance, emotion class, cause utterance); nhánh text còn cần cause span. Không chỉ gán một nhãn cảm xúc cho cả câu chuyện. [[277] Paper](https://aclanthology.org/2024.semeval-1.277/)

**Samsung:** InstructERC/Llama-2 nhận emotion; TSAM trộn nhánh attention emotion với nhánh speaker bằng biaffine interaction, có mask cho speaker thiếu; MuTEC trích span cho subtask 1. Thêm auxiliary emotion tasks và tín hiệu audio/video. [[81] Paper](https://aclanthology.org/2024.semeval-1.81/)

**NUS-Emo:** ChatGLM3-6B, LoRA; ERC trước, ECPE sau với emotion labels trong input. Paper mô tả ImageBind features cho phần multimodal. LoRA r=8, alpha=32, dropout=0.1, 2 epochs. [[226] Paper](https://aclanthology.org/2024.semeval-1.226/)

<figure><img alt="Hình cắt: Samsung Figure 1, PDF trang 3. Stage 1 nhận emotion; stage 2 chọn cause pair; stage 3 chỉ cần cho cause span." src="../../research/semeval2024/figures/t3-samsung.png"/><figcaption>Hình cắt: Samsung Figure 1, PDF trang 3. Stage 1 nhận emotion; stage 2 chọn cause pair; stage 3 chỉ cần cho cause span. <a href="https://aclanthology.org/2024.semeval-1.81.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

<figure><img alt="Hình cắt: NUS-Emo Figure 3, PDF trang 3. Hai giai đoạn ERC → ECPE và vòng fine-tuning bổ sung." src="../../research/semeval2024/figures/t3-nus.png"/><figcaption>Hình cắt: NUS-Emo Figure 3, PDF trang 3. Hai giai đoạn ERC → ECPE và vòng fine-tuning bổ sung. <a href="https://aclanthology.org/2024.semeval-1.226.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

| Ablation NUS-Emo trong paper | Weighted F1 |
| --- | --- |
| Single stage | 0.3207 |
| Hai stage độc lập | 0.3288 |
| ECPE nhận thêm emotion labels | 0.3396 |

**Kinh nghiệm đáng học:** Samsung báo CEE với gold emotion khác hẳn lúc dùng predicted emotion; không nhầm điểm điều kiện với end-to-end. Ví dụ ensemble CEE có Test Pos.F1 78.0 khi biết gold emotion, trong khi cột evaluation với emotion dự đoán là 38.7. Đây khác điều kiện đánh giá, không phải một gain/loss có thể trừ trực tiếp.

### Kiến trúc nâng từng bước

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Utterance baseline</h4><div class="stage-flow">words → encoder → utterance vectors → heads</div><p>Có emotion head và cause-pair scorer; text-only trước.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Conversation context</h4><div class="stage-flow">utterance vectors → BiLSTM + speaker → pair grid</div><p>Thử khi cùng một câu đổi nghĩa theo người nói/lượt trước.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Emotion-conditioned pairs</h4><div class="stage-flow">predicted emotion → pair scorer → threshold</div><p>So oracle và predicted emotion để xác định lỗi lan truyền.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Auxiliary / modality</h4><div class="stage-flow">shared encoder + emotion loss + A/V features</div><p>Thêm một modality mỗi lần; báo text-only và modality-only.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát trên validation | Thử nghiệm tiếp theo | Điều phải kiểm tra trước |
| --- | --- | --- |
| Oracle emotion tốt, predicted emotion kém | Cải thiện ERC hoặc đưa confidence vào stage sau | Chưa nên chỉ tăng pair head; bottleneck nằm ở bước trước. |
| Pair recall thấp | Xem candidate coverage, khoảng cách và speaker mask | Không tự cấm cause ở tương lai nếu dataset không cấm. |
| Thêm video/audio không tăng | Kiểm tra alignment, missing modality và label noise | Giữ text-only; thêm modality chỉ khi ablation có bằng chứng. |

<div class="decision-note"><strong>Quy tắc dừng:</strong> chỉ giữ nâng cấp khi gain lặp lại trên validation hợp lệ và nằm trong ngân sách. Nếu metric/coverage/mapping đang sai, sửa chúng trước khi tăng model. Các dấu hiệu trên là chẩn đoán đề xuất, không chứng minh quan hệ nhân quả.</div>

### Code minh họa: Emotion-cause: chấm toàn bộ ma trận cặp

Tự viết để học ý tưởng tách emotion và pair extraction của Task 3. Đây là biaffine head nhỏ, không phải bản chép TSAM/MuTEC. valid_pairs phải chỉ rõ cặp hợp lệ của từng dataset; không mặc định cấm mọi cause ở tương lai.

```python
class PairGrid(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.emotion = nn.Linear(dim, hidden)
        self.cause = nn.Linear(dim, hidden)
        self.bilinear = nn.Parameter(torch.empty(hidden, hidden))
        nn.init.xavier_uniform_(self.bilinear)

    def forward(self, utterances):
        # utterances: [B,U,D]; output: [B,U,U]
        e = torch.tanh(self.emotion(utterances))
        c = torch.tanh(self.cause(utterances))
        return torch.einsum('bih,hk,bjk->bij',
                            e, self.bilinear, c)

def masked_pair_loss(logits, targets, valid_pairs):
    raw = F.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), reduction='none')
    return (raw * valid_pairs).sum() / valid_pairs.sum().clamp_min(1)
```

## Task 4. Meme: hierarchy là một nguồn inductive bias {#task-4}

**Tensor / task contract:** meme text/image → nhiều persuasion labels có quan hệ DAG; English-2a chấm hierarchical F1.

**Ví dụ minh họa:** Một meme có thể vừa mang “Loaded Language” vừa “Name Calling”; nhãn con đi cùng quan hệ tổ tiên.

**Input/output:** meme + phần chữ → nhiều persuasion techniques có quan hệ cha-con. Track đang so là English-2a, chấm hierarchical F1. [[275] Paper](https://aclanthology.org/2024.semeval-1.275/)

**HierarchyEverywhere:** dùng HPT hierarchical text classifier, chỉ đọc chữ. DAG được đổi sang tree bằng cách nhân bản node nhiều cha; thêm tầng propagandistic/non-propagandistic. Có dữ liệu bổ sung. Việc thắng track multimodal bằng text-only chỉ cho thấy cấu hình này mạnh trên benchmark đó, không chứng minh ảnh vô dụng. [[247] Paper](https://aclanthology.org/2024.semeval-1.247/)

**NLPNCHU:** XLM-R-large-twitter + CLIP image features; fusion và MDHC stacking theo hierarchy; dùng distribution-balanced loss để xử lý negative dominance/co-occurrence. Paper so global classifier với các cách stacking, thay vì chỉ đổi backbone. [[262] Paper](https://aclanthology.org/2024.semeval-1.262/)

<figure><img alt="Hình cắt: HierarchyEverywhere Figure 1, PDF trang 2; DAG gốc được ghi nguồn từ task paper. Mỗi leaf không nhất thiết chỉ có một cha." src="../../research/semeval2024/figures/t4-hierarchy.png"/><figcaption>Hình cắt: HierarchyEverywhere Figure 1, PDF trang 2; DAG gốc được ghi nguồn từ task paper. Mỗi leaf không nhất thiết chỉ có một cha. <a href="https://aclanthology.org/2024.semeval-1.247.pdf#page=2">Mở PDF gốc · trang 2</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

| NLPNCHU, English-2a validation | hF1 |
| --- | --- |
| CLIP + XLM-R large, global classifier | 0.5214 |
| Cùng encoders, stacking + GC | 0.6675 |
| CLIP + XLM-R large Twitter, stacking + GC | 0.7134 |

**Kinh nghiệm:** augment một leaf có thể làm đổi phân bố của các nhãn cùng xuất hiện. Tuning threshold phải dùng đúng hierarchical metric. Baseline official test 0.44706 và HE 0.74592 là hai hệ thống khác nhau, không phải ablation cô lập tác động của hierarchy.

**Khả năng tái lập:** repo HE mà paper dẫn hiện chỉ có README và .gitignore; chưa đủ mã triển khai để khẳng định đã review HPT bản thi. Ở đây kiến trúc HE được đọc từ paper, còn code hierarchy phía cuối là baseline tự viết.

### Kiến trúc nâng từng bước

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Text-only BCE</h4><div class="stage-flow">Embedding → BiLSTM → C logits → sigmoid</div><p>Đo phân bố nhãn và threshold chung trước.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Hierarchy baseline</h4><div class="stage-flow">leaf targets → ancestor closure → BCE</div><p>Thử cấu trúc nhãn; DAG nhiều cha cần reconcile đúng.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Imbalance / stacking</h4><div class="stage-flow">balanced loss hoặc OOF label scores → meta head</div><p>Đổi một yếu tố; negative dominance và co-occurrence khác nhau.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Multimodal ablation</h4><div class="stage-flow">text + image → concat / gated fusion → labels</div><p>So text-only, image-only và fusion, không mặc định fusion thắng.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát trên validation | Thử nghiệm tiếp theo | Điều phải kiểm tra trước |
| --- | --- | --- |
| Child cao nhưng parent thấp | Closure/constraint và decode nhất quán | Đổi output structure trước khi tăng encoder. |
| Recall nhãn hiếm thấp | Đọc co-occurrence, thử balanced loss hoặc sampling | Tăng một lớp có thể làm lệch các lớp cùng xuất hiện. |
| Fusion kém text-only | Kiểm tra scale/alignment và modality ablation | Bỏ nhánh ảnh nếu chưa có gain ổn định trên held-out data. |

<div class="decision-note"><strong>Quy tắc dừng:</strong> chỉ giữ nâng cấp khi gain lặp lại trên validation hợp lệ và nằm trong ngân sách. Nếu metric/coverage/mapping đang sai, sửa chúng trước khi tăng model. Các dấu hiệu trên là chẩn đoán đề xuất, không chứng minh quan hệ nhân quả.</div>

### Code minh họa: Hierarchy: closure nhãn tổ tiên và phạt xác suất sai thứ bậc

Baseline đề xuất cho Task 4; không phải HPT gốc. edges chứa (parent,child). Khép nhãn train rồi dùng BCE; penalty chỉ là ablation thêm. HPT thật dùng prompt biểu diễn hierarchy và backbone BERT.

```python
import numpy as np

def ancestor_closure(labels, edges):
    y = np.asarray(labels, dtype=bool).copy()
    for _ in range(y.shape[-1]):
        old = y.copy()
        for parent, child in edges:
            y[..., parent] |= y[..., child]
        if np.array_equal(old, y):
            return y
    return y

def hierarchy_penalty(logits, parents, children):
    # Child probability should not exceed parent probability.
    p = logits.float().sigmoid()
    return F.relu(p[:, children] - p[:, parents]).mean()

# loss = BCE(logits, ancestor_labels) + 0.1 * penalty
# Reconcile duplicate leaves after converting a DAG to a tree.
```

## Task 5. Legal reasoning: sửa cách đặt bài toán trước khi tăng model {#task-5}

**Tensor / task contract:** case introduction, question, candidate answer → correct/incorrect; có thể không choice nào đúng.

**Ví dụ minh họa:** Các phương án cùng một câu hỏi cần được so trực tiếp; analysis gold chỉ dùng ở train nếu được cung cấp.

**Input/output:** case introduction + question + candidate answer → correct/incorrect. Các lựa chọn cùng question có thể được gom để so trực tiếp; không được đọc analysis gold ở test. [[276] Paper](https://aclanthology.org/2024.semeval-1.276/)

**HW-TSC:** GPT-4 với multiple-choice prompting, yêu cầu answer và confidence trong cùng lượt; ba lần chạy rồi ensemble. Nhánh hỏi confidence sau một lượt suy luận riêng không tốt bằng cấu hình đồng thời. Confidence tự báo chưa phải xác suất đã calibration. [[255] Paper](https://aclanthology.org/2024.semeval-1.255/)

**MAINDZ/CLUEDO:** ba collaborators (Llama-2-13B, Mistral, Zephyr) được fine-tune để trả answer + analysis; GPT-4 làm supervisor đọc các câu trả lời và chọn. Đây là tổng hợp bằng model sinh, khác average logits. [[144] Paper](https://aclanthology.org/2024.semeval-1.144/)

<figure><img alt="Hình cắt: HW-TSC Figure 2, PDF trang 3. So sánh trực tiếp inference và inference kèm confidence." src="../../research/semeval2024/figures/t5-hwtsc.png"/><figcaption>Hình cắt: HW-TSC Figure 2, PDF trang 3. So sánh trực tiếp inference và inference kèm confidence. <a href="https://aclanthology.org/2024.semeval-1.255.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

| HW-TSC, test | F1 |
| --- | --- |
| GPT-4: judgment only | 0.7061 |
| GPT-4: choice only | 0.7644 |
| GPT-4: choice + confidence | 0.8012 |
| Choice + confidence + ensemble | 0.8231 |

**Kinh nghiệm:** output cần parser rõ; tập train nhỏ làm dev dễ nhiễu. Con số MAINDZ trong leaderboard là 0.7747, còn paper của họ làm tròn và một số bảng dùng cách tổng hợp khác; không lấy precision khác nhau để kết luận một sửa code tăng điểm.

### Kiến trúc nâng từng bước

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Binary pair</h4><div class="stage-flow">[case; question; answer] → encoder → binary head</div><p>Đo baseline trực tiếp với đúng class balance.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Shared choice scorer</h4><div class="stage-flow">K encoded pairs → shared score → softmax</div><p>Thêm NONE nếu contract cho phép không có đáp án đúng.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Train explanation</h4><div class="stage-flow">answer + train analysis → auxiliary generation</div><p>Chỉ dùng analysis được cấp ở train; không đưa gold test vào input.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Ensemble / supervisor</h4><div class="stage-flow">OOF scores hoặc generated answers → aggregate</div><p>Voting/average khác model sinh làm supervisor; xét chi phí.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát trên validation | Thử nghiệm tiếp theo | Điều phải kiểm tra trước |
| --- | --- | --- |
| Binary đoán sai nhiều options cùng question | Thử multiple-choice formulation | Split theo case/question và giữ nguyên dữ liệu train. |
| Confidence cao nhưng sai | Đo calibration thay vì tin số model tự báo | Không diễn giải self-reported confidence là xác suất chuẩn. |
| Supervisor tốn thời gian mà không cải thiện | So best single và voting đơn giản | Dừng cascade nếu gain dev không đủ bù runtime. |

<div class="decision-note"><strong>Quy tắc dừng:</strong> chỉ giữ nâng cấp khi gain lặp lại trên validation hợp lệ và nằm trong ngân sách. Nếu metric/coverage/mapping đang sai, sửa chúng trước khi tăng model. Các dấu hiệu trên là chẩn đoán đề xuất, không chứng minh quan hệ nhân quả.</div>

### Code minh họa: Multiple choice: một scorer dùng chung cho mọi đáp án

Tự viết theo cách biểu diễn cặp của Task 7/9. Encoder nhận [B*K,L], trả h [B*K,L,D]. Chọn token CLS hoặc pooling hợp lệ. Không đặt một head riêng theo tên đáp án A/B/C/D.

```python
class MultipleChoiceHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, choice_vectors):
        # choice_vectors: [B,K,D], one vector per filled question
        return self.score(choice_vectors).squeeze(-1)

# logits: [B,K]; target: [B] with values 0,...,K-1
# loss = F.cross_entropy(logits, target)
# JN666 idea: pair each filled question with its own evidence.
# Candidate strings must be supplied; never read target_num as input.
```

## Task 6. Hallucination: chọn đúng reference rồi mới ensemble {#task-6}

**Tensor / task contract:** reference/source, hypothesis, task → binary hallucination và probability; Accuracy + Spearman.

**Ví dụ minh họa:** Reference: “Có 20 bệnh nhân”; hypothesis: “Có 30 bệnh nhân” → thông tin không được hỗ trợ.

**Input/output:** source/reference/hypothesis → nhãn hallucination và probability. Track model-aware cho biết model sinh; không có nghĩa mọi solution bắt buộc dùng logits của model ấy. [[273] Paper](https://aclanthology.org/2024.semeval-1.273/)

**HaRMoNEE:** fine-tune Vectara hallucination evaluator dựa trên DeBERTa-v3-base. Input là target-reference + hypothesis; paraphrase thiếu target dùng source. Score model là xác suất không hallucinate nên phải đổi chiều thành 1-score. Họ thắng model-aware mà không dùng trường model một cách tường minh. [[191] Paper](https://aclanthology.org/2024.semeval-1.191/)

**Halu-NLP:** gom các tín hiệu ChatGPT, SelfCheckGPT, Vectara vào meta-model. Chọn base predictors, tìm meta-regressor bằng cross-validation, rồi threshold. Paper diễn đạt một số công thức/metric và rank chưa nhất quán; không sao chép các ký hiệu ấy làm hiện thực. Ý tưởng học được là stacking các tín hiệu khác nhau. [[52] Paper](https://aclanthology.org/2024.semeval-1.52/)

<figure><img alt="Hình cắt: HaRMoNEE Figure 3, PDF trang 5. Preprocess đúng field và chiều score là hai bước có ảnh hưởng thực tế." src="../../research/semeval2024/figures/t6-harmonee.png"/><figcaption>Hình cắt: HaRMoNEE Figure 3, PDF trang 5. Preprocess đúng field và chiều score là hai bước có ảnh hưởng thực tế. <a href="https://aclanthology.org/2024.semeval-1.191.pdf#page=5">Mở PDF gốc · trang 5</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

| HaRMoNEE, model-aware test | Accuracy |
| --- | --- |
| Model sẵn có, chưa fine-tune SHROOM | 0.794 |
| Fine-tune trên validation có nhãn của track | 0.813 |
| Fine-tune gộp tất cả labeled validation | 0.808 |

**Đối chiếu rank:** official overview ghi aware: HaRMoNEE #1, Halu-NLP #2; agnostic: Halu-NLP #1. Bảng rank trong Halu-NLP đảo hai nhãn này. Dữ liệu train SHROOM được cấp không có nhãn; labeled validation có thể được chia để train, nhưng khi đã dùng để train thì không tiếp tục gọi đó là held-out dev.

### Kiến trúc nâng từng bước

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Lexical / numeric LR</h4><div class="stage-flow">overlap + numbers + negation → LR</div><p>Baseline rẻ; fit vectorizer chỉ trên train.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Cross-encoder</h4><div class="stage-flow">[reference; hypothesis] → encoder → binary head</div><p>Chọn đúng reference theo task, tránh ghép thêm text không cần.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Threshold / calibration</h4><div class="stage-flow">held-out probabilities → threshold</div><p>Kiểm tra polarity 0/1; accuracy và correlation là hai mục tiêu.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>OOF stacking</h4><div class="stage-flow">base-model OOF scores → regularized meta model</div><p>Không fit meta trên prediction in-sample; teacher/API tùy luật.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát trên validation | Thử nghiệm tiếp theo | Điều phải kiểm tra trước |
| --- | --- | --- |
| Model tốt nhưng điểm như đảo ngược | Kiểm tra 1−score và mapping label | Sửa polarity trước mọi lần train lại. |
| Train có ít nhãn nhưng stack quá mạnh | Kiểm tra OOF và validation độc lập | Giảm số model/meta capacity khi có dấu hiệu overfit. |
| Thêm source/reference làm điểm giảm | Ablate field theo từng loại generation task | Chọn đúng cặp thông tin trước khi thêm model lớn. |

<div class="decision-note"><strong>Quy tắc dừng:</strong> chỉ giữ nâng cấp khi gain lặp lại trên validation hợp lệ và nằm trong ngân sách. Nếu metric/coverage/mapping đang sai, sửa chúng trước khi tăng model. Các dấu hiệu trên là chẩn đoán đề xuất, không chứng minh quan hệ nhân quả.</div>

### Code minh họa: Stacking: train meta-model bằng OOF predictions

Tự viết để học Task 6/AIpom. Dùng GroupKFold khi một premise, hội thoại hoặc bài gốc sinh nhiều mẫu. Base models chỉ fit trên fold train, meta-model fit trên dự đoán ngoài fold. Dev/test hoàn toàn đứng ngoài.

```python
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression

def fit_oof_stack(models, x, y, groups, x_test, n_splits=3):
    oof = np.zeros((len(y), len(models)))
    test_features = np.zeros((len(x_test), len(models)))
    folds = list(GroupKFold(n_splits).split(x, y, groups))
    for m, estimator in enumerate(models):
        for tr, va in folds:
            fitted = clone(estimator).fit(x[tr], y[tr])
            oof[va, m] = fitted.predict_proba(x[va])[:, 1]
            test_features[:, m] += (
                fitted.predict_proba(x_test)[:, 1] / len(folds))
    meta = LogisticRegression(C=1.0).fit(oof, y)
    return meta, oof, meta.predict_proba(test_features)[:, 1]
```

## Task 7. NumEval: nâng baseline bằng cách ghép evidence với option {#task-7}

**Tensor / task contract:** NQuAD: news, question blank, 4 numerical choices → answer index; Accuracy.

**Ví dụ minh họa:** Lãi suất 1.986% đang tiến gần ___%; choices 0.04/1.986/2/2.5 → chọn 2 theo ngữ cảnh.

**Track chọn đọc sâu:** NQuAD Chinese numerical reading comprehension; news + question có chỗ trống + 4 số → một option. Các nhánh khác của NumEval còn có numeric NLI và headline generation; không có một winner chung cho cả Task 7. [[213] Paper](https://aclanthology.org/2024.semeval-1.213/)

**YNU-HPCC:** Randeng-T5-77M instruction-tuning, input news/question/options, sinh option và số. Repo dùng target dạng “letter + numeral”. Đội còn thử calculator/CoT ở nhánh numerical reasoning khác; không gán các kỹ thuật ấy là nguyên nhân của điểm NQuAD 89.71%. [[141] Paper](https://aclanthology.org/2024.semeval-1.141/)

**JN666:** BERT multiple choice → điền số của option vào question → mỗi option chỉ ghép với evidence sentence tương ứng → pre-finetune bằng bài so sánh số. Đây là một chuỗi ablation dễ triển khai và giải thích. [[76] Paper](https://aclanthology.org/2024.semeval-1.76/)

<figure><img alt="Hình cắt: JN666 Figures 3-4, PDF trang 3. Trên: context chung cho các choices. Dưới: mỗi choice có câu bằng chứng riêng." src="../../research/semeval2024/figures/t7-jn666.png"/><figcaption>Hình cắt: JN666 Figures 3-4, PDF trang 3. Trên: context chung cho các choices. Dưới: mỗi choice có câu bằng chứng riêng. <a href="https://aclanthology.org/2024.semeval-1.76.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

| JN666, bảng kết quả NQuAD | Accuracy |
| --- | --- |
| BertForMultipleChoice baseline | 74.48% |
| MC BERT: điền option vào câu hỏi | 76.83% |
| SSC BERT: evidence riêng cho option | 78.21% |
| Pre-SSC: thêm numerical pre-finetuning | 79.40% |

**Kinh nghiệm:** JN666 gặp lỗi với cách diễn đạt tương đương của số, đơn vị, từ viết tắt và quý/tháng; bổ sung vài ví dụ equivalence không giải quyết như kỳ vọng. Ở YNU nhánh generation, demonstration có thể tăng metric văn bản nhưng giảm độ đúng của số. Cần tách numerical accuracy khỏi ROUGE.

### Kiến trúc nâng từng bước

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Multiple choice</h4><div class="stage-flow">K question-option pairs → shared encoder → CE</div><p>Giữ scorer dùng chung; không học shortcut theo tên A/B/C/D.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Fill the blank</h4><div class="stage-flow">question.replace(blank, option) → encoder</div><p>Chỉ thay biểu diễn input, giữ model và lịch train.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Evidence per option</h4><div class="stage-flow">candidate evidence + filled question → score</div><p>Retrieval chỉ đọc input; đo coverage trước scorer.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Numeric adaptation</h4><div class="stage-flow">comparison examples / unit features → fine-tune</div><p>So riêng copy, rounding, arithmetic và equivalence cases.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát trên validation | Thử nghiệm tiếp theo | Điều phải kiểm tra trước |
| --- | --- | --- |
| Sai vì không thấy evidence | Đo evidence recall; thử candidate-specific sentences | Chưa cần tăng encoder nếu evidence đầu vào đã sai. |
| Đúng từ khóa nhưng sai số/đơn vị | Thêm numeric/unit representation hoặc so sánh số | Tách lỗi copy, rounding, arithmetic và ký hiệu tương đương. |
| ROUGE tăng nhưng số sai nhiều | Chọn bằng numerical accuracy cho nhánh này | Metric fluency không thay thế độ đúng của numeral. |

<div class="decision-note"><strong>Quy tắc dừng:</strong> chỉ giữ nâng cấp khi gain lặp lại trên validation hợp lệ và nằm trong ngân sách. Nếu metric/coverage/mapping đang sai, sửa chúng trước khi tăng model. Các dấu hiệu trên là chẩn đoán đề xuất, không chứng minh quan hệ nhân quả.</div>

### Block input: điền option và ghép evidence

```python
def make_choice_pairs(question, options, evidence_sentences):
    return [
        (evidence, question.replace("___", str(option)))
        for option, evidence in zip(options, evidence_sentences)
    ]

# Encode K pairs -> [B,K,D], then apply the shared choice head.
# Retrieve evidence from the input only; never use the gold answer.
```

Dùng shared multiple-choice head ở Task 5. Lưu ý candidate evidence recall là trần trước scorer.

## Task 8. Mixed text: bài phù hợp nhất để thử Transformer + BiLSTM {#task-8}

**Tensor / task contract:** mixed text → whitespace-word index của human→machine transition; MAE.

**Ví dụ minh họa:** Văn bản có nhãn 0 0 0 1 1 1 → boundary ở word index 3, không phải BPE index.

**Input/output:** chuỗi bắt đầu do người viết, sau đó do máy viết → word index chuyển tác giả. Official MAE theo từ, không phải BPE token. [[279] Paper](https://aclanthology.org/2024.semeval-1.279/)

**TM-TREK:** token classification; submission thắng là ensemble 2 XLNet-large khác seed, gộp logits. Paper thử thêm BiLSTM/CRF, segmentation losses, pretraining trên bài gần. Những nhánh này là thí nghiệm riêng; không nói winning model chứa tất cả. [[102] Paper](https://aclanthology.org/2024.semeval-1.102/)

<figure><img alt="Hình cắt: TM-TREK Figure 1, PDF trang 3. Trục chính là token labeling và ensemble; extra layers/loss/pretraining được khảo sát riêng." src="../../research/semeval2024/figures/t8-tmtrek.png"/><figcaption>Hình cắt: TM-TREK Figure 1, PDF trang 3. Trục chính là token labeling và ensemble; extra layers/loss/pretraining được khảo sát riêng. <a href="https://aclanthology.org/2024.semeval-1.102.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

| TM-TREK: cùng nền Longformer-large, bảng ablation nội bộ | MAE ↓ |
| --- | --- |
| Head gốc | 3.58 |
| Thêm LSTM | 3.20 |
| Thêm BiLSTM | 2.73 |
| Thêm CRF | 5.86 |
| BCE + Dice, nhánh loss riêng | 3.14 |
| BCE-MAE, nhánh loss riêng | 2.99 |

**Không cộng dồn gain:** BiLSTM và BCE-Dice trên đây được đo ở các nhánh khác nhau. 2.22 của ensemble XLNet trong bảng thí nghiệm paper không phải official test 15.68. “LLM” trong paper gồm cả encoder như XLNet/Longformer, không mặc định mô hình chat 7B.

**AIpom:** LoRA Mistral sinh phần text máy → đối chiếu chuỗi với input → chèn tín hiệu BREAK → DeBERTa token tagger sửa boundary. Tạo prediction train bằng cross-fitting hai fold; cuối cùng average hai encoder predictions. [[238] Paper](https://aclanthology.org/2024.semeval-1.238/)

<figure><img alt="Hình cắt: AIpom Figure 1, PDF trang 3. Đây là cascade decoder → encoder, rồi ensemble, không phải ensemble hai model độc lập ngay từ đầu." src="../../research/semeval2024/figures/t8-aipom.png"/><figcaption>Hình cắt: AIpom Figure 1, PDF trang 3. Đây là cascade decoder → encoder, rồi ensemble, không phải ensemble hai model độc lập ngay từ đầu. <a href="https://aclanthology.org/2024.semeval-1.238.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

| AIpom: cùng bảng, tách dev/test | Dev MAE | Test MAE |
| --- | --- | --- |
| DeBERTa đơn | 2.15 | 19.97 |
| LoRA Mistral | 2.41 | 17.00 |
| AIpom official submission | 1.68 | 15.94 |
| Một nhánh encoder, sau deadline | 1.74 | 15.21 |

**Kinh nghiệm từ code:** freeze 12 layer dưới của DeBERTa; giữ mapping subword→word. Dev MAE trong repo đang tính token-level, còn xuất prediction mới map sang word: khi tự làm nên thống nhất metric ngay từ checkpoint selection. Test shift rất lớn; một nhánh đơn sau deadline tốt hơn ensemble đã chọn theo dev.

### Kiến trúc nâng từng bước

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Token baseline</h4><div class="stage-flow">Embedding → BiLSTM → token CE</div><p>Giữ mapping subword→word, padding labels = −100.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Encoder ablation</h4><div class="stage-flow">Transformer → optional BiLSTM → token head</div><p>So cùng budget và thêm đối chứng MLP cùng capacity.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Loss / decode</h4><div class="stage-flow">BCE-Dice + single-transition decode → word index</div><p>Loss và decoder là hai ablation riêng; không cộng gain khác nhánh.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Ensemble / cascade</h4><div class="stage-flow">2 seeds hoặc decoder → BREAK → encoder</div><p>Chọn bằng word MAE; cascade chỉ khi đủ thời gian và luật cho phép.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát trên validation | Thử nghiệm tiếp theo | Điều phải kiểm tra trước |
| --- | --- | --- |
| Token F1 cao nhưng boundary MAE tệ | Kiểm tra đơn vị; thử single-transition decode | Một false positive sớm có thể phá first-positive decoder. |
| BiLSTM tốt, CRF kém | Kiểm tra bias 000…111; dùng decoder theo contract | CRF không mặc định phù hợp mọi sequence labeling. |
| Dev MAE thấp nhưng test tăng mạnh | Group/domain split, xem length/domain errors | Không chọn ensemble chỉ vì dev đẹp nếu không ổn định qua split. |

<div class="decision-note"><strong>Quy tắc dừng:</strong> chỉ giữ nâng cấp khi gain lặp lại trên validation hợp lệ và nằm trong ngân sách. Nếu metric/coverage/mapping đang sai, sửa chúng trước khi tăng model. Các dấu hiệu trên là chẩn đoán đề xuất, không chứng minh quan hệ nhân quả.</div>

### Code minh họa: Transformer -> BiLSTM -> token head: xử lý padding đúng

BiLSTM sau encoder là ablation có ích trong TM-TREK. Block tự viết này dùng pack để chiều ngược không học từ padding. Encoder bên ngoài có thể là Transformer nhỏ train từ đầu hoặc PLM nếu luật cho phép.

```python
class TokenBiLSTMHead(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.rnn = nn.LSTM(dim, hidden, batch_first=True,
                           bidirectional=True)
        self.head = nn.Linear(2 * hidden, 2)

    def forward(self, h, mask):
        # h [B,L,D]; mask [B,L], right padding, length >= 1
        lengths = mask.sum(-1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths, batch_first=True, enforce_sorted=False)
        packed_h, _ = self.rnn(packed)
        z, _ = nn.utils.rnn.pad_packed_sequence(
            packed_h, batch_first=True, total_length=h.size(1))
        return self.head(z)

# loss = F.cross_entropy(logits.flatten(0,1),
#                        labels.flatten(), ignore_index=-100)
```

Block này xuất hai logits; BCE-Dice ở block sau nhận một logit. Có thể dùng `binary_logit = logits[..., 1] - logits[..., 0]`, hoặc đổi head sang một output.

### Code minh họa: BCE + Dice: chuyển ý tưởng segmentation sang chuỗi

Tự viết theo họ loss được thử ở TM-TREK. Tất cả phép tổng phải bỏ padding và tính float32 khi AMP. Đây không phải hiện thực BCE-MAE của paper: argmax ranh giới rời rạc không cho gradient hữu ích.

```python
def bce_dice(logits, targets, valid, dice_weight=0.3):
    z, y, m = logits.float(), targets.float(), valid.float()
    raw = F.binary_cross_entropy_with_logits(z, y, reduction='none')
    bce = (raw * m).sum() / m.sum().clamp_min(1)
    p = z.sigmoid() * m
    y = y * m
    inter = (p * y).sum(-1)
    denom = p.sum(-1) + y.sum(-1)
    dice = 1 - ((2*inter + 1e-6) / (denom + 1e-6)).mean()
    return bce + dice_weight * dice
```

### Code minh họa: Decode một ranh giới: O(L), thay vì lấy token 1 đầu tiên

Nâng cấp tự đề xuất cho Task 8C, không gán cho TM-TREK. Nhãn phải có dạng 000...111. Quét mọi k và chọn log-likelihood lớn nhất. Đầu vào dưới đây ở cấp từ, đã bỏ padding/special tokens. Trường hợp toàn máy: k=0; toàn người: k=L.

```python
def decode_boundary(p_machine):
    p = np.asarray(p_machine, dtype=float)
    p = np.clip(p, 1e-7, 1-1e-7)
    prefix_human = np.r_[0., np.cumsum(np.log1p(-p))]
    prefix_machine = np.r_[0., np.cumsum(np.log(p))]
    scores = prefix_human + prefix_machine[-1] - prefix_machine
    return int(scores.argmax())

# Example: an isolated false positive must not end the human prefix.
p = [0.01, 0.60, 0.01, 0.01, 0.99, 0.99]
print('First p>0.5:', next(i for i,x in enumerate(p) if x>0.5))
print('Constrained boundary:', decode_boundary(p))

# Compute final MAE in official whitespace-word coordinates.
# This likelihood decoder is not guaranteed to minimize MAE.
```

## Task 9. BRAINTEASER: formulation và kiểu split rất quan trọng {#task-9}

**Tensor / task contract:** puzzle + K options → answer; đo instance và group accuracy trên original/reconstructions.

**Ví dụ minh họa:** Sentence puzzle cần cách hiểu tình huống; word puzzle có thể cần thao tác chữ cái thay vì ngữ nghĩa.

**Input/output:** câu đố + 4 lựa chọn → đáp án. Sentence Puzzle và Word Puzzle khác nhau; còn phải xét nhóm original/semantic/context reconstruction. [[274] Paper](https://aclanthology.org/2024.semeval-1.274/)

**Abdelhak:** DeBERTa-v3-base multiple-choice, mỗi question-option là một pair, lấy CLS và shared dense scorer. Fine-tune 5 epochs, LR 5e-5, batch 16. Sentence overall 0.983, word chỉ 0.615. Đây không phải một architecture mới phức tạp. [[31] Paper](https://aclanthology.org/2024.semeval-1.31/)

**HW-TSC:** GPT-4 few-shot với hơn 20 ví dụ khó, có đáp án, distractors và giải thích; chạy 5 lần rồi vote. Prompt engineering giảm xu hướng chọn “none”. Chuyển prompt/model/ensemble đồng thời là confound, không cô lập gain của một dòng prompt. [[234] Paper](https://aclanthology.org/2024.semeval-1.234/)

<figure><img alt="Hình cắt: Abdelhak Figure 1, PDF trang 3. Mỗi choice được encode với question rồi cạnh tranh trong cùng nhóm." src="../../research/semeval2024/figures/t9-abdelhak.png"/><figcaption>Hình cắt: Abdelhak Figure 1, PDF trang 3. Mỗi choice được encode với question rồi cạnh tranh trong cùng nhóm. <a href="https://aclanthology.org/2024.semeval-1.31.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

**Kinh nghiệm:** tăng temperature không giúp đều; paper winner thấy sentence puzzle giảm khi tăng, word không có xu hướng rõ. Nhãn word-puzzle thiên về ký tự cần feature khác. Leaderboard overall cao không đủ chứng minh reasoning: phải kiểm tra cả nhóm reconstruction và split chống trùng.

Hạn chế tái lập: paper mô tả đủ formulation và hyperparameters chính, nhưng mức điểm rất cao trên tập test nhỏ không tự trở thành bằng chứng from-scratch. Không tạo train/dev bằng cách tách riêng các reconstruction của cùng puzzle.

### Kiến trúc nâng từng bước

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Lexical baseline</h4><div class="stage-flow">question + option features → LR</div><p>Đo shortcut và phân bố vị trí đáp án.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Shared choice scorer</h4><div class="stage-flow">K encoded pairs → shared head → CE</div><p>Dùng lại multiple-choice head; shuffle options khi kiểm định.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Type-specific features</h4><div class="stage-flow">sentence semantics + optional char encoder</div><p>CharCNN phù hợp giả thuyết word-level letter reasoning.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Group robustness</h4><div class="stage-flow">original + semantic/context variants → grouped eval</div><p>Split theo puzzle gốc; không tách reconstruction sang fold khác.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát trên validation | Thử nghiệm tiếp theo | Điều phải kiểm tra trước |
| --- | --- | --- |
| Sentence tốt nhưng word kém | Thử char features, phân loại kiểu reasoning | Tăng semantic encoder có thể không giải quyết letter composition. |
| Điểm random split quá cao | Kiểm tra puzzle family/reconstruction overlap | Đổi split trước khi kết luận model có lateral reasoning. |
| Temperature tăng mà điểm giảm | Giữ deterministic baseline, so nhiều runs | Sampling diversity không tự đồng nghĩa reasoning tốt hơn. |

<div class="decision-note"><strong>Quy tắc dừng:</strong> chỉ giữ nâng cấp khi gain lặp lại trên validation hợp lệ và nằm trong ngân sách. Nếu metric/coverage/mapping đang sai, sửa chúng trước khi tăng model. Các dấu hiệu trên là chẩn đoán đề xuất, không chứng minh quan hệ nhân quả.</div>

### Block cần dùng lại

Dùng `MultipleChoiceHead` ở Task 5 với tensor `[B,K,D]`. Word Puzzle có thể thêm char encoder; ablate riêng với cùng scorer và cùng puzzle-family split.

## Task 10. Emotion flip: một feature nhỏ có thể thắng model lớn {#task-10}

**Tensor / task contract:** Track B: full conversation + supplied emotion labels → trigger utterances; F1.

**Ví dụ minh họa:** Các utterances có emotion sẵn; task tìm trigger, khác track A phải đoán emotion từ text.

**Track chọn:** B/Hinglish Emotion Flip Reasoning. Emotion labels có sẵn trong input; mục tiêu là trigger utterances. Đừng nhầm với track A phải tự đoán emotion từ text. [[270] Paper](https://aclanthology.org/2024.semeval-1.270/)

**TW-NLP:** XGBoost trên cửa sổ 4 emotion IDs, scale_pos_weight=1.08. Code công khai thực tế lấy emotion hiện tại và 3 lượt phía sau, pad ở cuối. Không dùng text embeddings ở nhánh thắng B. Nhánh MBERT→BiLSTM→fusion là mô hình khác cho A, đứng hạng 6. [[48] Paper](https://aclanthology.org/2024.semeval-1.48/)

**Innovators:** đối chiếu hai rules: phát hiện lần emotion flip cuối của mỗi speaker và đánh dấu lượt áp chót. Rule áp chót giảm false positives; nhóm đạt F1 ~0.79, hạng 2 ở B. Đây là dấu hiệu cấu trúc dữ liệu mạnh, không chứng minh đã hiểu quan hệ nhân quả hội thoại. [[93] Paper](https://aclanthology.org/2024.semeval-1.93/)

<figure><img alt="Hình cắt: TW-NLP Figure 2, PDF trang 4. Emotion feature encoding → XGBoost → trigger prediction." src="../../research/semeval2024/figures/t10-xgboost.png"/><figcaption>Hình cắt: TW-NLP Figure 2, PDF trang 4. Emotion feature encoding → XGBoost → trigger prediction. <a href="https://aclanthology.org/2024.semeval-1.48.pdf#page=4">Mở PDF gốc · trang 4</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

| Điều cần kiểm tra trước model neural | Lý do |
| --- | --- |
| Vị trí tương đối, áp chót, khoảng cách đến lượt cuối | Dataset có thể mang bias khi cắt episode |
| Emotion input là gold hay predicted? | Gold giúp rất nhiều và chỉ được dùng nếu đề cung cấp |
| Có toàn hội thoại hay online streaming? | Cửa sổ có tương lai chỉ hợp lệ ở setting offline |
| Cùng utterance xuất hiện ở nhiều episode không? | Group split để tránh lặp nội dung giữa train/dev |

### Liên hệ thí nghiệm BiLSTM của bạn

Nhánh A của cùng đội: MBERT tạo token features, BiLSTM thêm context, concat với features gốc rồi pool/classify. Nó giúp hình dung residual feature fusion, nhưng không lấy chiến thắng XGBoost ở B để chứng minh nhánh hybrid ở A mạnh hơn Transformer thuần.

### Kiến trúc nâng từng bước

<div class="architecture-ladder">
<div class="architecture-stage"><span class="stage-id">A0 / ĐỀ XUẤT</span><h4>Position rule</h4><div class="stage-flow">always-negative / penultimate → trigger</div><p>Đo precision/recall theo độ dài để thấy shortcut.</p></div>
<div class="architecture-stage"><span class="stage-id">A1 / ĐỀ XUẤT</span><h4>Emotion-window tree</h4><div class="stage-flow">4 emotion IDs → XGBoost → trigger</div><p>Code TW-NLP có current + future context; chỉ dùng ở setting offline.</p></div>
<div class="architecture-stage"><span class="stage-id">A2 / ĐỀ XUẤT</span><h4>Feature extension</h4><div class="stage-flow">position + same-speaker + emotion window → tree</div><p>Thêm một nhóm feature mỗi lần; kiểm tra group split.</p></div>
<div class="architecture-stage"><span class="stage-id">A3 / ĐỀ XUẤT</span><h4>Text / hybrid model</h4><div class="stage-flow">text encoder + emotion features → trigger head</div><p>Chỉ thêm khi feature-only thiếu tín hiệu; giữ tree làm đối chứng.</p></div>
</div>

### Khi nào nên đổi hướng?

| Quan sát trên validation | Thử nghiệm tiếp theo | Điều phải kiểm tra trước |
| --- | --- | --- |
| Rule vị trí đã gần model neural | Phân tích cách cắt episode và độ dài | Ưu tiên chống shortcut trước khi tăng depth. |
| Offline tốt nhưng streaming không dùng được | Bỏ future window, train causal alternative | Đổi input contract; không báo cùng điều kiện đánh giá. |
| Đổi emotion gold sang predicted thì điểm giảm | Đo lỗi lan truyền từ emotion recognition | Không lấy điểm gold-input làm kỳ vọng end-to-end. |

<div class="decision-note"><strong>Quy tắc dừng:</strong> chỉ giữ nâng cấp khi gain lặp lại trên validation hợp lệ và nằm trong ngân sách. Nếu metric/coverage/mapping đang sai, sửa chúng trước khi tăng model. Các dấu hiệu trên là chẩn đoán đề xuất, không chứng minh quan hệ nhân quả.</div>

### Code minh họa: Emotion window và rule vị trí: baseline không đọc text

Tự viết ngắn theo TW-NLP/Innovators. Code TW-NLP thật dùng emotions[i:i+4], tức có ngữ cảnh phía sau, không phải 4 lượt lịch sử. Chỉ dùng khi đề cung cấp emotion và toàn hội thoại. Rule áp chót là shortcut của dataset, phải kiểm định trên split độc lập.

```python
def emotion_windows(emotions, width=4, pad=-1):
    e = list(emotions) + [pad] * (width-1)
    return np.asarray([e[i:i+width] for i in range(len(emotions))])

def penultimate_rule(n_utterances):
    y = np.zeros(n_utterances, dtype=int)
    if n_utterances >= 2:
        y[n_utterances-2] = 1
    return y

print(emotion_windows([1, 1, 3], width=4))
print(penultimate_rule(5))
```

### Nhánh hybrid thuộc track A, không phải winning track B

<figure><img alt="Hình cắt: TW-NLP Figure 1, PDF trang 3. Nhánh ERC/track A, hạng 6; không phải winning XGBoost của track B." src="../../research/semeval2024/figures/t10-twnlp.png"/><figcaption>Hình cắt: TW-NLP Figure 1, PDF trang 3. Nhánh ERC/track A, hạng 6; không phải winning XGBoost của track B. <a href="https://aclanthology.org/2024.semeval-1.48.pdf#page=3">Mở PDF gốc · trang 3</a><span class="figure-hint">Bấm hình để phóng to · Esc để đóng</span></figcaption></figure>

Ảnh này là MBERT → BiLSTM → concat features → pooling → classifier của nhánh emotion recognition/track A (hạng 6). Không lấy chiến thắng XGBoost của track B để chứng minh hybrid này thắng Transformer thuần.

## Review code gốc và giới hạn tái lập {#code-audit}

| Repo / vị trí đã đọc | Block quan trọng | Điểm cần chú ý khi dùng |
| --- | --- | --- |
| AAdaM train_ft.py:114,128,139,141 | CrossEncoder; fit augmented → reload → fit original | Hai stage khác trộn mọi dữ liệu vào một loader; repo còn dependency cần kiểm tra |
| AAdaM eval_adapter.py:119 | Stack(language_adapter, task_adapter) | Đổi adapter ngôn ngữ khi transfer, giữ task adapter |
| AIpom transformer_baseline.py:88-95 | Copy word labels xuống mọi subword; giữ word mapping | MAE cuối theo từ; pad/special tokens cần ignore |
| AIpom transformer_baseline.py:267,327 | Metric trong repo; freeze encoder bottom 12 | Dev metric token-level khác đơn vị output word-level |
| AIpom postprocess_llm.py:27,75 | Longest common contiguous span; thêm BREAK | Không phải longest common subsequence; phải giữ word index |
| TW-NLP task2/code/run.py:18-31,85 | Future emotion window; XGBClassifier | Không phải historical window; dùng được vì setting có cả hội thoại |
| YNU Task7 instruction_tuning_nquad.py:94,97-139 | Target letter + numeral; parse output | Nhánh else biến output lỗi thành D, cần parser riêng |

Các số dòng tham chiếu snapshot public đọc ngày 03/12/2026. Link đầy đủ ở bibliography và trong notebook. Đây là đọc mã nguồn và kiểm tra tĩnh, không phải đã chạy lại repo hoặc tái lập leaderboard. Repo HE chỉ có README; các phần không có mã đã được đánh dấu là mô tả từ paper.

YNU Task 7: parser bản công khai đẩy mọi output không bắt đầu A/B/C sang D. Cần đánh dấu output không hợp lệ riêng; thay parser không phải một kỹ thuật tăng chất lượng model.

### Một lỗi triển khai cụ thể ở AIpom

Trong postprocess_llm.py, nhánh train chọn cột label_predicted, chỉ rename text_deberta thành text, rồi lại ghi cột label. Trên dữ liệu đi đúng nhánh này, pandas sẽ báo thiếu cột label. Sửa tên cột lúc ghi file; ngoài ra quyết định pseudo-label hay gold label phải khớp nhánh ablation đang tái lập.

```python
# Educational correction of the column-name mismatch:
df_json = df[['id', 'label_predicted', 'text_deberta']].rename(
    columns={'label_predicted': 'label', 'text_deberta': 'text'})
df_json[['id', 'text', 'label']].to_json(
    output_path, orient='records', lines=True)
```

Đây là nhận xét tĩnh từ code công khai; không chạy pipeline GPU của tác giả để xác nhận toàn bộ đường đi. Thêm kiểm tra schema đầu vào và đơn vị metric trước khi tốn thời gian train.

---

## Kinh nghiệm dùng trong phòng thi

| Bài học | Nguồn minh họa | Hành động thực tế |
| --- | --- | --- |
| Formulation trước architecture | JN666; HW-TSC Task 5 | Giữ model, chỉ thay cách ghép input để đo gain |
| Ensemble có thể giảm điểm | NRK; AIpom | Giữ best single, đo từng model thêm vào |
| Bigger/more data không luôn tốt | YNU NQuAD; Lisbon NLI | So dữ liệu chất lượng với synthetic nhiều hơn |
| CRF không mặc định hợp mọi tagging | TM-TREK | Thử cấu trúc decode theo task; boundary có một lần đổi |
| Auxiliary loss cần đúng bottleneck | Samsung; FZI-WIM | Đo oracle vs predicted intermediate labels |
| Metric đơn vị phải đúng | AIpom boundary | Word-level MAE ngay từ chọn checkpoint |
| Một modality có thể đủ mạnh | HierarchyEverywhere | Luôn text-only/image-only trước fusion |
| Feature/rule có thể là baseline rất mạnh | TW-NLP; Innovators | Train cây và rule trước khi dựng model lớn |

**Thứ tự học đề xuất:** 7 → 8 → 4 → 3 → 1 → 10; sau đó 2 và 6 để học robustness/stacking. Task 5 và 9 đáng đọc formulation và evaluation, nhưng phần thắng phụ thuộc kiến thức/pretraining/API nên ít phù hợp hơn với buổi from-scratch ngắn.

**Cách chạy ablation công bằng:** cùng split, tokenizer, seed và ngân sách; mỗi lần đổi một yếu tố; chọn bằng dev; test một lần sau khi chốt; báo cả số tham số và thời gian. Khi tăng capacity bằng BiLSTM, thêm đối chứng MLP/residual có số tham số tương đương. Những quy tắc này là đề xuất thực hành của mình, không phải các đội đều đã kiểm soát đầy đủ.

---

## Nguồn và credit hình {#sources}

Mỗi URL ACL mở trang paper, có nút PDF. Số trong ngoặc vuông là suffix của Anthology ID 2024.semeval-1. Các hình trong tài liệu chỉ là vùng hình được cắt từ PDF gốc để phục vụ review; credit thuộc tác giả, nguồn và trang đặt ngay dưới hình.

**[272]** SemEval Task 1: Semantic Textual Relatedness for African and Asian Languages  
<https://aclanthology.org/2024.semeval-1.272/>

**[114]** AAdaM at SemEval-2024 Task 1: Augmentation and Adaptation for Multilingual Semantic Textual Relatedness  
<https://aclanthology.org/2024.semeval-1.114/>

**[13]** NRK at SemEval-2024 Task 1: Semantic Textual Relatedness through Domain Adaptation and Ensemble Learning on BERT-based models  
<https://aclanthology.org/2024.semeval-1.13/>

**[271]** SemEval-2024 Task 2: Safe Biomedical Natural Language Inference for Clinical Trials  
<https://aclanthology.org/2024.semeval-1.271/>

**[184]** FZI-WIM at SemEval-2024 Task 2: Self-Consistent CoT for Complex NLI in Biomedical Domain  
<https://aclanthology.org/2024.semeval-1.184/>

**[185]** Lisbon Computational Linguists at SemEval-2024 Task 2: Using a Mistral-7B Model and Data Augmentation  
<https://aclanthology.org/2024.semeval-1.185/>

**[277]** SemEval-2024 Task 3: Multimodal Emotion Cause Analysis in Conversations  
<https://aclanthology.org/2024.semeval-1.277/>

**[81]** Samsung Research China-Beijing at SemEval-2024 Task 3: A multi-stage framework for Emotion-Cause Pair Extraction in Conversations  
<https://aclanthology.org/2024.semeval-1.81/>

**[226]** NUS-Emo at SemEval-2024 Task 3: Instruction-Tuning LLM for Multimodal Emotion-Cause Analysis in Conversations  
<https://aclanthology.org/2024.semeval-1.226/>

**[275]** SemEval-2024 Task 4: Multilingual Detection of Persuasion Techniques in Memes  
<https://aclanthology.org/2024.semeval-1.275/>

**[247]** HierarchyEverywhere at SemEval-2024 Task 4: Detection of Persuasion Techniques in Memes Using Hierarchical Text Classifier  
<https://aclanthology.org/2024.semeval-1.247/>

**[262]** NLPNCHU at SemEval-2024 Task 4: A Comparison of MDHC Strategy and In-domain Pre-training for Multilingual Detection of Persuasion Techniques in Memes  
<https://aclanthology.org/2024.semeval-1.262/>

**[276]** SemEval-2024 Task 5: Argument Reasoning in Civil Procedure  
<https://aclanthology.org/2024.semeval-1.276/>

**[255]** HW-TSC at SemEval-2024 Task 5: Self-Eval? A Confident LLM System for Auto Prediction and Evaluation for the Legal Argument Reasoning Task  
<https://aclanthology.org/2024.semeval-1.255/>

**[144]** MAINDZ at SemEval-2024 Task 5: CLUEDO - Choosing Legal oUtcome by Explaining Decision through Oversight  
<https://aclanthology.org/2024.semeval-1.144/>

**[273]** SemEval-2024 Task 6: SHROOM, a Shared-task on Hallucinations and Related Observable Overgeneration Mistakes  
<https://aclanthology.org/2024.semeval-1.273/>

**[191]** HaRMoNEE at SemEval-2024 Task 6: Tuning-based Approaches to Hallucination Recognition  
<https://aclanthology.org/2024.semeval-1.191/>

**[52]** Halu-NLP at SemEval-2024 Task 6: MetaCheckGPT - A Multi-task Hallucination Detection using LLM uncertainty and meta-models  
<https://aclanthology.org/2024.semeval-1.52/>

**[213]** SemEval-2024 Task 7: Numeral-Aware Language Understanding and Generation  
<https://aclanthology.org/2024.semeval-1.213/>

**[141]** YNU-HPCC at SemEval-2024 Task 7: Instruction Fine-tuning Models for Numerical Understanding and Generation  
<https://aclanthology.org/2024.semeval-1.141/>

**[76]** JN666 at SemEval-2024 Task 7: NumEval: Numeral-Aware Language Understanding and Generation  
<https://aclanthology.org/2024.semeval-1.76/>

**[279]** SemEval-2024 Task 8: Multidomain, Multimodel and Multilingual Machine-Generated Text Detection  
<https://aclanthology.org/2024.semeval-1.279/>

**[102]** TM-TREK at SemEval-2024 Task 8: Towards LLM-Based Automatic Boundary Detection for Human-Machine Mixed Text  
<https://aclanthology.org/2024.semeval-1.102/>

**[238]** AIpom at SemEval-2024 Task 8: Detecting AI-produced Outputs in M4  
<https://aclanthology.org/2024.semeval-1.238/>

**[274]** SemEval-2024 Task 9: BRAINTEASER: A Novel Task Defying Common Sense  
<https://aclanthology.org/2024.semeval-1.274/>

**[31]** Abdelhak at SemEval-2024 Task 9: Decoding Brainteasers, The Efficacy of Dedicated Models Versus ChatGPT  
<https://aclanthology.org/2024.semeval-1.31/>

**[234]** HW-TSC at SemEval-2024 Task 9: Exploring Prompt Engineering Strategies for Brain Teaser Puzzles Through LLMs  
<https://aclanthology.org/2024.semeval-1.234/>

**[270]** SemEval 2024 - Task 10: Emotion Discovery and Reasoning its Flip in Conversation (EDiReF)  
<https://aclanthology.org/2024.semeval-1.270/>

**[48]** TW-NLP at SemEval-2024 Task10: Emotion Recognition and Emotion Reversal Inference in Multi-Party Dialogues.  
<https://aclanthology.org/2024.semeval-1.48/>

**[93]** Innovators at SemEval-2024 Task 10: Revolutionizing Emotion Recognition and Flip Analysis in Code-Mixed Texts  
<https://aclanthology.org/2024.semeval-1.93/>

### Code đã kiểm tra trực tiếp

<https://github.com/uds-lsv/AAdaM/blob/master/train_ft.py>

<https://github.com/uds-lsv/AAdaM/blob/master/eval_adapter.py>

<https://github.com/25icecreamflavors/AIpom/blob/main/transformer_baseline.py>

<https://github.com/25icecreamflavors/AIpom/blob/main/postprocess_llm.py>

<https://github.com/TW-NLP/SemEval2024-Task10/blob/main/task2/code/run.py>

<https://github.com/ChenKy23/semeval2024-Task7/blob/main/subtask2/instruction_tuning_nquad.py>

[Task 4 official test leaderboard](https://propaganda.math.unipd.it/semeval2024task4/SemEval2024task4_test.html)  
[Repo HE: kiểm tra tình trạng code công khai](https://github.com/language-ml/SemEval-2024-Task-4/tree/main)

**Phạm vi kiểm chứng:** code trong bài là minh họa cơ chế và code review; không có leaderboard score được gán cho lần chạy của repo này. NumPy/sklearn đã được kiểm tra logic ở bản gốc; các neural block chưa được train để reproduce paper. Website có kiểm tra navigation, link, ảnh, search và build deterministic riêng.
