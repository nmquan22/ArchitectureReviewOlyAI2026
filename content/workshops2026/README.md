# NLP workshops 2026: từ baseline nhỏ tới thí nghiệm có lý do

Ba workshop, ba bài thực hành khác nhau: **BEA — hồi quy độ khó từ**, **W-NUT — chuẩn hóa văn bản nhiễu**, **VarDial — nhận diện phương ngữ**. Mỗi bài có thể bắt đầu bằng CPU và phát triển trên một GPU. Bạn đọc toàn bộ hướng dẫn, hình và code ngay tại đây.

> Tra nguồn ngày **03/12/2026**. Các bảng “Paper đã đo” ghi đúng tập dữ liệu và điều kiện. Các bước “Thực hành đề xuất” là thiết kế cho Olympic AI; sanity run CPU của repo được ghi riêng, chưa đo các nâng cấp neural trên GPU. Closed track cho phép pretrained không có nghĩa là phù hợp quy định train từ đầu của một đề Olympic.

<div class="workshop-grid">
<a class="workshop-card" href="#workshop-bea"><span>BEA · ACL · 03–04/07/2026</span><strong>Độ khó từ cho người học</strong><p>Ridge → feature tương tác → CharCNN → fusion OOF. Học regression, chống leakage và chọn feature.</p><em>Ưu tiên: dễ xây baseline nhất</em></a>
<a class="workshop-card" href="#workshop-wnut"><span>W-NUT · EMNLP · 28/10/2026</span><strong>Chuẩn hóa văn bản nhiễu</strong><p>Từ điển MFR → cổng sửa → character seq2seq → ngữ cảnh. Có nhánh dữ liệu tiếng Việt.</p><em>Ưu tiên: gần bài NLP tiếng Việt</em></a>
<a class="workshop-card" href="#workshop-vardial"><span>VarDial · EACL · 29/03/2026</span><strong>Nhận diện phương ngữ</strong><p>Char TF-IDF → word + char → cân bằng lớp → CharCNN + BiLSTM → fusion. Học domain shift.</p><em>Ưu tiên: ablation rẻ, dễ phân tích</em></a>
</div>

## Chọn bài theo kỹ năng cần ôn {#selection}

| Workshop 2026 | Hợp đồng bài toán | Điểm đáng học | Ngân sách thực hành đề xuất | Nguồn năm / chương trình |
| --- | --- | --- | --- | --- |
| BEA, lần 21 | Từ tiếng Anh + thông tin L1 → một số GLMM | Feature engineering, hồi quy, OOF, calibration | CPU baseline; CharCNN dưới 1M tham số; tối đa 3 cấu hình chính | [BEA](https://sig-edu.org/bea/2026/) · [Task chính thức](https://www.britishcouncil.org/data-science-and-insights/bea2026st) |
| W-NUT, lần 11 | Mỗi vị trí token nhiễu → chuỗi chuẩn hóa, có thể rỗng/nhiều từ | Copy bias, lỗi sửa quá tay, teacher forcing, ERR | MFR trên CPU; character Transformer khoảng 1–3M tùy vocab | [W-NUT](https://noisy-text.github.io/2026/) · [MultiLexNorm2026](https://noisy-text.github.io/2026/multi-lexnorm.html) |
| VarDial, lần 13 | Đoạn văn → nhãn phương ngữ | Char n-gram, nhãn hiếm, domain shift, chống rò bài viết | Linear SVM CPU; neural dưới 5M với vocab từ 20k | [Chương trình](https://sites.google.com/view/vardial-2026/program) · [Proceedings](https://aclanthology.org/volumes/2026.vardial-1/) |

**Cách đọc một bước:** đầu tiên xem lỗi nào kích hoạt việc sửa; sau đó xem đầu vào/đầu ra và module thay đổi; cuối cùng xem thí nghiệm đối chứng. Chỉ giữ thay đổi nếu metric mục tiêu tốt hơn trên cùng split, và lợi ích còn tồn tại khi kiểm tra nhóm lỗi liên quan. Tên bước mô tả việc cần làm, không dùng mã A0/A1.

**Chạy code:** clone repo rồi cài `python -m pip install -r requirements-workshops2026.txt`. Đọc/chạy từng chương độc lập từ root repo để import các module minh họa. Các cell CPU tạo baseline; các cell training step cần batch từ collate theo tensor contract đã ghi. Chuẩn bị dữ liệu trước khi vào môi trường thi offline.

**Giới hạn lựa chọn:** tập trung vào track hoặc research paper có cơ chế chuyển được sang mô hình nhỏ. VarDial có shared task AMIYA thiên về LLM; bài này chọn nghiên cứu dialect identification. Paper nghiên cứu của W-NUT được đọc để học ablation, không được gắn nhãn winner MultiLexNorm2026. Không suy ra giải nhất/nhì từ thứ tự paper hoặc danh hiệu best paper.

## BEA 2026 — Dự đoán độ khó từ: feature tốt trước, neural sau {#workshop-bea}

### Bài toán, dữ liệu và baseline phải thắng

Input ví dụ tự tạo: `en_target_word="house"`, `L1="es"`, từ gợi ý tiếng Tây Ban Nha, clue và câu ngữ cảnh. Output là **một số thực GLMM**, không phải nhãn CEFR. Điểm cao hơn biểu thị từ **dễ hơn** trong thang này; đừng đảo chiều khi vẽ lỗi.

[Task và dữ liệu chính thức](https://github.com/britishcouncil/bea2026st): 6.091 / 677 / 748 mục từ cho train/dev/test **mỗi L1**; ba L1 là ES, DE, CN. Metric xếp hạng: RMSE giảm là tốt; Pearson chỉ là metric bổ sung. Dữ liệu CC BY-NC 4.0. Closed track cấm LLM và cấm gộp dữ liệu giữa các L1, nhưng cho phép encoder pretrained và nguồn feature công khai. Bài scratch bên dưới dùng một L1, từ vựng và thống kê fit trên train; không tải encoder. [Quy định và dữ liệu](https://www.britishcouncil.org/data-science-and-insights/bea2026st).

**Paper / thứ hạng.** Glite đứng đầu closed ở cả ba L1. RMSE ES/DE/CN lần lượt **0,903 / 0,885 / 0,776**; đội khác tốt thứ hai là uogal/uogal/Sakura: **0,975 / 0,903 / 0,816**. Đây là so sánh theo đội tốt nhất, không phải ba run của Glite được gọi thành winner và runner-up. [Findings, Table 2](https://aclanthology.org/2026.bea-1.65/).

<figure><img src="../../research/workshops2026/figures/bea-system.png" alt="Sơ đồ Glite: feature families đi qua lựa chọn feature rồi CatBoost riêng từng L1"><figcaption>Glite, Figure 1, <a href="https://aclanthology.org/2026.bea-1.77.pdf#page=4">PDF trang 4</a>. Hình mô tả cả closed lẫn open: các ô LLM không thuộc pipeline scratch dưới đây. Đọc phần cần học là lựa chọn feature, OOF và fusion theo L1.<span class="figure-hint">Bấm hình để phóng to.</span></figcaption></figure>

### Paper đã đo: học cách thu hẹp hệ thống

Glite dùng CatBoost theo L1; dự đoán OOF đi vào như feature; RFE chọn feature trong nested CV. Bảng sau là **closed-track K-fold**, không phải điểm test ở trên. [Glite](https://aclanthology.org/2026.bea-1.77/).

| Cấu hình paper | Số feature ES / DE / CN | RMSE trung bình K-fold |
| --- | --- | --- |
| Bộ gọn qua RFE | 29 / 49 / 30 | 0,882 |
| Bỏ XLM-R-XL | 30 / 36 / 33 | 0,880 |
| Bộ nhiều feature | 50 / 100 / 150 | 0,885 |

**Kinh nghiệm paper:** feature nhiều không tự động tốt; CatBoost đơn giản cạnh tranh được stacking. Tác giả ghi nhận một phiên bản rò target bị loại và phải dựng lại artefact. Chi tiết open-track về lợi ích LLM không phải bằng chứng cho CharCNN scratch. [Glite, §§7.2–7.3](https://aclanthology.org/2026.bea-1.77/).

<figure><img src="../../research/workshops2026/figures/bea-selection.png" alt="Table 5 của Glite: ba lựa chọn feature closed track và K-fold RMSE"><figcaption>Glite, Table 5, <a href="https://aclanthology.org/2026.bea-1.77.pdf#page=12">PDF trang 12</a>. Chênh lệch nhỏ nên cần đối chứng ổn định, không coi đây là kết luận mọi bộ feature gọn đều thắng.<span class="figure-hint">Bấm hình để phóng to.</span></figcaption></figure>

### Bước 1 — Chốt split theo item và dựng Ridge ký tự {#bea-split}

**Vì sao bắt đầu ở đây:** vài nghìn từ quá ít để kỳ vọng attention học hết quan hệ hình thái. Char n-gram chia sẻ hậu tố/tiền tố giữa các từ, còn mean baseline phát hiện ngay target hoặc evaluator sai.

**Sửa gì:** mỗi L1 chạy một pipeline. `word[B] → TF-IDF char 2–5 [B,F] → Ridge → score[B]`. Chỉ fit vectorizer trên train. Không lowercase hoặc chuẩn hóa target một cách ngầm định; lưu cấu hình. Không đưa `item_id` vào feature số.

**Cell 1 — Đọc đúng dữ liệu và kiểm tra thang điểm.** Chạy các cell BEA theo thứ tự; cần `pandas`, `numpy`, `scikit-learn`, `scipy`, `torch` cho các cell neural sau. Code tự viết cho bài học.

```python
import io
from urllib.request import urlopen
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

BEA_REV = "71010c7209f6b00ff29017a810fade9d78fe9578"
base = f"https://raw.githubusercontent.com/britishcouncil/bea2026st/{BEA_REV}"
def load_bea(split, l1="es"):
    url = f"{base}/data/{split}/{l1}/kvl_shared_task_{l1}_{split}.csv"
    return pd.read_csv(io.BytesIO(urlopen(url).read()))

train, valid = load_bea("train"), load_bea("dev")
assert set(train.item_id).isdisjoint(valid.item_id)
assert train.L1.nunique() == valid.L1.nunique() == 1
assert train.GLMM_score.notna().all()
print(train[["en_target_word", "GLMM_score"]].head())
```

**Cell 2 — Hai baseline có checkpoint nhỏ gọn.** `alpha` chọn bằng dev; sau khi chốt cấu hình mới đánh giá test một lần. Lưu cả pipeline bằng joblib để inference không refit IDF.

```python
word_model = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                    lowercase=False, min_df=2, sublinear_tf=True),
    Ridge(alpha=10.0, solver="lsqr"),
)
word_model.fit(train.en_target_word, train.GLMM_score)
pred_word = word_model.predict(valid.en_target_word)
pred_mean = np.full(len(valid), train.GLMM_score.mean())
for name, pred in [("train mean", pred_mean), ("char Ridge", pred_word)]:
    print(name, root_mean_squared_error(valid.GLMM_score, pred))
```

**Đối chứng / quyết định:** giữ split và target; thử `alpha∈{1,10,100}` thay vì đổi cả architecture. Nếu Ridge không hơn mean, xem từ rỗng, split, target và thống kê từ trùng trước. Nếu RMSE giảm nhưng Pearson đứng yên, mô hình có thể đang sửa scale chứ chưa học thứ hạng tốt hơn.

### Bước 2 — Thêm feature về clue và tương đồng với L1 {#bea-features}

**Lỗi kích hoạt:** hai từ có hậu tố gần nhau nhưng clue có mức mơ hồ khác nhau; một từ gần mặt chữ với bản dịch L1 có thể dễ đoán hơn. Đây là giả thuyết cần đo riêng cho ES, DE và CN.

**Thay đổi:** tạo nhánh số `[B,8]`: độ dài từ, tỷ lệ nguyên âm, ký tự lặp, độ dài clue, số ứng viên train khớp chữ đầu/độ dài, tương đồng mặt chữ với bản dịch, độ dài context, tỷ lệ độ dài bản dịch/từ. `StandardScaler → Ridge` chạy riêng trước khi fusion. Tần suất xuất hiện trong danh sách mục từ không phải tần suất sử dụng trong đời thực; không đặt tên feature đó là corpus frequency.

**Cell 3 — Feature không nhìn validation labels.** Khi chạy CV, tạo lại `candidates` trong từng fold. `SequenceMatcher` chỉ là độ giống chuỗi, không phải bộ đo cognate/ngữ nghĩa, đặc biệt yếu với CN.

```python
from collections import Counter
from difflib import SequenceMatcher
from sklearn.preprocessing import StandardScaler

def fit_candidates(frame):
    return Counter((str(w)[:1].lower(), len(str(w)))
                   for w in frame.en_target_word)

def numeric_features(frame, candidates):
    rows = []
    for row in frame.fillna("").to_dict("records"):
        w = str(row["en_target_word"])
        clue = str(row["en_target_clue"])
        l1word = str(row["L1_source_word"])
        context = str(row["L1_context"])
        n = max(len(w), 1)
        rows.append([
            np.log1p(n), sum(c.lower() in "aeiou" for c in w) / n,
            (len(w) - len(set(w))) / n, np.log1p(len(clue)),
            np.log1p(candidates[(w[:1].lower(), len(w))]),
            SequenceMatcher(None, w.lower(), l1word.lower()).ratio(),
            np.log1p(len(context)), len(l1word) / n,
        ])
    return np.asarray(rows, dtype="float32")

candidates = fit_candidates(train)
x_train = numeric_features(train, candidates)
x_valid = numeric_features(valid, candidates)
number_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
number_model.fit(x_train, train.GLMM_score)
pred_number = number_model.predict(x_valid)
print("numeric RMSE", root_mean_squared_error(valid.GLMM_score, pred_number))
```

**Ablation bắt buộc:** so char-only, numeric-only và fusion; sau đó bỏ từng nhóm clue / L1 / độ dài. Đừng thêm 30 feature cùng lúc. Nếu L1 similarity chỉ giúp ES nhưng gây nhiễu CN, dùng cấu hình riêng thay vì ép một công thức chung. Việc trộn label L1 để tăng mẫu không hợp lệ với closed track.

### Bước 3 — CharCNN học hình thái rồi ghép nhánh số {#bea-neural}

**Lỗi kích hoạt:** Ridge ký tự không mô tả tốt tương tác giữa cụm ký tự và feature số; residual còn tập trung ở từ dài hoặc mẫu chính tả hiếm. Nếu không thấy nhóm lỗi này, chưa cần neural.

**Sửa module và tensor:** `char_ids[B,L] → Embedding(64) → Conv1d k=1,3,5, mỗi nhánh 64 → masked max → [B,192]`; nhánh số `[B,8] → Linear(32) → GELU`; concat `[B,224] → MLP(64) → [B]`. Head cuối **không sigmoid** vì GLMM không nằm trong [0,1]. Kiến trúc tự vẽ bên dưới là bản scratch đề xuất.

<figure class="teaching-figure"><img src="../../research/workshops2026/diagrams/bea.svg" alt="Nhánh CharCNN 192 chiều kết hợp nhánh số 32 chiều qua concat và đầu hồi quy"><figcaption>Sơ đồ tự vẽ: nhánh char và numeric chỉ gặp nhau trước head hồi quy. Không phải Figure 1 của winner.<span class="figure-hint">Bấm hình để phóng to.</span></figcaption></figure>

**Cell 4 — Dùng module nhỏ và loss.** Chạy từ root repo, hoặc copy class từ mục “Các module neural” cuối trang. Từ điển ký tự fit trên train: PAD=0, UNK=1; không cắt mất toàn bộ từ. Chuẩn hóa số bằng scaler fit trên train rồi chuyển sang float32. `char_ids`, `numeric` và `target` do collate tạo; đoạn này là một training step, không phải full trainer.

```python
import torch
from torch.nn import functional as F
from examples.workshops2026.neural import DifficultyRegressor

def difficulty_step(model, batch, optimizer):
    model.train()
    prediction = model(batch["char_ids"], batch["numeric"])
    loss = F.mse_loss(prediction, batch["target"].float())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()

# model = DifficultyRegressor(char_vocab_size, numeric_features=8)
# optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
```

**Đối chứng:** char-only head đối với char+numeric, cùng seed/số epoch/batch; early stop theo **dev RMSE**, không theo Pearson. So MSE với Huber chỉ khi residual có ngoại lệ rõ ràng. Nếu Huber tăng Pearson nhưng RMSE xấu đi, không giữ khi bài chấm RMSE. Lưu scaler và vocab cạnh state_dict.

### Bước 4 — Fusion dự đoán khác lỗi, dùng OOF khi học trọng số {#bea-fusion}

**Vì sao:** Ridge và CharCNN có thể cùng khá tốt nhưng sai ở hai nhóm từ khác nhau. So tương quan residual trước: `e_ridge=pred-y`, `e_cnn=pred-y`. Nếu gần như đồng nhất, ensemble khó mang lại nhiều lợi ích.

**Sửa gì:** ưu tiên weighted average một hệ số. Nếu muốn model meta, tạo dự đoán out-of-fold cho train rồi mới fit Ridge/CatBoost trên `[B,2]`. Không fit meta bằng prediction trên chính mẫu mà base model đã được học. Bảng đầy đủ nhiều feature của paper không phải giấy phép dùng in-sample stacking.

**Cell 5 — Tạo OOF cho hai baseline CPU.** Fold nào cũng fit lại vectorizer, scaler và thống kê ứng viên. Đây là training set của meta-model; dự đoán validation của base models được tạo từ full train, không từ validation labels.

```python
from sklearn.model_selection import KFold
from sklearn.base import clone

oof = np.zeros((len(train), 2), dtype="float64")
for fit_ids, hold_ids in KFold(5, shuffle=True, random_state=42).split(train):
    fit, hold = train.iloc[fit_ids], train.iloc[hold_ids]
    char_fold = clone(word_model).fit(fit.en_target_word, fit.GLMM_score)
    fold_candidates = fit_candidates(fit)
    numeric_fold = clone(number_model).fit(
        numeric_features(fit, fold_candidates), fit.GLMM_score)
    oof[hold_ids, 0] = char_fold.predict(hold.en_target_word)
    oof[hold_ids, 1] = numeric_fold.predict(numeric_features(hold, fold_candidates))

meta = Ridge(alpha=10.0).fit(oof, train.GLMM_score)
pred_fused = meta.predict(np.column_stack([pred_word, pred_number]))
print("OOF fusion dev RMSE", root_mean_squared_error(valid.GLMM_score, pred_fused))
```

**Khi dừng hoặc đổi hướng:** fusion không hơn base tốt nhất qua hai seed/split phụ thì quay lại base đó. Prediction bị co về mean: vẽ bin residual theo gold chỉ để chẩn đoán, sau đó hiệu chỉnh tuyến tính bằng OOF, không bằng test. Một feature làm điểm nhảy bất thường: truy lineage theo item/fold; kiểm tra có dùng target, difficulty-derived text, hoặc thống kê chứa holdout hay không.

### Sổ ablation BEA trong 5 giờ {#bea-plan}

| Thời gian đề xuất | Chạy gì, chỉ thay một yếu tố | Đo và quan sát | Điểm chuyển hướng |
| --- | --- | --- | --- |
| 0–40 phút | Mean và char Ridge, cùng ES dev | RMSE, lỗi join ID, từ trùng, target scale | Chưa thắng mean: sửa contract |
| 40–90 phút | Numeric riêng, fusion OOF | RMSE từng nhóm độ dài/clue | Feature vô ích: bỏ nhánh đó |
| 90–180 phút | CharCNN-only rồi CharCNN+numeric | Dev RMSE, gap train/dev, tham số/giây mỗi epoch | Overfit nhanh: giảm capacity/dropout, giữ Ridge |
| 180–240 phút | Một lần late fusion với base tốt nhất | Residual correlation và chênh RMSE | Không lợi: không tăng số model |
| 240–300 phút | Seed kiểm tra, artifact, inference và evaluator | Một prediction cho mỗi item_id; không thiếu/nhân bản | Khóa cấu hình trước test |

**Tự kiểm tra:** vì sao điểm RMSE tốt nhưng Pearson không đổi? Vì sao OOF của base model đúng vẫn có thể bị leakage nếu feature thống kê fit ngoài fold? Tại sao thêm L1 embedding chưa đủ để hợp lệ hóa việc gộp label của ba L1 trong closed track?

**Sanity run CPU của bộ ôn tập, không phải điểm paper:** năm cell trên đã chạy với ES train 6.091 / dev 677, revision dữ liệu đã pin, một cấu hình cố định. Dev RMSE lần lượt: mean **1,9153**, char Ridge **1,7865**, numeric Ridge **1,6552**, OOF fusion **1,6150**. Chưa tìm hyperparameter, lặp seed hay dùng test. Ví dụ này cho thấy cần đo numeric baseline trước khi dành thời gian cho neural; không khẳng định fusion luôn thắng trên L1 khác.

## W-NUT 2026 — Chuẩn hóa văn bản: sửa đúng quan trọng hơn sửa nhiều {#workshop-wnut}

### Bài toán và đường vào dữ liệu tiếng Việt

Ví dụ minh họa tự tạo: `"ko" → "không"`, `"tmrw" → "tomorrow"`. Đây không chỉ là phục hồi dấu 1–1: một vị trí có thể sinh nhiều từ hoặc chuỗi rỗng để biểu diễn merge. Giữ nguyên danh sách vị trí nguồn khi nộp và chấm; không `split()` toàn bộ target rồi zip lại với source.

[MultiLexNorm2026](https://noisy-text.github.io/2026/multi-lexnorm.html) có 17 ngôn ngữ; có tiếng Việt và split/merge. Hai baseline là copy/LAI và Most Frequent Replacement/MFR. ERR = `(TP−FP)/(TP+FN)`: sửa sai token vốn đúng là FP; sửa sai token cần sửa là **FN**, không tính cả FP. Metric phân biệt hoa/thường. Paper nghiên cứu dưới đây dùng benchmark **12 ngôn ngữ cũ**, không có tiếng Việt; không chuyển điểm của nó thành kỳ vọng cho VI.

<div class="decision-note"><strong>Trạng thái dữ liệu đã kiểm tra:</strong> repo demo chính thức có nhiều tên dataset cũ. Bản <a href="https://huggingface.co/datasets/weerayut/multilexnorm2026-full-pub">multilexnorm2026-full-pub</a>, revision <code>52d772fbd13a61b7e9be3306c908eccea34c41a7</code>, có train/validation/test Parquet nhưng yêu cầu chấp thuận truy cập; tải ẩn danh trả 401 ngày 03/12/2026. Cell tải dưới đây cần quyền HF của người chạy. Có thể luyện trước với <a href="https://github.com/ngxtnhi/ViLexNorm">ViLexNorm gốc</a> (2024, CC BY-NC-SA 4.0), nhưng dữ liệu câu gốc không tự động có alignment vị trí đúng theo evaluator 2026. Không gán điểm giữa hai bản dữ liệu cho nhau.</div>

### Paper đã đo: Transformer ký tự nhỏ và giới hạn của trộn dữ liệu

[The Curse of Multilinguality in Lexical Normalization](https://aclanthology.org/2026.wnut-1.22/) dùng Transformer encoder/decoder 3/3 lớp, d=128, 4 heads, FFN=512, **1,49M tham số**, random init. Cùng capacity, họ thay số ngôn ngữ và kiểm soát tổng lượng dữ liệu.

| Thí nghiệm paper | Kết quả được báo cáo | Giới hạn diễn giải |
| --- | --- | --- |
| Trung bình 10 ngôn ngữ model làm được, k=1/2/12 | ERR 0,312 / 0,316 / 0,191 | Giảm khoảng 40% **tương đối của ERR**, không phải giảm 40 điểm accuracy |
| Cố định tổng token train | Suy giảm vẫn tồn tại, mạnh hơn | Không chỉ do dữ liệu tăng khi thêm ngôn ngữ |
| Spanish, Italian | ERR âm ở mọi k | Hai ngôn ngữ này bị loại khỏi trung bình 10 ngôn ngữ ở trên |
| Khoảng cách loại hình | Quan hệ với k tối ưu không bền | Không dùng “ngôn ngữ gần nhau” như quy luật chắc chắn |

Paper dùng mẫu test tối đa 2.000 token/ngôn ngữ trong sweep; đây là nghiên cứu ablation, không phải winner 2026 hay tái hiện leaderboard đầy đủ. [Paper, §§3–4](https://aclanthology.org/2026.wnut-1.22/).

<figure><img src="../../research/workshops2026/figures/wnut-frontier.png" alt="ERR theo số ngôn ngữ: trung bình mười ngôn ngữ và các đường cong riêng từng ngôn ngữ"><figcaption>Curse of Multilinguality, Figures 1–2, <a href="https://aclanthology.org/2026.wnut-1.22.pdf#page=5">PDF trang 5</a>. Đường bên trái không phải trung bình toàn bộ 12 ngôn ngữ; đọc cùng giới hạn trong bảng.<span class="figure-hint">Bấm hình để phóng to.</span></figcaption></figure>

### Bước 1 — Copy baseline và từ điển MFR có alignment đúng {#wnut-mfr}

**Vì sao:** phần lớn vị trí thường giữ nguyên. Accuracy cao vẫn có thể ERR=0 nếu chỉ copy. MFR cho biết bao nhiêu lợi ích đến từ nhớ thay thế; neural cần thắng nó trên nhóm từ chưa thấy, không chỉ token phổ biến.

**Thay đổi:** `list[str] → lookup(train counts) → list[str]` cùng số vị trí. Target của mỗi vị trí là string tự do, bao gồm khoảng trắng hoặc rỗng. Với target rỗng, encoder/decoder vẫn cần BOS/EOS, không được bỏ row.

**Cell 1 — Đọc bản 2026 đã được cấp quyền.** Cần `datasets` và quyền truy cập bản HF nêu trên; đăng nhập trong môi trường cá nhân trước khi chạy. Cell không tự chuyển sang mirror hoặc dataset khác nếu lỗi. Kiểm tra `lang` thực tế vì tên ngôn ngữ có thể khác dự đoán. Sau khi có dữ liệu, các cell còn lại làm việc offline trên list row.

```python
from datasets import load_dataset
from examples.workshops2026.contracts import fit_mfr, predict_mfr, normalization_scores

NORM_REV = "52d772fbd13a61b7e9be3306c908eccea34c41a7"
data = load_dataset("weerayut/multilexnorm2026-full-pub",
                    revision=NORM_REV, token=True)
print(data, sorted(set(data["train"]["lang"])))
language = "vi"  # Verify the exact code in the printed metadata.
train_rows = list(data["train"].filter(lambda row: row["lang"] == language))
valid_rows = list(data["validation"].filter(lambda row: row["lang"] == language))
assert train_rows and valid_rows
for row in train_rows + valid_rows:
    assert len(row["raw"]) == len(row["norm"])
    assert all(isinstance(s, str) for s in row["norm"])
```

**Cell 2 — Giữ LAI bên cạnh MFR.** Tie-break trong helper tự viết ưu tiên copy; demo gốc dùng thứ tự insertion khi bằng count. Sự khác biệt cần ghi khi so điểm.

```python
lexicon = fit_mfr(train_rows)
raw = [row["raw"] for row in valid_rows]
gold = [row["norm"] for row in valid_rows]
pred = [predict_mfr(tokens, lexicon) for tokens in raw]
print("copy", normalization_scores(raw, gold, raw))
print("MFR", normalization_scores(raw, gold, pred))

# A wrong replacement on a changed gold token is FN only.
print(normalization_scores([["ko"]], [["không"]], [["khỏe"]]))
```

**Đối chứng / quyết định:** báo TP/FP/FN, tỷ lệ đổi token và ERR cho seen/unseen source. MFR tốt ở seen nhưng yếu ở unseen là lý do thêm char generator. Nếu điểm rất thấp ở cả seen, xem lại hoa/thường, normalization direction và alignment trước khi tăng model.

### Bước 2 — Gắn cổng chỉ sửa khi đủ tin cậy {#wnut-gate}

**Lỗi kích hoạt:** cùng một source như viết tắt ngắn có nhiều nghĩa; MFR đổi mọi lần nên có thể phá token vốn đúng. Muốn giảm FP, thêm một cổng trước khi chấp nhận candidate.

**Sửa gì:** MFR vẫn là candidate generator. Confidence khởi đầu là `count(best_target)/count(source)`; threshold chọn theo dev ERR, không theo accuracy. Token không thấy trong train vẫn copy. Confidence của từ xuất hiện một lần thường là 1 nhưng không đáng tin: thêm minimum support, kiểm riêng nhóm count=1/2/≥3.

**Cell 3 — Gate với support và threshold.** Đo trên một lưới nhỏ rồi khóa threshold. Đây là baseline heuristic để kiểm chứng, không phải một xác suất đã calibration.

```python
from collections import Counter, defaultdict

counts = defaultdict(Counter)
for row in train_rows:
    for source, target in zip(row["raw"], row["norm"]):
        counts[source][target] += 1

def guarded_mfr(tokens, threshold=0.8, min_support=2):
    result = []
    for source in tokens:
        candidate = lexicon.get(source, source)
        support = sum(counts[source].values())
        confidence = counts[source][candidate] / max(support, 1)
        accept = support >= min_support and confidence >= threshold
        result.append(candidate if accept else source)
    return result

for threshold in [0.5, 0.7, 0.9]:
    gated = [guarded_mfr(s, threshold) for s in raw]
    print(threshold, normalization_scores(raw, gold, gated))
```

**Khi dừng:** nếu FP giảm ít hơn TP bị mất, ERR sẽ xấu hơn: bỏ gate hoặc giảm threshold. Đừng dùng “sửa ít hơn trông an toàn hơn” thay metric thật. Nếu phần lớn lỗi là chọn sai nghĩa theo ngữ cảnh, gate theo frequency sẽ chạm trần; chuyển sang context thay vì tăng support mãi.

### Bước 3 — Thay lookup cho từ lạ bằng character encoder–decoder {#wnut-transducer}

**Lỗi kích hoạt:** từ mới, biến thể lặp chữ, thay âm/chính tả có quy luật nhưng MFR chưa gặp. Char model chia sẻ phép sửa giữa các chuỗi, và có thể sinh chuỗi dài/ngắn khác input.

**Sửa module:** `src[B,S] → char embedding + vị trí → encoder memory[B,S,128]`; decoder nhận `BOS + gold[:-1]`, causal mask và memory để dự đoán `[B,T,Vchar]`. Loss CE bỏ PAD; inference greedy sinh đến EOS. Cho phép ký tự khoảng trắng trong target và target rỗng `BOS,EOS`.

**Cell 4 — Teacher forcing không nhìn token tương lai.** `batch["target"]` chứa BOS và EOS; padding=0, BOS=2, EOS=3. Ví dụ training step, cần collate ánh xạ chuỗi sang char IDs train-only. `CharTransducer` đầy đủ nằm cuối trang. Cấu hình lớp/width gần paper; dùng pre-norm và learned position tối đa 128 ở bản minh họa nên không gọi là tái hiện chính xác paper.

```python
import torch
from torch.nn import functional as F
from examples.workshops2026.neural import CharTransducer, greedy_decode

def normalization_step(model, batch, optimizer):
    model.train()
    target = batch["target"]
    logits = model(batch["source"], target[:, :-1])
    loss = F.cross_entropy(logits.transpose(1, 2), target[:, 1:], ignore_index=0)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()

# model = CharTransducer(char_vocab_size)
# optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
# ids = greedy_decode(model, source_ids)
```

<figure><img src="../../research/workshops2026/figures/wnut-settings.png" alt="Bảng cấu hình Transformer ký tự: 3 encoder, 3 decoder, d128 và 1,49M tham số"><figcaption>Curse of Multilinguality, Table 2, <a href="https://aclanthology.org/2026.wnut-1.22.pdf#page=3">PDF trang 3</a>. Số tham số của ví dụ tự viết phụ thuộc alphabet; không mặc định bằng 1,49M.<span class="figure-hint">Bấm hình để phóng to.</span></figcaption></figure>

**Đối chứng:** generator-only, MFR-only, và hybrid “MFR ở source chắc chắn, generator ở source lạ”. Báo ERR toàn bộ cùng tỷ lệ không dừng EOS và lỗi ở từ dài. Tăng max length phải dựa vào phân bố train; log số chuỗi bị cắt. CE đẹp nhưng greedy ERR xấu có thể do exposure bias, học copy hoặc thiếu EOS, không nhất thiết do thiếu layer. Early stop theo **greedy dev ERR**, không theo teacher-forced accuracy.

### Bước 4 — Thêm cửa sổ ngữ cảnh để giải nghĩa viết tắt và merge {#wnut-context}

**Lỗi kích hoạt:** source y hệt nhau cần target khác nhau theo câu. Với merge, token phía sau phải biết nó đang là phần nối để xuất chuỗi rỗng.

**Thay đổi có kiểm soát:** giữ decoder và output alignment; chỉ thay source từ `current` thành `left ⟨focus⟩ current ⟨/focus⟩ right`. Hai marker là ID đặc biệt, không phải chuỗi có thể lẫn với dữ liệu. Học target của vị trí hiện tại; vòng inference vẫn trả đúng số vị trí nguồn. Context lấy từ **raw**, không lấy câu gold hoặc normalization của token kế tiếp.

<figure class="teaching-figure"><img src="../../research/workshops2026/diagrams/wnut.svg" alt="Nguồn raw chia ra nhánh MFR và character transducer, cổng sửa chọn candidate hoặc copy rồi khôi phục alignment"><figcaption>Sơ đồ tự vẽ: MFR và char transducer sinh candidate; gate chọn sửa/copy cho từng vị trí. Ngữ cảnh là một nâng cấp input có thể bật/tắt.<span class="figure-hint">Bấm hình để phóng to.</span></figcaption></figure>

**Cell 5 — Đóng gói một vị trí, giữ raw context.** `encode_chars` trả list ID và được fit trên train; marker nằm ngoài tập ký tự. Cửa sổ ±1 chỉ là khởi đầu, có thể thử ±2 sau khi kiểm soát truncation.

```python
def encode_position(tokens, index, encode_chars, focus=4, end_focus=5):
    left = tokens[index - 1] if index > 0 else ""
    right = tokens[index + 1] if index + 1 < len(tokens) else ""
    current = tokens[index]
    return (encode_chars(left) + [focus] + encode_chars(current)
            + [end_focus] + encode_chars(right))

def aligned_predict(tokens, predict_position):
    # predict_position must decode exactly one target string, possibly empty.
    outputs = [predict_position(tokens, i) for i in range(len(tokens))]
    assert len(outputs) == len(tokens)
    return outputs
```

**Đối chứng / quyết định:** so token-only với context ±1, cùng model và số update. Chấm riêng source có nhiều target trong train và nhóm split/merge; chỉ thử ±2 nếu nhóm này cải thiện. Nếu context làm input vượt length budget và từ trọng tâm bị cắt, ưu tiên giữ focus, rút bớt hai bên. Không ghép tất cả context rồi dùng một trần 32 ký tự như token-only.

### Bước 5 — Chỉ trộn ngôn ngữ khi có đối chứng cùng ngân sách {#wnut-multilingual}

**Lỗi kích hoạt:** ít cặp thực sự cần sửa; random init chưa học được phép biến đổi đủ tốt. Có thể dùng auxiliary data nếu luật đề cho phép. Bài tiếng Việt không mặc định cần multilingual.

**Sửa gì:** thêm language ID ở đầu source; giữ model width/layer như cũ và chạy ba cấu hình “VI”, “VI + một ngôn ngữ”, “nhóm rộng”. Để phân biệt lợi ích dữ liệu và sharing, chạy thêm đối chứng cố định tổng token/số update. Cân lượng VI trong batch; báo metric VI riêng, không chỉ macro đa ngữ.

**Khi đổi hướng:** VI ERR giảm khi tăng ngôn ngữ dù train loss giảm: quay lại VI hoặc cặp tốt nhất. Đừng coi đường cong paper là quy luật rằng mọi task chỉ nên dùng hai ngôn ngữ; chính Spanish/Italian của paper có hành vi khác. Khi dữ liệu gần hết là copy, cân sampling changed/unchanged trong train có thể giúp, nhưng dev/test phải giữ tỷ lệ thật và gate phải được chọn lại.

### Sổ ablation W-NUT trong 5 giờ {#wnut-plan}

| Thời gian đề xuất | Cấu hình và yếu tố thay đổi | Nhóm lỗi cần báo | Quyết định |
| --- | --- | --- | --- |
| 0–45 phút | LAI, MFR, validator alignment | FP/FN/TP, seen/unseen, split/merge | Sai alignment: sửa data loader |
| 45–90 phút | MFR với gate/support | Sửa quá tay và số TP mất | Gate làm ERR giảm: bỏ |
| 90–180 phút | Một char generator, greedy | OOV, EOS, chiều dài, changed recall | Không thắng MFR: thử hybrid trước tăng capacity |
| 180–240 phút | Token-only đối với context ±1 | Source đa nghĩa, merge | Không giúp nhóm mục tiêu: bỏ context |
| 240–270 phút | Một thử nghiệm phụ: sampling hoặc thêm ngôn ngữ | ERR trên tỷ lệ dev thật | Không đủ thời gian: ưu tiên xác nhận base |
| 270–300 phút | Khóa gate, chạy evaluator, kiểm submission | Không mất chuỗi rỗng, đúng số vị trí | Lưu model/vocab/threshold cùng nhau |

**Tự kiểm tra:** model đổi 100 token, sửa đúng 70, làm hỏng 30 token vốn đúng; gold cần sửa 140 token. ERR là `(70−30)/140`, không phải 70%. Nếu target `""` biến mất khi đọc TSV, evaluator có thể trượt tất cả vị trí phía sau dù generator đúng.

## VarDial 2026 — Nhận diện phương ngữ: n-gram mạnh và split khó {#workshop-vardial}

### Chọn research task có mô hình nhỏ, dữ liệu mở

Input: một đoạn văn Occitan; output: một trong các nhãn phương ngữ. Bài này chọn **OcWikiDialects** và bài học bổ sung từ **OpenLID-v3**, đều trong VarDial 2026. Chúng là research papers, không phải winner/runner-up của AMIYA.

[OcWikiDialects](https://aclanthology.org/2026.vardial-1.4/) so SVM char 2–5 + word unigram, FastText dùng vector pretrained và BERT finetune. Trên **CONCAT-test** gồm nhiều nguồn, macro-F1: SVM **55,45**, FastText **51,59**, oc-mBERT **58,15**. Điểm 58,15 không phải accuracy và không phải score train từ đầu.

| Thí nghiệm paper | Kết quả / ý nghĩa |
| --- | --- |
| SVM: có / không preprocessing | F1 53,47 / 55,45 |
| BERT: có / không preprocessing | F1 54,84 / 58,15 |
| SVM và oc-mBERT, cùng CONCAT-test | Accuracy 67,05 / 66,61; thứ tự khác macro-F1 |
| Bỏ WIKI khỏi train | Các lớp hiếm bị mất recall; xem confusion matrix |

**Bài học:** xóa dấu câu/số và lowercase không mặc định là nâng cấp. Với nhãn mất cân bằng, accuracy có thể khiến chọn sai model. [Paper, Tables 5–6 và Figure 4](https://aclanthology.org/2026.vardial-1.4/).

<figure><img src="../../research/workshops2026/figures/vardial-results.png" alt="Table 6 OcWikiDialects: SVM so với FastText và BERT trên CONCAT-test"><figcaption>OcWikiDialects, Table 6, <a href="https://aclanthology.org/2026.vardial-1.4.pdf#page=6">PDF trang 6</a>. Thời gian trong hình là mili giây/mẫu trên CPU i7-1370P theo paper, không phải phép đo trên GPU của bạn.<span class="figure-hint">Bấm hình để phóng to.</span></figcaption></figure>

### Bước 1 — Dùng split theo article, học char TF-IDF + LinearSVC {#vardial-split}

**Vì sao:** nhiều paragraph thuộc cùng article, có thể có mẫu câu khuôn giống nhau. Random split từng paragraph cho phép model nhớ topic/địa danh thay vì tín hiệu phương ngữ. Dùng split gốc, rồi mới nghĩ tới capacity.

**Dữ liệu thực hành:** [release v1.0](https://github.com/DEFI-COLaF/OcWikiDialects/releases/tag/v1.0) có ZIP CSV khoảng 18MB. Bản WIKI đã mở kiểm tra có train/dev/test 50.874 / 2.921 / 3.323 paragraph, 8 nhãn, với cột `article_id,dialect,text`. Đây là **WIKI-only**, khác CONCAT của paper. Nguồn metadata/code: [repo tác giả](https://github.com/DEFI-COLaF/OcWikiDialects), giấy phép repo CC BY 4.0; dữ liệu Wikipedia/FineWiki có nguồn và điều khoản đi kèm, xem release trước khi phân phối lại. Một số nguồn dùng dựng CONCAT như FORUM cần xin dữ liệu, vì vậy không hứa tái hiện CONCAT chỉ từ ZIP WIKI.

**Cell 1 — Tải ZIP vào RAM và kiểm tra rò article.** Không cần checkpoint của tác giả. Các cell VarDial chạy theo thứ tự, độc lập với hai bài phía trên.

```python
import io
import zipfile
from urllib.request import urlopen
import pandas as pd
from sklearn.metrics import f1_score, classification_report, confusion_matrix

url = ("https://github.com/DEFI-COLaF/OcWikiDialects/releases/"
       "download/v1.0/OcWikiDialects_splits.zip")
archive = zipfile.ZipFile(io.BytesIO(urlopen(url).read()))
def wiki_split(split):
    return pd.read_csv(archive.open(f"ocDIwiki_{split}.csv"))

train, valid = wiki_split("train"), wiki_split("dev")
assert set(train.article_id).isdisjoint(valid.article_id)
assert {"article_id", "dialect", "text"} <= set(train.columns)
assert train.text.notna().all() and valid.text.notna().all()
print(train.dialect.value_counts())
```

**Cell 2 — Char baseline có thể giải thích.** Giữ nguyên dấu/hoa thường trước; thử preprocessing ở cell riêng. `max_features` là giới hạn bộ nhớ, không phải số chiều neural.

```python
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

char_svm = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2,
                    max_features=100_000, lowercase=False, sublinear_tf=True),
    LinearSVC(C=1.0, random_state=42),
)
char_svm.fit(train.text, train.dialect)
pred_char = char_svm.predict(valid.text)
print("macro-F1", f1_score(valid.dialect, pred_char, average="macro"))
print(classification_report(valid.dialect, pred_char, zero_division=0))
```

**Đối chứng / quyết định:** chạy một cấu hình char; kiểm macro-F1 theo nhãn và confusion trước khi tune C. Nếu nhãn hiếm không có prediction, xem số mẫu và độ dài văn bản, không chỉ accuracy tổng. Hash văn bản trùng giữa split để định lượng rủi ro; không dùng test để chọn phương pháp làm sạch.

### Bước 2 — Ghép word unigram với character n-gram {#vardial-word-char}

**Lỗi kích hoạt:** char n-gram bắt được chính tả nhưng khó phân biệt từ chức năng trọn vẹn; word model thì bỏ sót từ mới/biến thể. Ghép feature thưa để hai nhánh hỗ trợ nhau trước khi chạy neural.

**Sửa tensor:** `text[B] → {char TF-IDF[B,Fc], word TF-IDF[B,Fw]} → sparse concat[B,Fc+Fw] → LinearSVC[B,C]`. FeatureUnion không nên gọi `.toarray()` vì sẽ nổ RAM. Mỗi nhánh có L2 normalization riêng; trọng số nhánh cần validation.

**Cell 3 — FeatureUnion, vẫn từ đầu.** Đây là bản tự viết theo ý tưởng baseline paper, không copy implementation tác giả. So với cell 2, đổi duy nhất representation; giữ C, split và cách chấm.

```python
from sklearn.pipeline import FeatureUnion

char_word_svm = make_pipeline(
    FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                 min_df=2, max_features=100_000,
                                 lowercase=False, sublinear_tf=True)),
        ("word", TfidfVectorizer(ngram_range=(1, 1), min_df=2,
                                 max_features=30_000, lowercase=False,
                                 sublinear_tf=True)),
    ]),
    LinearSVC(C=1.0, random_state=42),
)
char_word_svm.fit(train.text, train.dialect)
pred_char_word = char_word_svm.predict(valid.text)
print("char + word", f1_score(valid.dialect, pred_char_word, average="macro"))
```

**Khi đổi hướng:** chỉ tăng word feature nếu lỗi liên quan lexical cues giảm. Nếu gain chỉ ở địa danh và mẫu bài giới thiệu xã, thử che URL/số/tên riêng như một đối chứng domain robustness; giữ nguyên split để biết cleaning tác động gì. Bỏ toàn bộ dấu/punctuation một lần sẽ không cho biết thành phần nào gây mất tín hiệu.

### Bước 3 — Chữa recall lớp hiếm bằng đúng một cơ chế cân bằng {#vardial-balance}

**Lỗi kích hoạt:** model dồn vào LAN/PRO hoặc lớp phổ biến; macro-F1 kém dù accuracy cao. Nhìn confusion matrix hàng true class: lớp ít mẫu bị kéo sang lớp nào?

**Thay đổi:** giữ feature ở bước 2, so `class_weight=None` với `"balanced"`. Nếu neural, chọn **một** trong weighted CE và weighted sampler ở lần đầu; dùng cả hai dễ tăng trọng số lớp hiếm hai lần. Class weights tính bằng train, không bằng dev/test.

**Cell 4 — Đối chứng cân bằng, không thay vocabulary.** Clone fit lại train để pipeline độc lập. So precision và recall từng lớp, đừng chỉ xem macro-F1 duy nhất.

```python
from sklearn.base import clone

balanced_svm = clone(char_word_svm)
balanced_svm.set_params(linearsvc__class_weight="balanced")
balanced_svm.fit(train.text, train.dialect)
pred_balanced = balanced_svm.predict(valid.text)
print(classification_report(valid.dialect, pred_balanced, zero_division=0))
```

<figure><img src="../../research/workshops2026/figures/vardial-errors.png" alt="Hai confusion matrix khi có WIKI và khi không có WIKI, thể hiện tác động lên lớp phương ngữ hiếm"><figcaption>OcWikiDialects, Figure 4, <a href="https://aclanthology.org/2026.vardial-1.4.pdf#page=8">PDF trang 8</a>. Trên: train CONCAT; dưới: train CONCATNoWiki; cùng đánh giá CONCAT-test. Đây là ablation dữ liệu, không phải ablation class weighting.<span class="figure-hint">Bấm hình để phóng to.</span></figcaption></figure>

**Giữ/bỏ:** recall lớp hiếm tăng nhưng FP sang lớp đó tăng mạnh thì xem precision và macro-F1. Nếu chỉ một nhãn cần ưu tiên, thử class-specific weight nhỏ trên dev; không oversample mọi lớp một cách mù quáng. Lưu cả unweighted result để thấy trade-off, không chỉ công bố cấu hình thắng.

### Bước 4 — Thêm nhánh BiLSTM cho thứ tự, CharCNN cho mặt chữ {#vardial-neural}

**Lỗi kích hoạt:** hai phương ngữ có cùng từ nhưng dùng tổ hợp/thứ tự khác; bag-of-ngrams không bao quát được. Neural chỉ đáng chạy sau khi char+word đã được kiểm tốt.

**Sửa module và tensor:** nhánh từ `word_ids[B,T] → embedding 128 → packed BiLSTM hidden 96×2 → masked attention → [B,192]`; nhánh mặt chữ `char_ids[B,Lchar] → CharCNN → [B,192]`; concat `[B,384] → C logits`. Nhánh char ở đây chạy trên **toàn đoạn**, khác CharCNN từng từ trong NER. Tokenizer, word vocab và char vocab chỉ học từ train.

<figure class="teaching-figure"><img src="../../research/workshops2026/diagrams/vardial.svg" alt="Word embedding đi qua packed BiLSTM và pooling; nhánh CharCNN đi tới concat và classifier"><figcaption>Sơ đồ tự vẽ: BiLSTM cung cấp bias thứ tự; CharCNN giữ tín hiệu chính tả. Có thể tắt từng nhánh để kiểm chứng lợi ích thật.<span class="figure-hint">Bấm hình để phóng to.</span></figcaption></figure>

**Cell 5 — Head và CE cho model nhỏ.** `lengths` phải là số token sau truncation, không tính PAD; không có sequence dài 0. Word vocab 20k và char vocab vài trăm giữ model trong khoảng vài triệu tham số; in số thực tế. Bản class đầy đủ ở cuối trang.

```python
import torch
from torch.nn import functional as F
from examples.workshops2026.neural import DialectClassifier

def dialect_step(model, batch, optimizer, class_weights=None):
    model.train()
    logits = model(batch["word_ids"], batch["lengths"], batch["char_ids"])
    loss = F.cross_entropy(logits, batch["labels"], weight=class_weights)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()

# model = DialectClassifier(word_vocab_size, char_vocab_size, num_classes)
# print(sum(parameter.numel() for parameter in model.parameters()))
```

**Ablation đúng:** word BiLSTM-only, CharCNN-only, rồi concat; giữ data/truncation/epochs và report tham số. Giới hạn ban đầu word 128 token, char 512, batch 64, AdamW 1e-3, tối đa 10 epoch/patience 2 là cấu hình đề xuất; chưa phải tối ưu đã đo. Nếu model học topic tốt mà phương ngữ kém, tăng dropout đơn thuần có thể không đủ: xem lại split/domain.

**Nếu muốn thử Transformer:** thay riêng BiLSTM bằng encoder 2 lớp d=128, 4 heads, FFN=512, có PE và mask, giữ nhánh CharCNN/head; giới hạn ngân sách train tương đương và báo chênh số tham số. Hybrid BiLSTM trước self-attention có thể là thí nghiệm phụ khi còn thời gian, không mặc định là bước kế tiếp chắc chắn tốt hơn. Với ít mẫu, ưu tiên đối chứng một module thay vì đổi cả tokenizer/loss/encoder cùng lúc.

### Bước 5 — Fusion và kiểm tra domain trước khi tin điểm cao {#vardial-fusion}

**Lỗi kích hoạt:** SVM và neural sai khác nhau ở lớp/độ dài khác nhau. Có thể ensemble, nhưng `decision_function` của SVM không phải probability và scale không khớp softmax neural.

**Thay đổi:** dùng calibration CV trên train, hoặc fusion OOF logits có học scale. Căn **thứ tự lớp** trước khi cộng. Không fit calibration bằng test. Nếu chỉ có hard labels thì majority vote hai model không có cách giải hòa tự nhiên, cần quy tắc dev rõ ràng.

**Cell 6 — Calibrate SVM bằng CV, đánh giá ngoài train.** Cần đủ mẫu **article** mỗi lớp cho từng fold. Với dữ liệu có nhiều đoạn/article, dùng StratifiedGroupKFold truyền danh sách fold, không dùng mặc định random từng đoạn. Đây là bước có thể bỏ nếu còn ít thời gian.

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold

folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
    train.text, train.dialect, groups=train.article_id))
calibrated = CalibratedClassifierCV(clone(char_word_svm), method="sigmoid", cv=folds)
calibrated.fit(train.text, train.dialect)
svm_probs = calibrated.predict_proba(valid.text)

def fuse_probabilities(svm_probs, svm_classes, neural_probs, neural_classes, alpha):
    order = [list(neural_classes).index(label) for label in svm_classes]
    probabilities = alpha * svm_probs + (1 - alpha) * neural_probs[:, order]
    return np.asarray(svm_classes)[probabilities.argmax(1)]

import numpy as np
# alpha is selected on dev; neural_probs must come from an eval-mode model.
```

**Đổi hướng khi nào:** fusion chỉ giúp dev WIKI nhưng hại một nguồn khác thì đo theo metric của đề, giữ kết quả từng nguồn riêng. Không gọi WIKI test là out-of-domain nếu nó vẫn được lấy từ WIKI theo article. Muốn kiểm OOD cần tập nguồn khác có quyền sử dụng, và tránh tune đi tune lại trên tập đó. Nếu đề bắt dự đoán một trong C nhãn, không tự thêm reject vào submission.

### Bài học phụ từ OpenLID-v3: sửa taxonomy và dữ liệu có thể hơn tăng model

[OpenLID-v3](https://aclanthology.org/2026.vardial-1.23/) là hệ fastText cho LID. Họ bổ sung dữ liệu/script bị thiếu, gộp các biến thể quá dễ lẫn và thêm lớp not-a-language. Ensemble theo đồng thuận top-1 cải thiện precision/FPR ở các nhóm thử nghiệm nhưng hy sinh coverage; top-3 agreement làm kết quả xấu hơn. Đây là lựa chọn vận hành có trade-off, không phải lý do tự gộp nhãn của đề thi.

**Chuyển thành ablation nhỏ:** giữ classifier, sửa một nhóm annotation/noise train đã được xác minh, rồi đo lại confusion và coverage. Nếu có nhãn noise hợp lệ, thêm `noise` head/class; nếu không có, báo uncertainty để phân tích offline. Một model “tự tin” không phải bằng chứng text thật sự thuộc một trong C ngôn ngữ.

### Sổ ablation VarDial trong 5 giờ {#vardial-plan}

| Thời gian đề xuất | Cấu hình | Câu hỏi kiểm chứng | Khi đổi hướng |
| --- | --- | --- | --- |
| 0–50 phút | Char SVM, split theo article | Có hơn majority ở macro-F1? Có rò article? | Contract sai: sửa trước |
| 50–100 phút | Thêm word unigram | Có học thêm tín hiệu ngoài hình thái? | Gain chỉ ở template: kiểm domain |
| 100–140 phút | Class weighting riêng | Recall nhãn hiếm tăng có mất precision quá nhiều? | Không cải thiện macro-F1: bỏ |
| 140–230 phút | Neural 1 nhánh rồi 2 nhánh | Bias thứ tự có ích ngoài lexical cues? | Neural kém SVM: giữ SVM, không ép dùng |
| 230–270 phút | Chọn cleaning hoặc fusion, chỉ một nhánh | Gain còn sau split/domain check? | Gain bất ổn: base đơn giản |
| 270–300 phút | Seed, label order, save/inference | Đúng thứ tự C lớp và vocab cố định? | Khóa artifact cuối |

**Tự kiểm tra:** tại sao accuracy của SVM cao hơn nhưng macro-F1 thấp hơn BERT trong paper? Vì sao calibration mặc định 3 fold theo paragraph có thể sai, ngay cả khi train/dev ngoài cùng đã tách article?


## Review code gốc: đọc block nào và cần kiểm tra gì? {#code-audit}

Các link dưới đây pin theo commit đã đọc, không trỏ vào một nhánh có thể thay đổi. Code bài học bên trên do repo này tự viết; không gắn nhãn “code winner” cho những module minh họa.

| Nguồn / block | Điều đáng học | Điều phải kiểm khi chuyển sang bài thi |
| --- | --- | --- |
| [BEA evaluator](https://github.com/britishcouncil/bea2026st/blob/71010c7209f6b00ff29017a810fade9d78fe9578/evaluate.py) | Đọc `run_evaluate`: ghép prediction và label qua item_id trước khi tính RMSE. | Prediction phải có đúng một dòng mỗi ID, không thiếu hoặc nhân bản; merge cần `validate="one_to_one"` trong pipeline của bạn. |
| [W-NUT demo](https://github.com/WeerayutBu/MultiLexNorm2026/blob/2d88de20829824675ccbdfc1edd4a90d40e19274/utils.py) | Đọc `counting`, `mfr`, `evaluate`: thống kê replacement chỉ từ train và ERR so với LAI. | Demo zip các sequence; mismatch raw cũng phải chặn. Nhánh báo lỗi gọi tên `err` nhưng tên đó được gán biến phía sau: helper mới dùng ValueError rõ ràng. |
| [VarDial SVM](https://github.com/DEFI-COLaF/OcWikiDialects/blob/aa43a1efe3c33e6ae257559a3f3a03d43de53116/ocdi/svm/preprocessing.py) | Đọc preprocessing: tách representation word/char và công tắc normalize. | Mỗi thay đổi lowercase, dấu, số hay URL phải chạy đối chứng; không fit IDF trên dev/test. |
| [VarDial split](https://github.com/DEFI-COLaF/OcWikiDialects/blob/aa43a1efe3c33e6ae257559a3f3a03d43de53116/ocdi_scripts/ocdi_data_prep/split_ocwikidialects.py) | Đọc split theo article, sau đó mới mở rộng thành paragraph. | Nếu tự tạo subset, chọn article trước; khi calibration CV cũng cần group theo article. |

**Glite:** paper cung cấp sơ đồ và mô tả feature/RFE; link framework trong paper không tự chứng minh có đầy đủ artifact tái hiện closed winner. Review này đối chiếu paper và evaluator chính thức, không tuyên bố đã chạy lại winner. **W-NUT research paper:** không tìm thấy link implementation trong PDF đã đọc; module ký tự dưới đây là bản tự viết. **OcWikiDialects:** có code, split và model release; bài scratch chỉ tải dữ liệu.

## Các module neural — đọc từng cell ngay trên trang {#neural-modules}

Các class dùng chung cho ba bài, random initialization. Import từ `examples/workshops2026/neural.py` trong repo, hoặc chạy các cell dưới đây một lần. Các training step ở từng chương cần batch do collate tạo; đây là review block cơ chế, không phải notebook full-train đã báo điểm trên dữ liệu thật.

### Cell dùng chung — imports và mask của CharCNN

`PAD=0`. ReLU + max nếu không mask có thể lấy response tại vị trí padding; class dưới đây chặn đúng các vị trí đó. Text rỗng cần encode thành một ký hiệu EMPTY riêng thay vì toàn PAD.

```python
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class CharCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, channels=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, channels, k, padding=k // 2)
            for k in (1, 3, 5)
        ])

    def forward(self, ids):
        if not ids.ne(0).any(dim=1).all():
            raise ValueError('Encode empty text with an explicit non-padding symbol')
        mask = ids.ne(0).unsqueeze(1)
        x = self.embedding(ids).transpose(1, 2)
        pooled = [conv(x).relu().masked_fill(~mask, -torch.inf).amax(-1)
                  for conv in self.convs]
        return torch.cat(pooled, dim=-1)  # [B, 192]
```

### Cell BEA — fusion trước head hồi quy

Nhánh số cần scaler train-only. Head trả scalar không chặn khoảng giá trị; giữ dropout và early stopping để so với Ridge.

```python
class DifficultyRegressor(nn.Module):
    def __init__(self, char_vocab_size, numeric_features=8):
        super().__init__()
        self.chars = CharCNN(char_vocab_size)
        self.numeric = nn.Sequential(nn.Linear(numeric_features, 32), nn.GELU())
        self.head = nn.Sequential(nn.Linear(224, 64), nn.GELU(),
                                  nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, char_ids, numeric):
        features = torch.cat([self.chars(char_ids), self.numeric(numeric)], dim=-1)
        return self.head(features).squeeze(-1)  # [B], unbounded GLMM prediction
```

### Cell W-NUT — encoder–decoder ký tự

Causal mask chặn decoder đọc tương lai; memory padding mask chặn cross-attention vào PAD nguồn. Learned position và max_length là lựa chọn của bản minh họa.

```python
class CharTransducer(nn.Module):
    def __init__(self, vocab_size, max_length=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.position = nn.Embedding(max_length, 128)
        self.transformer = nn.Transformer(
            d_model=128, nhead=4, num_encoder_layers=3, num_decoder_layers=3,
            dim_feedforward=512, dropout=0.1, batch_first=True, norm_first=True,
        )
        self.output = nn.Linear(128, vocab_size)

    def embed(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        return self.embedding(ids) + self.position(positions)[None]

    def forward(self, source, decoder_input):
        length = decoder_input.size(1)
        causal = torch.ones(length, length, device=source.device,
                            dtype=torch.bool).triu(1)
        features = self.transformer(
            self.embed(source), self.embed(decoder_input), tgt_mask=causal,
            src_key_padding_mask=source.eq(0),
            tgt_key_padding_mask=decoder_input.eq(0),
            memory_key_padding_mask=source.eq(0),
        )
        return self.output(features)  # [B, target_length, character_vocab]
```

### Cell W-NUT — greedy autoregressive

Inference chỉ nhìn output đã sinh. Cắt ở EOS đầu tiên khi chuyển ID về string; nếu không có EOS thì đánh dấu lỗi truncation, không lặng lẽ coi là kết quả hoàn chỉnh.

```python
@torch.inference_mode()
def greedy_decode(model, source, bos=2, eos=3, max_new_tokens=64):
    model.eval()
    target = torch.full((source.size(0), 1), bos, device=source.device)
    done = torch.zeros(source.size(0), dtype=torch.bool, device=source.device)
    for _ in range(max_new_tokens):
        token = model(source, target)[:, -1].argmax(-1)
        token = token.masked_fill(done, eos)
        target = torch.cat([target, token[:, None]], dim=1)
        done |= token.eq(eos)
        if done.all():
            break
    return target  # Remove BOS and stop at first EOS in the text converter.
```

### Cell VarDial — packed BiLSTM + CharCNN

pack/pad tránh backward LSTM nhìn padding. Attention mask theo lengths sau truncation; cùng phép concat có thể tắt từng nhánh trong ablation.

```python
class DialectClassifier(nn.Module):
    def __init__(self, word_vocab_size, char_vocab_size, classes):
        super().__init__()
        self.characters = CharCNN(char_vocab_size)
        self.words = nn.Embedding(word_vocab_size, 128, padding_idx=0)
        self.sequence = nn.LSTM(128, 96, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(192, 1)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(384, classes))

    def forward(self, word_ids, lengths, char_ids):
        packed = pack_padded_sequence(self.words(word_ids), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        output, _ = self.sequence(packed)
        output, _ = pad_packed_sequence(output, batch_first=True,
                                        total_length=word_ids.size(1))
        mask = (torch.arange(word_ids.size(1), device=word_ids.device)[None]
                < lengths.to(word_ids.device)[:, None])
        weights = self.attention(output).squeeze(-1).masked_fill(~mask, -torch.inf)
        pooled = (weights.softmax(-1).unsqueeze(-1) * output).sum(1)
        return self.head(torch.cat([pooled, self.characters(char_ids)], dim=-1))
```

### Cell evaluator — ERR và alignment

Mỗi vị trí chỉ thuộc một trong TP/FP/FN/TN. Dataset không có vị trí cần sửa thì ERR không xác định, trả `None` thay vì chia 0; không gán nó thành điểm 0 của LAI.

```python
def normalization_scores(raw, gold, pred):
    if not (len(raw) == len(gold) == len(pred)):
        raise ValueError('Sentence counts differ')
    counts = dict(TP=0, FP=0, FN=0, TN=0)
    for source, target, output in zip(raw, gold, pred):
        if not (len(source) == len(target) == len(output)):
            raise ValueError('Source-position alignment was lost')
        for x, y, p in zip(source, target, output):
            if x == y:
                key = 'TN' if p == x else 'FP'
            else:
                key = 'TP' if p == y else 'FN'
            counts[key] += 1
    changed = counts['TP'] + counts['FN']
    total = sum(counts.values())
    return {**counts,
            'ERR': (counts['TP'] - counts['FP']) / changed if changed else None,
            'accuracy': (counts['TP'] + counts['TN']) / total if total else None}
```

## Cách ghi kết quả để khỏi tự đánh lừa mình {#experiment-log}

Mỗi thử nghiệm lưu: dataset/revision, split/group, seed, tokenizer/vocab hash, module đổi, số tham số, thời gian, metric chính, metric theo nhóm, checkpoint và quyết định. So cùng điều kiện; pretrained và scratch có cột riêng. Không chép điểm paper vào cột kết quả local.

| Giả thuyết | Đối chứng tối thiểu | Dấu hiệu bác bỏ | Hành động tiếp theo |
| --- | --- | --- | --- |
| BEA thiếu feature tương tác | char Ridge đối với char+numeric, cùng fold | Fusion không hơn base tốt nhất | Thu hẹp feature, kiểm residual |
| W-NUT sửa quá tay | MFR đối với MFR+gate | TP mất nhiều hơn FP giảm | Bỏ/đổi gate, không tăng layer |
| W-NUT thiếu context | token-only đối với ±1 context | Nhóm source đa nghĩa không cải thiện | Giữ token-only, kiểm OOV/EOS |
| VarDial thiếu tín hiệu thứ tự | word/char SVM đối với BiLSTM, rồi fusion | Chỉ train tăng, dev/domain không tăng | Giữ SVM, sửa data/split |
| Mô hình phức tạp thực sự tốt hơn | Lặp seed kiểm tra cho hai ứng viên cuối | Gain nhỏ hơn biến động seed | Ưu tiên model ít tốn thời gian |

**Kiểm tra kỹ thuật đã chạy** được ghi trong `research/workshops2026/VALIDATION.md`: kiểm mask/padding/causal, evaluator và cell CPU trên dữ liệu công khai. Các kiểm tra này không thay thế benchmark chất lượng hoặc chạy 5 giờ trên GPU.

## Paper, dữ liệu và nguồn hình {#sources}

- [BEA 2026 — workshop](https://sig-edu.org/bea/2026/); [vocabulary task, quy định và RMSE](https://www.britishcouncil.org/data-science-and-insights/bea2026st).
- [Findings vocabulary difficulty — 2026.bea-1.65](https://aclanthology.org/2026.bea-1.65/).
- [Glite — 2026.bea-1.77](https://aclanthology.org/2026.bea-1.77/).
- [W-NUT 2026](https://noisy-text.github.io/2026/); [MultiLexNorm2026 task và ERR](https://noisy-text.github.io/2026/multi-lexnorm.html); [demo chính thức](https://github.com/WeerayutBu/MultiLexNorm2026).
- [Curse of Multilinguality — 2026.wnut-1.22](https://aclanthology.org/2026.wnut-1.22/).
- [ViLexNorm gốc 2024](https://github.com/ngxtnhi/ViLexNorm); [paper nguồn dữ liệu VI](https://aclanthology.org/2024.eacl-long.85/). Đây là nguồn nền, không tính thành workshop 2026 thứ tư.
- [VarDial 2026 — chương trình và ngày tổ chức](https://sites.google.com/view/vardial-2026/program).
- [OcWikiDialects — 2026.vardial-1.4](https://aclanthology.org/2026.vardial-1.4/); [repo/data/models](https://github.com/DEFI-COLaF/OcWikiDialects).
- [OpenLID-v3 — 2026.vardial-1.23](https://aclanthology.org/2026.vardial-1.23/).

Sáu crop gốc có paper ID, trang PDF, bounding box và SHA-256 trong [figure manifest](https://github.com/nmquan22/ArchitectureReviewOlyAI2026/blob/main/research/workshops2026/figures.json). Ba sơ đồ còn lại do bộ ôn tập tự vẽ, thể hiện kiến trúc scratch đề xuất. Bấm từng hình để phóng to; đường link PDF mở đúng trang nguồn.
