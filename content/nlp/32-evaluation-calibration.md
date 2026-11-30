# Validation, calibration và ensemble: tối ưu quyết định có bằng chứng

> NLP-32 · Evaluation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Metric là định nghĩa thành công của đề, split là mô phỏng test. Group-aware splits, dedup và deterministic label mapping là một phần solution. Score public test nhỏ có variance, không dùng nó làm nhãn để suy cấu trúc private rồi tune vô hạn.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Một random split | Có thể leakage nguồn, agent, template hoặc document. | Group/stratified split phù hợp deployment. |
| 2 | Model logits → argmax0.5 | Threshold/calibration chưa phù hợp metric. | Tune held-out/OOF decisions và lưu raw predictions. |
| 3 | Nhiều experiments | Chọn điểm val cao nhất sau quá nhiều lần thử có thể overfit validation. | Giới hạn search, báo kết quả nhiều seeds và giữ final holdout nếu đủ dữ liệu. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

Temperature scaling chia logits cho T>0, fit T trên calibration data để giảm NLL. Multiclass argmax không đổi nhưng probabilities đổi; điều này ảnh hưởng confidence, threshold và ensemble. Multi-label threshold tuning để tối đa F1 là quyết định khác với probability calibration.

Mean probability ensemble cần cùng sample IDs và class order; generation còn cần cùng prefix và vocabulary. Error correlation quyết định diversity: hai model khác tên nhưng sai cùng mẫu có thể bổ sung ít hơn một model nhỏ với tín hiệu khác.

## 4. Loss, decoding và metric

Macro-F1, micro-F1, accuracy, RMSE, cF1 và AP phục vụ các định nghĩa thành công khác nhau. Calibration NLL/ECE không thay task metric. Khi val nhỏ, không coi chênh lệch vài phần nghìn là chắc chắn. Weighted CE có thể tăng minority recall và giảm overall accuracy, cần đọc đúng tradeoff theo metric đề.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/32-evaluation-calibration.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from sklearn.metrics import f1_score
z1=torch.tensor([[3.,1.],[1.,3.],[2.,1.],[1.,2.]])
z2=torch.tensor([[2.,0.],[0.,2.],[1.,2.],[0.,3.]])
y=torch.tensor([0,1,0,1])
p=(z1.softmax(-1)+z2.softmax(-1))/2
pred=p.argmax(-1)
score=f1_score(y.numpy(),pred.numpy(),average='macro')
T=torch.tensor(1.5)
assert torch.equal(z1.argmax(-1),(z1/T).argmax(-1))
print('toy macro-F1',score,'NLL',float(torch.nn.functional.nll_loss(p.log(),y)))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Lưu validation predictions mỗi run với config, seed, split checksum, thời gian và metric. Thử ensemble hai models trên val trước khi train thêm. Chọn checkpoint theo metric thật và validate output schema. Sau hai thử nghiệm cùng giả thuyết không cải thiện, quay lại đọc các ví dụ sai.

## 7. Chẩn đoán failure mode

Ensemble tụt điểm: kiểm tra ID alignment, class mapping, logits/probabilities hoặc một model quá yếu. Threshold đẹp trên val nhưng tụt test có thể do val quá nhỏ hoặc domain drift. Không đổi split giữa chừng rồi so trực tiếp điểm cũ/mới như cùng thước đo.

## 8. Tự kiểm tra trước khi chuyển bài

Temperature scaling có đổi multiclass argmax không? Hai model điểm ngang nhau nhưng lỗi giống nhau có giúp ensemble nhiều không?

## 9. Nguồn gốc và tài liệu chính thức

- [Scikit-learn metrics](https://scikit-learn.org/stable/modules/model_evaluation.html) — Averaging, F1 và regression metrics.
- [Temperature scaling](https://arxiv.org/abs/1706.04599) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
