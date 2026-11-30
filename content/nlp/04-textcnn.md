# TextCNN: học n-gram bằng convolution

> NLP-04 · Encoder · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Text classification với IDs[B,L], label[B]. TextCNN xem embedding sequence như tín hiệu 1 D, kernel theo chiều token. Khác vision CNN: không xem hai chiều token và embedding như hai chiều không gian có tính tịnh tiến tương đương.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Mean embedding | Không phân biệt “not good” và “good”. | Conv kernel2/3/5 phát hiện cụm từ. |
| 2 | Conv + global max | Giữ có/không một pattern nhưng mất vị trí và thứ tự xa. | BiLSTM/attention khi cần composition dài. |
| 3 | Nhiều kernel + dropout | Data nhỏ dễ học lexical shortcut. | So char/word n-gram và split mới trước tăng width. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc TextCNN: học n-gram bằng convolution](../../docs/assets/diagrams/nlp-04.svg)

Embedding[B,L,D] transpose→[B,D,L] cho Conv 1 d(in_channels=D,out_channels=F,kernel_size=k). Mỗi filter học một mẫu k-token; activation rồi max theo time tạo featureF. Ghép nhiều k thành vector. Padding positions phải được xử lý khi pooling; code tối giản dùng input không PAD. Nếu sentence ngắn hơn kernel, cần pad hoặc kernel nhỏ. TextCNN không có recurrent state và song song tốt trên GPU.

## 4. Loss, decoding và metric

CE, hoặc BCE khi nhãn độc lập. Macro-F1 theo class, errors theo negation/length. Với padding được thêm trước conv, phải tránh window toàn PAD tạo max lớn nhờ bias; mask cửa sổ hợp lệ hoặc thiết kế convolution/pooling cẩn thận.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/04-textcnn.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
emb=nn.Embedding(100,32)
convs=nn.ModuleList([nn.Conv1d(32,16,k) for k in (2,3,4)])
head=nn.Linear(48,3)
ids=torch.randint(1,100,(2,12)) # không padding trong demo
h=emb(ids).transpose(1,2)
f=torch.cat([torch.relu(c(h)).amax(-1) for c in convs],dim=-1)
z=head(f); loss=nn.functional.cross_entropy(z,torch.tensor([0,2]))
loss.backward(); assert f.shape==(2,48)
print(tuple(z.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Thử kernels3,4,5 hoặc2,3,4, mỗiF64–128, D128. Đây là lựa chọn thực dụng cho train scratch 5 h. Giữ embedding/random seed khi so pooling. Không cần transformer nếu lỗi còn do class imbalance/tokenization.

## 7. Chẩn đoán failure mode

Kernel quá lớn với câu ngắn: runtime error. Max feature từ PAD: batch length ảnh hưởng prediction. Score train cao mà cross-topic val thấp: lexical shortcut hơn là thiếu attention.

## 8. Tự kiểm tra trước khi chuyển bài

TextCNN giữ những thông tin gì sau global max? Vì sao kết quả có thể đổi khi cùng câu được pad dài hơn?

## 9. Nguồn gốc và tài liệu chính thức

- [TextCNN](https://arxiv.org/abs/1408.5882) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
