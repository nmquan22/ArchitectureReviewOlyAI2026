# Video classification: frame CNN → temporal pooling → sequence model

> VISION-28 · Video · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Một clip gồm T frames[B,T,3,H,W], nhãn action[B]. Sampling rate và clip length là một phần input, không chỉ augmentation. Hai clip có cùng frames nhưng thứ tự khác có thể biểu diễn hành động khác nhau.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Một frame classifier | Không phân biệt hành động cần chuyển động. | Gom nhiều frame rồi temporal pooling. |
| 2 | Mean pooling features | Bất biến thứ tự, không biết trước/sau. | GRU/LSTM, temporal conv hoặc transformer có position. |
| 3 | 3D CNN / temporal attention | Compute tăng và dễ học scene shortcut. | Chọn temporal coverage theo lỗi, không chỉ tăng T. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Video classification: frame CNN → temporal pooling → sequence model](../../docs/assets/diagrams/vision-28.svg)

Frame encoder dùng chung đưa[B×T,3,H,W]→[B,T,D]. Mean pooling rẻ, GRU giữ thứ tự; transformer cần position và padding mask. 3D conv dùng kernel theo cả thời gian và không gian, khai thác chuyển động cục bộ. Frame sampling quá thưa bỏ động tác nhanh; quá dày làm clip coverage ngắn. Nếu train CNN feature rồi detach để cache, backbone không còn được cập nhật qua sequence loss.

## 4. Loss, decoding và metric

CE cho một action, BCE cho nhiều action đồng thời. Metric clip/video top1 hoặc mAP tùy annotation; chia theo video/subject. Multi-clip inference trung bình logits/probs theo val choice và budget, không mặc định số clip càng nhiều càng tốt.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/28-video-action.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
frame=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),nn.Flatten())
temporal=nn.GRU(16,32,batch_first=True)
head=nn.Linear(32,4)
x=torch.randn(2,5,3,32,32)
f=frame(x.flatten(0,1)).reshape(2,5,16)
_,h=temporal(f); z=head(h[-1])
loss=nn.functional.cross_entropy(z,torch.tensor([0,3])); loss.backward()
assert z.shape==(2,4)
print(tuple(f.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Baseline4–8 frames + small CNN + mean; nếu nhầm action ngược chiều, thử GRU với cùng features. So clip coverage dài hơn trước khi tăng spatial resolution. Profile decode video vì CPU/I/O thường là bottleneck.

## 7. Chẩn đoán failure mode

Random split frames gây leakage rất nặng. Aug spatial phải nhất quán theo clip để tránh motion giả. Temporal reversal có thể đổi label, ví dụ mở/đóng cửa.

## 8. Tự kiểm tra trước khi chuyển bài

Mean pooling có phân biệt clip đảo thứ tự không? Vì sao augment spatial độc lập từng frame có thể làm model học chuyển động giả?

## 9. Nguồn gốc và tài liệu chính thức

- [Torchvision: model API](https://docs.pytorch.org/vision/main/models.html) — API khởi tạo model; weights=None. Với detection/segmentation cần tắt cả weights_backbone.
- [Torchvision video models](https://docs.pytorch.org/vision/main/models/video_resnet.html) — 3D CNN và video model API.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-video](../../projects/cv-video/README.md) và chạy [notebook từng bước](../../projects/cv-video/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
