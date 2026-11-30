# Boundary và topology: Dice cao vẫn có thể đứt sợi

> VISION-19 · Segmentation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Vật mảnh như mạch máu hoặc solar filament cần liên thông, không chỉ đúng tổng diện tích. Target có thể gồm foreground, boundary và skeleton/distance tùy nguồn nhãn. Nếu đề chỉ cung cấp semantic mask, không được suy ra instance ID chắc chắn ở nơi các vật chạm nhau.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | BCE | Background nhiều; bỏ sót sợi mảnh ít bị phạt. | Thêm overlap Dice. |
| 2 | BCE + Dice | Một vết đứt ngắn ít đổi diện tích nhưng phá liên thông. | Boundary loss hoặc soft-clDice. |
| 3 | Topology loss mạnh | Có thể nối nhầm hai vật gần nhau. | Chấm đúng metric và kiểm tra bridge false positives. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Boundary và topology: Dice cao vẫn có thể đứt sợi](../../docs/assets/diagrams/vision-19.svg)

Dice soft dựa overlap probability và target. clDice xét skeleton dự đoán nằm trong GT và skeleton GT nằm trong dự đoán; soft-clDice dùng phép morphology khả vi xấp xỉ skeleton. Khác Dice: nó nhấn tính kết nối dọc trục, không đơn giản làm viền sắc hơn. Không suy ra mọi prediction thresholded đều được bảo đảm topology chỉ vì thêm loss này; giả thiết lý thuyết và tối ưu thực tế khác nhau. Boundary head học lớp viền có thể hỗ trợ tách vật dính nhưng cũng dễ bị lệch1pixel.

## 4. Loss, decoding và metric

Khởi đầu BCE+Dice, thử thêm λtopo nhỏ, tăng dần sau khi foreground ổn. Ghi Dice, clDice nếu đề dùng, PQ nếu instance và số vùng nối sai. Pixelwise loss đẹp không đủ khi evaluator yêu cầu object matching. Code dưới minh họa soft morphology một bước, chưa phải đầy đủ soft-clDice.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/19-boundary-topology.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
import torch.nn.functional as F
z=torch.randn(2,1,32,32,requires_grad=True)
y=torch.zeros_like(z); y[:,:,15:17,4:28]=1
p=z.sigmoid()
def erode(x):
    return torch.minimum(-F.max_pool2d(-x,(3,1),1,(1,0)),
        -F.max_pool2d(-x,(1,3),1,(0,1)))
# Soft morphological gradient là boundary proxy; không gắn nhãn clDice.
boundary=lambda x: F.max_pool2d(x,3,1,1)-erode(x)
loss=F.binary_cross_entropy_with_logits(z,y)
loss=loss+.1*F.l1_loss(boundary(p),boundary(y))
loss.backward()
assert torch.isfinite(z.grad).all()
print(float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Giữ backbone/crop để so loss. Visualize20 ảnh với skeleton overlay và nơi đứt/bridge. Chỉ thêm topology khi error analysis cho thấy đứt mạch, không phải khi bài chủ yếu false positive nền. Thử hard-negative crops có cả foreground và vùng gần nhầm.

## 7. Chẩn đoán failure mode

Loss mới kém: scale λ quá cao, skeleton target nhiễu hoặc crop cắt topology. Aug đàn hồi mạnh có thể đổi shape nhưng vẫn hợp biology tùy data; phải kiểm tra trên ảnh thật, không gọi mọi augment là “chuẩn y khoa”.

## 8. Tự kiểm tra trước khi chuyển bài

Tại sao một cầu nối giả có thể tăng Dice nhưng giảm PQ? Boundary proxy trong code khác full clDice ở đâu?

## 9. Nguồn gốc và tài liệu chính thức

- [clDice](https://arxiv.org/abs/2003.07311) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [clDice implementation tác giả](https://github.com/jocpae/clDice) — Đọc soft skeleton đầy đủ khi dùng loss thật.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-segmentation](../../projects/cv-segmentation/README.md) và chạy [notebook từng bước](../../projects/cv-segmentation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
