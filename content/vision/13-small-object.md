# Vật nhỏ: resolution, crop, tiling và stitching

> VISION-13 · Detection · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Object vài pixel sau resize có thể biến mất trước backbone. Có ảnh kích thước lớn, nhiều vật nhỏ, label ở tọa độ ảnh gốc. Crop/tiling là thay đổi sample space: phải cập nhật box, bỏ hoặc clip vật biên theo quy tắc rõ và undo coordinate khi ghép.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Resize toàn ảnh nhỏ | Tiết kiệm compute nhưng mất chi tiết vật nhỏ. | Crop tile ở độ phân giải gần gốc. |
| 2 | Tiles độc lập | Vật cắt biên và dự đoán trùng vùng overlap. | Overlap + chuyển tọa độ + global NMS. |
| 3 | Tăng tile overlap | Recall tăng nhưng chi phí inference tăng. | Chọn overlap theo kích thước vật và giới hạn thời gian. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Vật nhỏ: resolution, crop, tiling và stitching](../../docs/assets/diagrams/vision-13.svg)

Tile có offset(ox,oy): bbox_local=bbox_global−[ox,oy,ox,oy], rồi clip theo tile width/height. Ở inference cộng offset trở lại trước merge. Cần xử lý tiles cuối hàng để phủ hết ảnh. Overlap nên đủ để một vật gần biên xuất hiện đầy đủ ở tile kế bên. Nếu bbox loss học từ các mảnh vật bị clip quá nhỏ, model có thể học box vụn. Validation phải chạy cùng pipeline full-image inference để thấy lỗi stitching.

## 4. Loss, decoding và metric

Loss detector không đổi. Metric AP_small hoặc recall theo diện tích trước resize là chỉ báo chính. Tính thêm thời gian xử lý mỗi ảnh gốc và số tiles. NMS toàn ảnh sau merge; NMS từng tile không xóa được duplicate giữa tiles.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/13-small-object.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torchvision.ops import batched_nms
# Hai tile nhìn thấy cùng vật; chuyển về tọa độ toàn ảnh trước merge.
local = torch.tensor([[40.,20.,70.,60.],[8.,20.,38.,60.]])
offsets = torch.tensor([[0.,0.,0.,0.],[32.,0.,32.,0.]])
boxes = local + offsets
scores = torch.tensor([.9,.8]); labels=torch.tensor([1,1])
keep = batched_nms(boxes,scores,labels,.5)
assert len(keep)==1
print('global boxes',boxes.tolist(),'kept',keep.tolist())
```

## 6. Thử nghiệm trong ngân sách 5 giờ

So resize1x với tiles512/768 theo GPU thực. Thử overlap15–25% như khoảng khởi đầu, không phải cấu hình tối ưu có sẵn. Tách hiệu quả resolution với hiệu quả oversample positive bằng cách giữ số object thấy tương đương khi so.

## 7. Chẩn đoán failure mode

Sai box dịch cả ảnh: quên offset hoặc scale. Thiếu vật biên: tile coverage không kín. False positive tăng: negative tiles khác train; thêm hard negatives từ train, không khai thác private labels.

## 8. Tự kiểm tra trước khi chuyển bài

Tại sao val trên tile có thể đẹp nhưng val toàn ảnh kém? Khi nào clip bbox ở biên tạo nhãn sai ý nghĩa?

## 9. Nguồn gốc và tài liệu chính thức

- [Torchvision detection tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html) — Hợp đồng Dataset, list images, boxes, labels và masks.
- [Torchvision ops](https://docs.pytorch.org/vision/main/ops.html) — Box geometry và class-aware NMS.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-detection](../../projects/cv-detection/README.md) và chạy [notebook từng bước](../../projects/cv-detection/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
