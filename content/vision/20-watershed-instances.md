# Semantic → instance: connected components, distance và watershed

> VISION-20 · Instance · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Semantic mask chỉ biết foreground; instance mask gán mỗi vật một ID. Connected components hợp lý khi vật tách nhau. Nếu annotation gốc đã hợp hai vật thành một foreground blob, watershed có thể phân chia theo hình học nhưng không khôi phục chắc chắn danh tính bị mất.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Threshold + connected components | Hai vật dính thành một instance. | Tạo markers và watershed. |
| 2 | Distance transform peaks | Một vật dài có nhiều peak, gây over-split. | Seed/boundary learned hoặc merge có kiểm soát. |
| 3 | Instance-aware head | Cần nhãn instance thật để học tốt. | Mask R-CNN/query masks nếu data và budget phù hợp. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Semantic → instance: connected components, distance và watershed](../../docs/assets/diagrams/vision-20.svg)

Foreground probability p→threshold mask→distance tới background. Marker là các seed nội bộ; watershed trên −distance lan vùng từ seed trong foreground. Nhiều seed trong một vật làm over-split, thiếu seed làm under-split. Với sợi dài, cực đại distance có thể không tương ứng vật thật, nên watershed thường là baseline cần đánh giá. min_area là số pixel tối thiểu của vùng sau threshold/partition; đơn vị phụ thuộc resolution, không phải confidence.

## 4. Loss, decoding và metric

Train semantic dùng BCE/Dice; postprocess chọn theo metric instance. PQ = tổng IoU các cặp match / (TP+0.5FP+0.5FN), theo điều kiện match của evaluator. Dice semantic cao không đảm bảo PQ. Sweep threshold, min_area và seed separation trên val, giữ grid nhỏ để tránh overfit.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/20-watershed-instances.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
y,x=np.ogrid[:64,:64]
mask=((x-24)**2+(y-32)**2<16**2)|((x-42)**2+(y-32)**2<16**2)
distance=ndi.distance_transform_edt(mask)
peaks=peak_local_max(distance,min_distance=10,labels=mask)
seed=np.zeros_like(mask,dtype=bool); seed[tuple(peaks.T)]=True
markers,_=ndi.label(seed)
instances=watershed(-distance,markers,mask=mask)
assert instances.max()>=2
print('components',ndi.label(mask)[1],'watershed instances',instances.max())
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu components, inspect merge/split, sau đó watershed. Với solar filament hãy báo số vùng before/after và PQ theo object size. Nếu thay threshold làm tăng đáng kể hơn đổi backbone, ưu tiên ổn định postprocess trước.

## 7. Chẩn đoán failure mode

min_area lớn xóa vật thật nhỏ; đo recall nhóm nhỏ. Một vật bị cắt ở tile boundary cần stitch logits trước khi component/watershed, hoặc merge instance cẩn thận. Không chạy components từng tile rồi nối ID vô điều kiện.

## 8. Tự kiểm tra trước khi chuyển bài

Nếu chỉ có một foreground blob, có xác định chắc chắn số instance không? min_area=50 ở resolution512 và1024 có cùng ý nghĩa vật lý không?

## 9. Nguồn gốc và tài liệu chính thức

- [Watershed docs](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html) — Distance, markers và watershed.
- [Panoptic / PQ](https://arxiv.org/abs/1801.00868) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-instance](../../projects/cv-instance/README.md) và chạy [notebook từng bước](../../projects/cv-instance/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
