# Vision + instruction: robot policy, object tokens và task stage

> VISION-32 · Multimodal · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Input gồm grid/image, English instruction, robot ID; output6 actions single-label. Snapshot có thể giữa nhiệm vụ. Không suy ra lịch sử không được cung cấp; model cần nhận biết stage từ trạng thái hiện tại như carrying/token/object relation và robot direction.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | CNN + text pooling + concat | Global pooling làm loãng hướng robot và vật nhỏ. | Giữ spatial/object tokens và vị trí. |
| 2 | Cross-attention instruction↔grid | Biết target nhưng có thể bỏ nhiệm vụ chưa hoàn tất. | Thêm stage/state readout nếu quan sát hoặc nhãn cho phép. |
| 3 | Stage-conditioned action | Pseudo stage sai có thể ép model sai policy. | Ablation stage auxiliary vs latent attention, giữ action supervision chính. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Vision + instruction: robot policy, object tokens và task stage](../../docs/assets/diagrams/vision-32.svg)

Grid8×8 thường đã là biểu diễn symbolic rất gọn: embed cell/object/color/direction thay vì CNN lớn trên ảnh render nếu đề cho grid. Text encoder tạo token instructions; cross-attention dùng query từ task/robot token để đọc grid tokens, sau đó concat robot ID embedding ra action logits. Stage branch chỉ được dùng GT quan sát hợp lệ hoặc label tạo được từ state; không được nhìn future action. Khi rotate board, tọa độ, robot orientation, instruction direction và action mapping phải đồng biến; nếu không bảo toàn chắc chắn, bỏ augment đó.

## 4. Loss, decoding và metric

CE6 actions, cân bằng lớp chỉ là một ablation. Action accuracy theo robot, instruction family và state(stage) để phát hiện shortcut. Weighted CE có thể tăng recall action hiếm nhưng giảm overall accuracy. Ensemble logits/probs cần đúng class mapping.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/32-multimodal-robot.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
cell=nn.Embedding(20,32); pos=nn.Embedding(64,32)
word=nn.Embedding(100,32); robot=nn.Embedding(6,8)
read=nn.MultiheadAttention(32,4,batch_first=True)
head=nn.Linear(40,6)
grid=cell(torch.randint(0,20,(2,64)))+pos(torch.arange(64))[None]
instruction=word(torch.randint(1,100,(2,10)))
query=instruction.mean(1,keepdim=True)
state,_=read(query,grid,grid,need_weights=False)
z=head(torch.cat([state[:,0],robot(torch.tensor([0,5]))],-1))
loss=nn.functional.cross_entropy(z,torch.tensor([2,4])); loss.backward()
assert z.shape==(2,6)
print(tuple(z.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Giữ bản60đ của bạn làm chuẩn; thử token readout cho vật cần nhặt, sau đó stage awareness riêng. So cùng split theo scene/instruction template nếu có. Không đổi rotation, loss và head cùng lúc; lưu confusion matrix theo robot/direction.

## 7. Chẩn đoán failure mode

Đúng vật sai hành động: orientation hoặc policy riêng robot. Không nhặt token trước mission: model thiếu task-stage readout. Attention map đẹp không chứng minh model suy luận đúng; can thiệp target/token và xem action thay đổi hợp lý.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao rotate board mà không đổi orientation/action gây nhãn sai? Stage nào quan sát được và stage nào chỉ là giả thuyết của model?

## 9. Nguồn gốc và tài liệu chính thức

- [IOAI official tasks](https://github.com/IOAI-official) — Nguồn task gốc; kiểm tra mirror cụ thể trước suy ra schema.
- [Transformer](https://arxiv.org/abs/1706.03762) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-robot](../../projects/cv-robot/README.md) và chạy [notebook từng bước](../../projects/cv-robot/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
