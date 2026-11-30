# Kiểm tra đã thực hiện

Ngày: 30/11/2026. Đây là kiểm tra API và tính toàn vẹn nội dung, không phải benchmark dữ liệu thi.

- 64/64 ví dụ độc lập chạy thành công trên CPU, offline mode, không tải checkpoint/dataset.
- Python 3.12.14, torch 2.6.0+cpu, torchvision 0.21.0+cpu, transformers 4.51.3, SMP 0.5.0.
- 64 chương, 4 hướng dẫn, 69 trang HTML; XML của64 sơ đồ, local links và fragments hợp lệ.
- Inline code khớp chính xác file.py tương ứng; mọi file Python parse được.
- Vòng train đồ chơi12epochs đạt val accuracy0.921875 và lưu checkpoint đầy đủ. Đây là synthetic task, không quy đổi sang điểm thi.

Log từng ví dụ: `tests/example-report.json`. Ví dụ có thể chỉ kiểm tra một cơ chế thay vì model đầy đủ; phạm vi ghi trong từng chương. Chưa train/benchmark các kiến trúc trên dataset thực, chưa xác nhận runtime GPU5h. Workflow CI cũng chạy lại ví dụ để phát hiện thay đổi môi trường.
