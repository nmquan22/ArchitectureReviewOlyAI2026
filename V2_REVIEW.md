# CVv2 + NLPv2: đọc, kiểm tra và deploy thủ công

Bổ sung 100 CVv2 và 100 NLPv2, chia 20 họ vấn đề nghiên cứu. Các chương/mini-lab ban đầu được giữ nguyên. Trang chủ có liên kết sang `v2/index.html`.

Mỗi bài có vấn đề, động lực bước nâng cấp, cơ chế và phương trình, hình/bảng/đoạn trích nguồn gốc kèm cách đọc, mini-lab và câu hỏi ablation. Hình nguồn có PDF, trang, tọa độ vùng cắt trong `research/v2/figures.json`. Có thêm 20 sơ đồ cơ chế tự vẽ. Phân biệt rõ paper mô hình với paper dataset/benchmark; không gán một baseline đề xuất thành top solution của tác giả.

## Chạy và build

Dùng Python 3.12 cho đúng môi trường đã kiểm tra:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-v2.txt
python scripts/v2/run_labs.py
python scripts/build_site.py
python scripts/build_v2.py
python scripts/v2/validate.py
python -m http.server 8000 --directory docs
```

Mở `http://localhost:8000/v2/`. Code mặc định chạy trên tensor/dữ liệu tổng hợp, không tải checkpoint hay datasets. Một số bài dùng lớp mô hình thư viện cấu hình nhỏ; các bài khác cô lập toán tử hoặc decoder. Đây là kiểm tra cơ chế/API, không phải implementation đầy đủ của tất cả papers hoặc reproduction kết quả benchmark. Nguồn paper và giới hạn phạm vi nằm ngay trong từng bài.

Kiểm tra JavaScript/TeX tùy chọn:

```bash
npm install --prefix /tmp/v2-qa jsdom@26.1.0 katex@0.16.22
NODE_PATH=/tmp/v2-qa/node_modules node tests/v2_reader.test.cjs
```

Các kiểm tra DOM không thay cho đánh giá layout bằng trình duyệt thật. KaTeX trên website tải từ CDN phiên bản cố định; nếu CDN bị chặn thì công thức TeX vẫn xuất hiện để đọc. Hình, nội dung và code phục vụ từ repo.

## Merge và deploy bằng tay

1. Trên GitHub, review nhánh `v2-research` hoặc pull request tương ứng rồi merge vào `main` khi bạn muốn đưa nội dung lên site.
2. Giữ GitHub Pages dùng `main` và thư mục `/docs` nếu đó là cấu hình hiện tại của bạn. Không cần mở ảnh và Markdown ở hai cửa sổ.
3. Chờ Pages build/deployment hoàn tất rồi mở trang chủ, chọn **Mở bản đọc v2**. URL sau deployment: `https://nmquan22.github.io/ArchitectureReviewOlyAI2026/v2/`.

Thay đổi này không chứa workflow deploy, không chỉnh Pages settings và không thực hiện deployment. Hai workflow trong repo chỉ chạy kiểm tra và lưu báo cáo.

## Đọc các kết quả kiểm tra

- `outputs/v2/labs.json`: kết quả từng lab và SHA-256 code đã chạy.
- `outputs/v2/validation.json`: đủ 200 chương, code inline khớp `.py`, provenance và liên kết nội bộ.
- `outputs/v2/reader-qa.json`: kiểm tra DOM và cú pháp TeX; không tuyên bố browser rendering đã được kiểm tra.
- `research/v2/papers.json`: URL, số trang và SHA-256 của nguồn PDF đã dùng.

Các nguồn được tra cho bản biên soạn ngày 30/11/2026. Thứ tự học phản ánh quan hệ giải quyết hạn chế; không phải bảng xếp hạng SOTA và không mặc định mô hình mới luôn thắng mô hình cũ.
