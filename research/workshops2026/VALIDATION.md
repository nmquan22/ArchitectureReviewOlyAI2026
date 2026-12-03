# Kiểm tra NLP workshops 2026

Ngày kiểm tra: 03/12/2026. Phạm vi: chất lượng nội dung, provenance, code cơ chế và giao diện; không phải tái hiện winner hoặc GPU benchmark.

- 3 workshop đúng năm: BEA, W-NUT, VarDial; 14 bước có tên mô tả; 22 Python cells hiển thị inline.
- 6 crop paper có URL/PDF page/bounding box/hash ảnh và PDF; 3 sơ đồ SVG tự vẽ. Không đưa toàn văn PDF hay abstract vào repo.
- 4 code audits pin commit và Git blob SHA. Các module teaching được ghi rõ là code tự viết.
- `scripts/validate_workshops2026.py`: coverage, syntax, inline module drift, figure bytes, local route và tab trên toàn bộ reader.
- `tests/workshops_mechanisms.py`: source-position alignment, split/merge/target rỗng; ERR TP/FP/FN/TN và trường hợp không có gold edit; bất biến khi thêm PAD; causal mask; gradient qua các nhánh; dừng EOS. Đã chạy qua trên CPU PyTorch 2.6.0.
- Chạy tuần tự 5 cell BEA trên dữ liệu ES thật: 6.091 train / 677 dev, revision `71010c7209f6b00ff29017a810fade9d78fe9578`. RMSE dev: mean 1,91534897; char Ridge 1,78651265; numeric Ridge 1,65523423; OOF fusion 1,61498091. Đây là sanity run một cấu hình, không tune trên test, không benchmark neural.
- Chạy tuần tự 6 cell VarDial: đọc release ZIP thật, kiểm tra tách article; dùng subset 1.913 train / 400 dev để kiểm runtime SVM, FeatureUnion, class weighting và calibration CV theo article. Điểm subset không dùng thay score WIKI/CONCAT đầy đủ.
- Kiểm tra trình duyệt qua preview được quản lý: 35 tổ hợp (7 loại trang × 360/390/768/1024/1440 px), mỗi trang đủ 5 tab, đúng tab active, không có link tab vượt khung hoặc document overflow. Đã xem trực tiếp bản desktop và frame mobile 360 px.
- Kiểm tra tương tác: mở/đóng menu mobile và chọn W-NUT; tìm `StratifiedGroupKFold` chỉ còn VarDial; Copy cell khớp clipboard; đổi theme; phóng to crop paper và sơ đồ scratch, đóng dialog.
- Các validator hiện có của handbook, SemEval 2024/2025/2026, V2, projects và cơ chế SemEval tiếp tục qua. Không chạy lại toàn bộ model cũ vì thay đổi của chúng chỉ là thanh điều hướng.

## Dữ liệu và khả năng tái lập

BEA CSV tải công khai được. OcWikiDialects release ZIP tải được; WIKI-only khác CONCAT nhiều nguồn trong paper. FORUM của tác giả cần xin quyền sử dụng; không gán score CONCAT cho ZIP WIKI.

HF `weerayut/multilexnorm2026-full-pub`, revision `52d772fbd13a61b7e9be3306c908eccea34c41a7`: metadata công khai xác nhận các trường `raw`, `norm`, `lang`, ba split và trạng thái `gated=auto`. Tải Parquet ẩn danh trả HTTP 401. Chưa chạy training/evaluation trên dữ liệu 2026 này; cell loader cần quyền HF của người chạy. Không lách quyền bằng mirror, không tự gán nhãn hoặc score cho dữ liệu chưa đọc.

Các cell neural là class + training step, cần collate theo tensor contract; đã kiểm cơ chế trên tensor tổng hợp, chưa chạy full-train 5 giờ. Kết quả paper pretrained và scratch được tách rõ; mọi ngân sách thời gian/lựa chọn nâng cấp trong chương là đề xuất thực hành.

## Tái kiểm tra

```bash
python scripts/build_site.py
python scripts/build_v2.py
python scripts/build_projects.py
python scripts/validate_repo.py
python scripts/validate_workshops2026.py
python tests/workshops_mechanisms.py
python scripts/validate_semeval2024.py
python scripts/validate_semeval_editions.py
python tests/semeval_mechanisms.py
python scripts/validate_projects.py
python scripts/v2/validate.py
```
