# Optical flow estimation

## Mục tiêu và phạm vi

Project luyện một pipeline hoàn chỉnh trên **dữ liệu thật do bạn chuẩn bị**, từ manifest tới model/algorithm, đánh giá và prediction. Baseline được đặt tên theo cơ chế thực sự có code; các paper trong chương liên quan là tuyến nâng cấp cần nghiên cứu, không được mặc định là đã tái hiện trong baseline này.

## Lịch sử và động cơ

Template matching → brightness constancy/Horn–Schunck → learned shared features/FlowNetC → correlation và iterative refinement.

Mỗi bước giải một giới hạn: trước khi chọn phương pháp sau, xác định lỗi của phương pháp trước trên validation. Đọc chương liên quan bên dưới để xem phương trình, giả định, hình paper và phần mini-lab riêng của cơ chế đó. Giữ cả baseline đơn giản làm đối chứng.

## Pipeline, tensor và supervision

Hai frames → shared CNN stride 4 → L2-normalized local correlation volume → residual flow update → warp feature frame 2 → lặp refinement → upsample và đổi flow từ feature pixels sang image pixels. Không gắn tên RAFT cho baseline local-correlation này.

Implementation cần đọc: [data.py](../../olympic/data.py), [vision.py](../../olympic/vision.py), [nlp.py](../../olympic/nlp.py), [tasks.py](../../olympic/tasks.py), [engine.py](../../olympic/engine.py), [inference.py](../../olympic/inference.py). Tìm theo task `flow` trong make_model và step để theo đường forward/target/loss/decoder, rồi đọc nhánh predict độc lập không cần test labels.

## Theo đường đi của thông tin

Horn–Schunck dùng giả thiết brightness constancy và smoothness. Tuyến deep learning học feature bền vững hơn brightness, nhưng vẫn phải tìm correspondence. Shared weights làm hai ảnh được biểu diễn trong cùng feature space; hai encoders độc lập có thể tạo hệ tọa độ feature không thống nhất.

Với images B×2×3×H×W, encoder tạo a,b dạng B×C×h×w. Cost volume lưu dot product giữa a(p) và b(p+δ), với δ trong [-r,r]². Output có (2r+1)² channels; channel biểu diễn displacement candidate, không phải semantic class. Tăng r tăng memory/compute theo bình phương. RAFT dùng all-pairs correlation và cách truy vấn/refine khác; baseline của project chỉ dùng local window.

`warp(b, flow)` lấy feature frame 2 tại p+flow(p), căn nó về frame 1. Flow ở đây đang tính bằng feature pixels. Update network nhìn feature frame 1, volume đã warp và current flow để dự đoán residual displacement. Cuối cùng bilinear upsample và nhân từng thành phần bằng W/w, H/h. Chỉ resize tensor mà không đổi vector magnitude sẽ làm prediction sai units.

Loss training là tổng weighted L1 qua intermediate predictions, chỉ trên valid pixels. Metric EPE lấy norm Euclidean của (u_pred-u_gt,v_pred-v_gt), cộng qua toàn bộ valid pixels rồi chia số pixels, không trung bình loss batch để giả làm EPE. Occluded/invalid pixels cần đúng dataset mask; self-supervised photometric loss là một extension có giả định khác supervised flow GT.

Có adapter FlyingChairs official split và Sintel scene split trong `scripts/prepare_project_data.py`. Notebook vẽ GT/predicted flow bằng `flow_to_image`, EPE map và zero-flow baseline. Khi motion vượt search radius hoặc vùng texture lặp, xem correlation peaks và coarse scale trước khi tăng depth.

## Dataset và hợp đồng dữ liệu

Nguồn luyện phù hợp: **FlyingChairs (official split), FlyingThings3D hoặc MPI Sintel (scene split)**. Dùng split chính thức hoặc tách patient/video/document/identity theo task. Dataset lớn cần tải trước và kiểm tra điều kiện sử dụng của nguồn; project không tự tải dữ liệu hoặc checkpoint khi import/train.

Mỗi dòng JSONL là một mẫu:

```json
{"id": "sample-0001", "x": ["frames/a.png", "frames/b.png"], "y": "flow/a.flo", "valid": "valid/a.png"}
```

Paths tương đối được giải từ thư mục manifest; `.npy` giữ nguyên thứ tự trục ghi trong schema. RGB images thành CHW float [0,1]. Dense targets và input cùng geometry; flow/disparity giữ units pixel. Nếu các ảnh khác kích thước, dùng batch_size=1 hoặc chuẩn bị resize/crop/buckets có target transform đúng. Text dùng whitespace words; spans/heads/tags phải giữ indexing này. Train-only vocabulary được lưu cùng checkpoint.

File train/valid cần supervision của task. Test bỏ target labels, giữ input cần thiết như given entities, question/candidates hoặc first mask hợp lệ. Với few-shot, support manifest giữ nhãn và test/query bỏ nhãn. Split checker từ chối ID hoặc group trùng nếu field group có mặt.

## Chạy

Từ repository root sau khi cài [requirements-projects.txt](../../requirements-projects.txt):

```bash
python -m olympic.run train --config projects/cv-flow/config.json --train data/cv-flow/train.jsonl --valid data/cv-flow/valid.jsonl --output runs/cv-flow
python -m olympic.run predict --checkpoint runs/cv-flow/best.pt --data data/cv-flow/test.jsonl --output runs/cv-flow/predictions.json
```

Mở [practice.ipynb](practice.ipynb) để chạy lần lượt các bước và sửa paths. Config nằm trong [config.json](config.json). Một GPU tự được chọn khi có CUDA; CPU phù hợp kiểm tra nhỏ. Không có cam kết runtime 5 giờ trên dataset/GPU chưa đo.

Configs ablation đã có: đổi từng tham số trong config.json và lưu thành file mới. Chạy cùng train/validation manifests và khác output directory để giữ kết quả đối chứng.

## Loss, đánh giá và artifacts

Runner chọn checkpoint bằng **epe** trên validation. Loss và decoder được triển khai theo nhánh task, không suy metric từ training loss. Dataset/evaluator cụ thể có thể yêu cầu adaptation: AP nội bộ không hỗ trợ COCO crowd/area/maxDets; QA word-span exact chưa phải SQuAD EM/F1; coreference dùng pair-F1; relation baseline dùng given entities; generation/SSL loss chỉ là diagnostic. Khi nộp bài, dùng official evaluator và output schema của BTC.

Training lưu best.pt, last.pt, vocabulary, history, split hashes và runtime/VRAM. Resume kiểm tra config/vocabulary/data. Inference xuất mỗi record theo ID gốc; dense outputs là `.npy` với JSON index. JSON index là interchange format để viết formatter theo đề, không được coi là submission universal. Không có score benchmark điền sẵn.

## Ablation trong 5 giờ

radius, iterations, photometric loss, occlusion/valid mask và shared encoder là các ablation riêng. So EPE với zero-flow; kiểm tra dấu warp và vector scale trước train.

0–30 phút: inspect schema/metric, overlay và overfit tiny subset. 30–90 phút: baseline thật và frozen validation predictions. 90–210 phút: 2–3 thay đổi có hypothesis riêng, ghi seconds và VRAM. 210–270 phút: train cấu hình tốt và kiểm inference từ checkpoint mới load. 270–300 phút: chạy formatter/evaluator, kiểm IDs, shape và giữ baseline fallback. Điều chỉnh theo thời gian đo thật.

## Debug và bài tập

1. Tự viết input/target/logit shape của một mẫu và một batch; xác định label IDs, mask và units.
2. Làm model overfit một nhóm nhỏ, xem prediction trực tiếp thay vì chỉ xem scalar loss.
3. Chọn một lỗi validation có tính hệ thống; đề xuất đúng một thay đổi và một đối chứng.
4. Chạy inference khi đã xóa toàn bộ test targets; kiểm tra output count/order.
5. Tái hiện baseline độc lập trước khi thêm cơ chế paper. Ghi rõ phần nào đã implement, phần nào đang là extension và nguồn supervision nào được phép.

## Chương và nguồn gốc liên quan

- [cvv2-023: Optical flow qua all-pairs correlation và recurrent refinement](../../content/cvv2/023-raft.md)
- [cvv2-024: Optical flow: pyramid, warping và cost volume](../../content/cvv2/024-pwc-net.md)
- [cvv2-033: Tracking any point: matching và occlusion-aware refinement](../../content/cvv2/033-tapir.md)
- [cvv2-034: Joint point tracking và tương tác giữa trajectories](../../content/cvv2/034-cotracker.md)
- [cvv2-040: Video interpolation: intermediate flow và occlusion-aware synthesis](../../content/cvv2/040-rife.md)
