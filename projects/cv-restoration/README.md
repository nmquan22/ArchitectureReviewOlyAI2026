# Denoising và super-resolution

## Mục tiêu và phạm vi

Project luyện một pipeline hoàn chỉnh trên **dữ liệu thật do bạn chuẩn bị**, từ manifest tới model/algorithm, đánh giá và prediction. Baseline được đặt tên theo cơ chế thực sự có code; các paper trong chương liên quan là tuyến nâng cấp cần nghiên cứu, không được mặc định là đã tái hiện trong baseline này.

## Lịch sử và động cơ

Nội suy → residual CNN → học upsampling → gating/attention và degradation phù hợp.

Mỗi bước giải một giới hạn: trước khi chọn phương pháp sau, xác định lỗi của phương pháp trước trên validation. Đọc chương liên quan bên dưới để xem phương trình, giả định, hình paper và phần mini-lab riêng của cơ chế đó. Giữ cả baseline đơn giản làm đối chứng.

## Pipeline, tensor và supervision

Conv stem → nhiều gated residual blocks → Conv/PixelShuffle → cộng bicubic nếu bật residual. scale=1 cho denoising, scale>1 cho SR. Đây là gated residual baseline, không phải implementation nguyên bản NAFNet/Restormer/SwinIR.

Implementation cần đọc: [data.py](../../olympic/data.py), [vision.py](../../olympic/vision.py), [nlp.py](../../olympic/nlp.py), [tasks.py](../../olympic/tasks.py), [engine.py](../../olympic/engine.py), [inference.py](../../olympic/inference.py). Tìm theo task `restoration` trong make_model và step để theo đường forward/target/loss/decoder, rồi đọc nhánh predict độc lập không cần test labels.

## Dataset và hợp đồng dữ liệu

Nguồn luyện phù hợp: **DIV2K, BSD68 hoặc cặp LR/HR aligned của đề**. Dùng split chính thức hoặc tách patient/video/document/identity theo task. Dataset lớn cần tải trước và kiểm tra điều kiện sử dụng của nguồn; project không tự tải dữ liệu hoặc checkpoint khi import/train.

Mỗi dòng JSONL là một mẫu:

```json
{"id": "sample-0001", "x": "lr/a.png", "y": "hr/a.png"}
```

Paths tương đối được giải từ thư mục manifest; `.npy` giữ nguyên thứ tự trục ghi trong schema. RGB images thành CHW float [0,1]. Dense targets và input cùng geometry; flow/disparity giữ units pixel. Nếu các ảnh khác kích thước, dùng batch_size=1 hoặc chuẩn bị resize/crop/buckets có target transform đúng. Text dùng whitespace words; spans/heads/tags phải giữ indexing này. Train-only vocabulary được lưu cùng checkpoint.

File train/valid cần supervision của task. Test bỏ target labels, giữ input cần thiết như given entities, question/candidates hoặc first mask hợp lệ. Với few-shot, support manifest giữ nhãn và test/query bỏ nhãn. Split checker từ chối ID hoặc group trùng nếu field group có mặt.

## Chạy

Từ repository root sau khi cài [requirements-projects.txt](../../requirements-projects.txt):

```bash
python -m olympic.run train --config projects/cv-restoration/config.json --train data/cv-restoration/train.jsonl --valid data/cv-restoration/valid.jsonl --output runs/cv-restoration
python -m olympic.run predict --checkpoint runs/cv-restoration/best.pt --data data/cv-restoration/test.jsonl --output runs/cv-restoration/predictions.json
```

Mở [practice.ipynb](practice.ipynb) để chạy lần lượt các bước và sửa paths. Config nằm trong [config.json](config.json). Một GPU tự được chọn khi có CUDA; CPU phù hợp kiểm tra nhỏ. Không có cam kết runtime 5 giờ trên dataset/GPU chưa đo.

Configs ablation đã có: sr-x4. Chạy cùng train/validation manifests và khác output directory để giữ kết quả đối chứng.

## Loss, đánh giá và artifacts

Runner chọn checkpoint bằng **psnr** trên validation. Loss và decoder được triển khai theo nhánh task, không suy metric từ training loss. Dataset/evaluator cụ thể có thể yêu cầu adaptation: AP nội bộ không hỗ trợ COCO crowd/area/maxDets; QA word-span exact chưa phải SQuAD EM/F1; coreference dùng pair-F1; relation baseline dùng given entities; generation/SSL loss chỉ là diagnostic. Khi nộp bài, dùng official evaluator và output schema của BTC.

Training lưu best.pt, last.pt, vocabulary, history, split hashes và runtime/VRAM. Resume kiểm tra config/vocabulary/data. Inference xuất mỗi record theo ID gốc; dense outputs là `.npy` với JSON index. JSON index là interchange format để viết formatter theo đề, không được coi là submission universal. Không có score benchmark điền sẵn.

## Ablation trong 5 giờ

scale, residual on/off, depth và degradation phải thử riêng. Báo PSNR trên cùng color space/range/crop border; xem bicubic oracle trước.

0–30 phút: inspect schema/metric, overlay và overfit tiny subset. 30–90 phút: baseline thật và frozen validation predictions. 90–210 phút: 2–3 thay đổi có hypothesis riêng, ghi seconds và VRAM. 210–270 phút: train cấu hình tốt và kiểm inference từ checkpoint mới load. 270–300 phút: chạy formatter/evaluator, kiểm IDs, shape và giữ baseline fallback. Điều chỉnh theo thời gian đo thật.

## Debug và bài tập

1. Tự viết input/target/logit shape của một mẫu và một batch; xác định label IDs, mask và units.
2. Làm model overfit một nhóm nhỏ, xem prediction trực tiếp thay vì chỉ xem scalar loss.
3. Chọn một lỗi validation có tính hệ thống; đề xuất đúng một thay đổi và một đối chứng.
4. Chạy inference khi đã xóa toàn bộ test targets; kiểm tra output count/order.
5. Tái hiện baseline độc lập trước khi thêm cơ chế paper. Ghi rõ phần nào đã implement, phần nào đang là extension và nguồn supervision nào được phép.

## Chương và nguồn gốc liên quan

- [vision-31: Restoration: denoising và super-resolution bằng residual CNN](../../content/vision/31-restoration-super-resolution.md)
- [cvv2-041: Restoration không nonlinear activation: multiplicative gating](../../content/cvv2/041-nafnet.md)
- [cvv2-042: High-resolution restoration qua transposed channel attention](../../content/cvv2/042-restormer.md)
- [cvv2-043: Local-window transformer cho image restoration](../../content/cvv2/043-swinir.md)
- [cvv2-044: Blind super-resolution và mô hình hóa degradation thực tế](../../content/cvv2/044-real-esrgan.md)
- [cvv2-045: Multi-stage restoration và supervised feature refinement](../../content/cvv2/045-mprnet.md)
- [cvv2-046: Zero-reference enhancement với differentiable curve estimation](../../content/cvv2/046-zero-dce.md)
- [cvv2-047: Illumination-guided restoration và Retinex decomposition](../../content/cvv2/047-retinexformer.md)
- [cvv2-048: Large-mask inpainting với Fourier receptive field](../../content/cvv2/048-lama.md)
- [cvv2-049: Denoising khi cả input lẫn target đều nhiễu](../../content/cvv2/049-noise2noise.md)
- [cvv2-050: Blind-spot denoising và conditional independence](../../content/cvv2/050-noise2self.md)
- [cvv2-051: Learning RAW-to-RGB: packing Bayer và camera pipeline](../../content/cvv2/051-raw-isp.md)
- [cvv2-052: Burst super-resolution: alignment, fusion và subpixel information](../../content/cvv2/052-deep-burst.md)
