# Chạy code, dùng thư viện và tái dựng website

## Cài môi trường

Python3.10+ được hỗ trợ theo các API dùng trong ví dụ; kết quả chạy thực tế nằm trong `VALIDATION.md`. Cài cặp torch/torchvision tương thích GPU trước, rồi dependencies:

```bash
python -m pip install -r requirements.txt
python scripts/run_examples.py --track all
```

Nếu chỉ kiểm tra CPU, chọn CPU wheel cho cặp torch2.6.0/torchvision0.21.0; CUDA wheel cần khớp môi trường do ban tổ chức cung cấp. Không cài đè hàng loạt thư viện trong notebook thi trước khi kiểm tra phiên bản sẵn có.

Mỗi chương có một file độc lập trong `examples/vision/` hoặc `examples/nlp/`. Mặc định không tải dữ liệu/checkpoint. Có ví dụ đầy đủ forward/backward và ví dụ chỉ minh họa cơ chế; phần phạm vi trong chương và comments chỉ rõ. Đây là bộ luyện API và thiết kế, bạn cần Dataset/validation/evaluator thật cho từng đề.

## Những API scratch dễ nhớ

| Thư viện | Khởi tạo random | Chú ý |
| --- | --- | --- |
| Torchvision classification | `resnet18(weights=None)` | Đổi num_classes hoặc fc |
| Torchvision detection | `fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)` | Tắt cả weights_backbone |
| Torchvision segmentation | `deeplabv3_resnet50(weights=None, weights_backbone=None)` | Backbone mặc định có thể pretrained |
| SMP | `smp.Unet(encoder_weights=None, activation=None)` | Output raw logits |
| timm | `timm.create_model(name, pretrained=False)` | Kiểm tra output feature interface |
| Transformers encoder | `BertModel(BertConfig(...))` | Tokenizer tự train, IDs khớp |
| Transformers task head | `BertForTokenClassification(config)` | num_labels và label masks |
| T5 | `T5ForConditionalGeneration(T5Config(...))` | Special IDs, auto shift-right |
| GPT2 tiny | `GPT2LMHeadModel(GPT2Config(...))` | Causal shift, prompt loss mask |
| Tokenizers | `Tokenizer(...).train_from_iterator(...)` | Save vocab/rules/normalizer |
| torchcrf | `CRF(num_tags,batch_first=True)` | Compact word states, no−100 tags |

Không dùng `from_pretrained()` chỉ để “load architecture” khi muốn scratch. Một số helper processor/tokenizer cũng có thể tải files ngoài, dù không phải weights; rules của đề quyết định thứ được phép.

## Từ smoke example tới training thật

1. Viết Dataset trả đúng target contract của chương.
2. Test một batch và in shapes, IDs/range, masks, decoded target.
3. Overfit một tập nhỏ cố định, tắt augment gây đổi nhãn.
4. Thêm train/val loops, optimizer, scheduler, AMP khi phù hợp.
5. Chấm bằng evaluator thật và lưu raw predictions.
6. Viết inference từ checkpoint + config + tokenizer + class map đã save.

Mẫu vòng train hoàn chỉnh ở `examples/train_toy_classifier.py` có Dataset, optimizer, scheduler, gradient clipping, validation và checkpoint. Dữ liệu đồ chơi có tín hiệu thật để kiểm tra khả năng học; metric của nó không liên quan benchmark thi.

## Build và đọc website cục bộ

```bash
python -m pip install -r requirements-site.txt
python scripts/build_site.py
python scripts/validate_repo.py
python -m http.server 8000 --directory docs
```

Mở http://localhost:8000. HTML, CSS, JS, SVG đều nằm trong repo, không cần CDN để hiển thị hình. Có thể mở `docs/index.html` trực tiếp; tìm kiếm toàn nội dung dùng fileJS tĩnh cùng origin, không cần server API.

## GitHub Pages

Repo chứa sẵn `docs/` và `.nojekyll`. Publishing source dùng branchmain, folder/docs. Workflow kiểm tra source và rebuild site; nếu content thay đổi, chạy builder và commit cả outputdocs. Trạng thái deployment thực tế được báo riêng sau khi kiểm tra GitHub Pages, không suy ra chỉ từ việc có fileHTML.

Progress và giao diện sáng/tối lưu trong browser localStorage trên thiết bị hiện tại. Dùng Export/Import progress để chuyển thiết bị. Không có tài khoản hay đồng bộ server tự động.
