# Bản nghiên cứu và projects Olympic AI

Sau rà soát, giữ 82 CVv2 + 79 NLPv2 cùng 64 chương nền tảng; 39 chương ngoài phạm vi ưu tiên được xóa khỏi source/code/reader/crops. Lý do từng mục: [selection](research/olympic/selection.md). IDs giữ nguyên để tránh đổi ý nghĩa bookmark và reading progress.

46 project trong [projects](projects/README.md) có notebook, schema dữ liệu, train/checkpoint hoặc algorithm phù hợp, metric, unlabelled inference và ablation. [Coverage](projects/COVERAGE.md) ghi baseline thật và giới hạn; mini-labs trong chương tiếp tục chỉ minh họa cơ chế, không phải full paper reproduction.

## Build và kiểm tra

Cài torch/torchvision wheel phù hợp rồi requirements-projects.txt. requirements.txt/requirements-v2.txt phục vụ các mini-lab cũ nếu cần dependencies riêng.

```bash
python scripts/build_projects.py
python scripts/build_site.py
python scripts/build_v2.py
python scripts/v2/run_labs.py
python scripts/v2/validate.py
python scripts/validate_repo.py
python scripts/validate_projects.py
python -m pytest tests/test_projects.py -q
python -m http.server 8000 --directory docs
```

Mở /projects/ để chọn notebook hoặc /v2/ để đọc chương nghiên cứu. Source reader trỏ main. Build đọc số chương thực từ catalogues; search/progress/counts không còn giả định 100+100. Figures chỉ giữ provenance các chương còn lại.

JSDOM/KaTeX:

```bash
npm install --prefix /tmp/v2-qa jsdom@26.1.0 katex@0.16.22
NODE_PATH=/tmp/v2-qa/node_modules node tests/v2_reader.test.cjs
```

CI kiểm deterministic project builds, notebook/config parse, task contracts/gradients/decoders, static links và mini-lab parity. Không dùng smoke-test pass hoặc synthetic scores để tuyên bố paper benchmark/GPU runtime. Xem VALIDATION.md và research/olympic/digits_validation.json cho phạm vi đo thật.
