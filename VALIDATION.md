# Kiểm tra đã thực hiện

Ngày 30/11/2026. Giữ 225 chương và 46 practice projects sau khi loại 39 mục theo [selection](research/olympic/selection.md).

- **55/55 tests**: train/validate/checkpoint và inference không test targets cho 39 task contracts; các biến thể LSTM/Transformer, CRF, BYOL/VICReg, coordinate heatmap, late interaction, DANN, small-loss, TF-IDF/LDA/anomaly và SSL linear probe; invariants warp/correlation, CRF exhaustive partition/Viterbi, padding/point permutation, PGD norm/IG completeness, tree constraints, LoRA/PCGrad và detection AP.
- **64/64 original examples**: chạy độc lập offline; reports [Vision](research/olympic/original-vision-report.json), [NLP](research/olympic/original-nlp-report.json).
- **161/161 research mini-labs**: current source hashes và reports trong outputs/v2/labs.json; đây là mechanism/API checks.
- Static validation: all retained chapter/project links, SVG XML, code parity, notebook/config parsing, removed pages absent.
- Rebuild byte-for-byte: **1149 files**, hai lần build projects/site/v2 liên tiếp, không drift.
- JSDOM: search accent/case parity, reading progress, theme/menu, figure dialog, copy controls; **161 equations** parse được bằng KaTeX. Không thay cho pixel/layout review trong browser.

## Một sanity run trên dữ liệu thật

scikit-learn Digits: 1.437 train / 360 validation, stratified split seed 42, RGB-converted 8×8 images. CNN width 16, batch 64, 20 epochs, CPU. Best checkpoint chọn theo macro-F1 đạt **accuracy 0.975**, macro-F1 khoảng **0.974726**. Reload best checkpoint và inference lại trên manifest đã bỏ labels vẫn đúng 351/360 ảnh và giữ thứ tự IDs.

[Full config, history, split hashes, environment và runtime](research/olympic/digits_validation.json). Tạo dữ liệu bằng scripts/prepare_project_data.py digits và dùng projects/cv-classification/digits.json.

## Phạm vi bằng chứng

Tests sinh fixtures kiểm tra contract/gradient/decoder và khả năng chạy, không đo chất lượng benchmark. Digits chỉ là một sanity experiment cho image-classification pipeline; chưa benchmark các project còn lại trên datasets thật hoặc xác nhận runtime GPU 5 giờ. Các README/COVERAGE nêu rõ baseline hiện có, supervision được dùng và phương pháp paper còn là extension. Không coi số chương, test pass hoặc synthetic score là bằng chứng reproduction/SOTA.
