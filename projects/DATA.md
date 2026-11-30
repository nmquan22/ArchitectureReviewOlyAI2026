# Chuẩn bị dữ liệu thật

Mọi project nhận JSONL. Mỗi dòng có `id` duy nhất, inputs và supervision đúng task; xem schema riêng trong README của project. Paths tương đối giải từ thư mục JSONL. Dùng `group` để giữ patient/video/document/identity khỏi trùng train/validation. `group` không phải class label chung trong classification thông thường.

Chạy từ repo root. Cài torch/torchvision wheel phù hợp trước, sau đó `pip install -r requirements-projects.txt`. Không có network hoặc checkpoint download ngầm khi train/inference. Optional adapters `hf-text` và COCO masks cần cài thêm `datasets` hoặc `pycocotools` trong lúc chuẩn bị, trước khi vào môi trường offline.

## Adapters có sẵn

```bash
# Dataset ảnh thật có sẵn trong scikit-learn, không download:
python scripts/prepare_project_data.py digits --output data/digits

# train/class/*.jpg, valid/class/*.jpg, test/*.jpg:
python scripts/prepare_project_data.py imagefolder --root /path/dataset --output data/cv-classification

# Download TÙY CHỌN khi chuẩn bị ngoài phòng thi:
python scripts/prepare_project_data.py hf-text --dataset glue --subset mrpc --text sentence1 --text2 sentence2 --output data/nlp-classification

# FlyingChairs: dùng official split, không random chia hai frames cùng pair:
python scripts/prepare_project_data.py flow --kind chairs --root /path/FlyingChairs_release/data --split-file /path/FlyingChairs_train_val.txt --output data/cv-flow

# MPI Sintel training GT; chọn held-out SCENES tường minh:
python scripts/prepare_project_data.py flow --kind sintel --root /path/MPI-Sintel-complete --valid-scenes alley_1,market_2 --output data/cv-flow

# COCO: category IDs được map về 1..C, crowd annotations được bỏ trong baseline adapter:
python scripts/prepare_project_data.py coco --images /path/train2017 --annotations /path/instances_train2017.json --output data/cv-detection/train.jsonl

# CoNLL word ... BIO-tag, dòng trắng chia câu; label mapping chỉ fit train:
python scripts/prepare_project_data.py conll --train /path/train.txt --valid /path/dev.txt --output data/nlp-tagging
```

Adapter imagefolder không resize/crop images. Batch size=1 hỗ trợ ảnh khác kích thước, hoặc bạn tạo transform/buckets đúng target trước. Sau adapter, sửa `classes`, `tag_names`, `keypoints`, `channels`, `max_length` theo dữ liệu; giá trị config là điểm xuất phát có schema minh họa.

## Tensor contracts

| Nhóm | Input | Supervision | Điều phải giữ |
|---|---|---|---|
| Ảnh | PNG/JPG/PPM → float RGB C,H,W | Class scalar hoặc multi-hot | Range [0,1], class map |
| Dense masks | RGB C,H,W | PNG/npy H,W class IDs | Integer IDs, ignore=255 |
| Instance | RGB | Boxes xyxy pixel, labels 1..C, masks N,H,W | Cùng thứ tự; overlap giữ ở N masks |
| Flow | Hai RGB images | .flo hoặc npy 2,H,W; valid H,W tùy chọn | u sang phải, v xuống; units pixel ảnh gốc |
| Stereo/depth | Pair hoặc một RGB | npy H,W float; nonpositive invalid | Disparity pixel/depth mét theo config data |
| Restoration/SR | RGB C,h,w | RGB C,H,W | Aligned, scale nguyên, cùng color/range |
| Keypoint | RGB | points K×3 = normalized x,y,visibility | Visibility mask; flip semantic indices |
| Counting | RGB | npy H,W density | Sum density = count; resize giữ tổng |
| Point cloud | npy N,3 | Class scalar | Center/scale rõ ràng; permutation invariance |
| Video | npy T,3,H,W | Clip class hoặc npy T,H,W masks | Split theo video; first_mask riêng khi inference |
| Matching | npy 2,N,D descriptors | N indices sang tập B, -1 unmatched | Feature extraction chỉ dùng thông tin được phép |
| Decoder repair | npy latent vector D | RGB target | Pairing chính xác, architecture khớp init checkpoint |
| Text | text/text2 strings | Class/regression | Train-only vocab; special IDs lưu cùng model |
| Tagging | Whitespace-tokenized text | tags L integer IDs | Một tag/token; CRF mask liên tục |
| Spans | Whitespace-tokenized text | [start,end,type], end inclusive | Word offsets, max-width coverage |
| Relations | Text + given entities [start,end] | [subject_index,object_index,relation] | Direction và multi-label |
| Coreference | Text + given entities | Một cluster ID/mention | Pair-F1 là baseline; official scorer khi so paper |
| QA | question + text context | answer=[start,end] word offsets | Không truncate gold; inference chỉ context |
| Retrieval | text query + positive document + positive_id | Positive document association | Deduplicate gallery; many positives không là negatives |
| Generation | text source | target_text | BOS/shift/EOS/PAD, char/word unit |
| Editing | Text | tags theo edit_names | Từ vựng edits fit train; xuất câu sau edits |
| Parsing | Text | heads 0..L, labels 0..R-1 | ROOT=0, tokens 1..L, single-root MST |
| Boundary | sentences list | y length S-1 binary | Một document/record, split document |

## Artifacts và submission

`best.pt` và `last.pt` chứa model, optimizer, config, vocabulary, history và split hashes. `history.json` ghi metric thực của manifests đã chạy. `validation_predictions.json` giữ IDs để ensemble/error analysis. Dense predictions là file npy, JSON giữ đường dẫn tới từng array.

`predict` chạy được khi đã bỏ target fields: class labels, masks, flow, spans gold, answer, transcript, target_text. Inputs được đề cung cấp như given entities/candidates, support labels trong few-shot hoặc first mask vẫn được giữ. Có tests riêng cho điều này.

Output interchange không tự là submission của mọi đề. Viết formatter theo sample submission và chạy official evaluator. Các nhánh AP/QA/coreference/relations/generation ghi giới hạn metric cụ thể trong README; không suy paper score từ internal smoke tests.
