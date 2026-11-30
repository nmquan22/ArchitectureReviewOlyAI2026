# Cipher và text correction: chọn character transduction theo invariants

> NLP-28 · Generation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Bài intercept/cipher có agent cố định và agent chưa thấy cần giải mã. Trước model phải xác định phép mã hóa thay alphabet, hoán vị vị trí, thay token hay có insertion/deletion. Không assume bài Kaggle cụ thể là substitution nếu chưa đọc đủ rules/data.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Word/BPE seq 2 seq | Cipher làm vỡ từ và vocabulary statistics tiếng Anh. | Character/byte representation giữ alphabet và pattern. |
| 2 | Position-wise char classifier | Chỉ hợp nếu input/output align và cùng length. | Encoder-decoder hoặc alignment model khi đổi length/order. |
| 3 | Agent-conditioned mapping | Có thể nhớ seen agents nhưng không giải unseen. | Validation leave-agent-out và cơ chế suy từ context. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

Nếu là monoalphabetic substitution cố định, cùng cipher character phải map nhất quán; pattern ký tự lặp được giữ. Bijection/permutation constraint có thể hữu ích hơn generic seq 2 seq. Nếu phép mã hóa phụ thuộc vị trí hoặc agent, mapping sẽ khác. Agent ID embedding giúp agent đã thấy, còn agent mới cần suy ra quy luật từ ciphertext/context hoặc adaptation được đề cho phép.

Correction gần identity có thể dùng edit tagger/copy head; cipher đổi cả alphabet có thể khiến copy prior không phù hợp. Demo chỉ minh họa char-to-char mapping có alignment, chưa khẳng định schema của challenge intercept bạn đang luyện.

## 4. Loss, decoding và metric

CE từng vị trí nếu input/output align; sequence CE hoặc CTC chỉ khi giả định của chúng phù hợp. Dùng CER, exact match hoặc BLEU theo đề. Random message split và leave-agent-out đo hai năng lực khác nhau, cần báo riêng. Không sử dụng nhãn plaintext của test nếu đề không cung cấp cho phép.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/28-cipher-correction.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
# Demo aligned substitution task, không phải solution một challenge cụ thể.
V=27; enc=nn.Embedding(V,32)
ctx=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,
    dropout=0.,batch_first=True),1)
head=nn.Linear(32,V); pos=nn.Embedding(32,32)
x=torch.randint(1,V,(2,12)); y=(x-1+5)%(V-1)+1
h=ctx(enc(x)+pos(torch.arange(12))[None])
z=head(h)
loss=nn.functional.cross_entropy(z.flatten(0,1),y.flatten()); loss.backward()
assert z.shape==(2,12,V)
print(float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Kiểm tra invariants trước: length, frequency, repeat patterns, agent overlap. Baseline là learned mapping cho seen agents và character encoder cho unseen. So char với byte trước khi chọn BPE. Phân tích theo agent, chiều dài và ký hiệu hiếm; chọn model dựa trên loại lỗi cụ thể.

## 7. Chẩn đoán failure mode

Train cao nhưng unseen-agent thấp cho thấy có thể đang nhớ key. Length lệch nghĩa là position-wise model sai formulation. Frequency analysis dựa vào tiếng Anh cần được kiểm tra trên plaintext archive; không mặc định mọi dòng đều là văn xuôi cùng phân phối.

## 8. Tự kiểm tra trước khi chuyển bài

Nếu cipher thay ký tự nhưng giữ length thì seq 2 seq có bắt buộc không? Vì sao random message split có thể che lỗi unseen agents?

## 9. Nguồn gốc và tài liệu chính thức

- [Tokenizers](https://huggingface.co/docs/tokenizers/quicktour) — Character/byte coverage và preprocessing.
- [Seq 2 seq attention](https://arxiv.org/abs/1409.0473) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
