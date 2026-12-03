"""Small, randomly initialized modules used in the workshop reader.

These are original educational adaptations, not released competition systems.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class CharCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, channels=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, channels, k, padding=k // 2)
            for k in (1, 3, 5)
        ])

    def forward(self, ids):
        if not ids.ne(0).any(dim=1).all():
            raise ValueError('Encode empty text with an explicit non-padding symbol')
        mask = ids.ne(0).unsqueeze(1)
        x = self.embedding(ids).transpose(1, 2)
        pooled = [conv(x).relu().masked_fill(~mask, -torch.inf).amax(-1)
                  for conv in self.convs]
        return torch.cat(pooled, dim=-1)  # [B, 192]


class DifficultyRegressor(nn.Module):
    def __init__(self, char_vocab_size, numeric_features=8):
        super().__init__()
        self.chars = CharCNN(char_vocab_size)
        self.numeric = nn.Sequential(nn.Linear(numeric_features, 32), nn.GELU())
        self.head = nn.Sequential(nn.Linear(224, 64), nn.GELU(),
                                  nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, char_ids, numeric):
        features = torch.cat([self.chars(char_ids), self.numeric(numeric)], dim=-1)
        return self.head(features).squeeze(-1)  # [B], unbounded GLMM prediction


class CharTransducer(nn.Module):
    def __init__(self, vocab_size, max_length=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.position = nn.Embedding(max_length, 128)
        self.transformer = nn.Transformer(
            d_model=128, nhead=4, num_encoder_layers=3, num_decoder_layers=3,
            dim_feedforward=512, dropout=0.1, batch_first=True, norm_first=True,
        )
        self.output = nn.Linear(128, vocab_size)

    def embed(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        return self.embedding(ids) + self.position(positions)[None]

    def forward(self, source, decoder_input):
        length = decoder_input.size(1)
        causal = torch.ones(length, length, device=source.device,
                            dtype=torch.bool).triu(1)
        features = self.transformer(
            self.embed(source), self.embed(decoder_input), tgt_mask=causal,
            src_key_padding_mask=source.eq(0),
            tgt_key_padding_mask=decoder_input.eq(0),
            memory_key_padding_mask=source.eq(0),
        )
        return self.output(features)  # [B, target_length, character_vocab]


@torch.inference_mode()
def greedy_decode(model, source, bos=2, eos=3, max_new_tokens=64):
    model.eval()
    target = torch.full((source.size(0), 1), bos, device=source.device)
    done = torch.zeros(source.size(0), dtype=torch.bool, device=source.device)
    for _ in range(max_new_tokens):
        token = model(source, target)[:, -1].argmax(-1)
        token = token.masked_fill(done, eos)
        target = torch.cat([target, token[:, None]], dim=1)
        done |= token.eq(eos)
        if done.all():
            break
    return target  # Remove BOS and stop at first EOS in the text converter.


class DialectClassifier(nn.Module):
    def __init__(self, word_vocab_size, char_vocab_size, classes):
        super().__init__()
        self.characters = CharCNN(char_vocab_size)
        self.words = nn.Embedding(word_vocab_size, 128, padding_idx=0)
        self.sequence = nn.LSTM(128, 96, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(192, 1)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(384, classes))

    def forward(self, word_ids, lengths, char_ids):
        packed = pack_padded_sequence(self.words(word_ids), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        output, _ = self.sequence(packed)
        output, _ = pad_packed_sequence(output, batch_first=True,
                                        total_length=word_ids.size(1))
        mask = (torch.arange(word_ids.size(1), device=word_ids.device)[None]
                < lengths.to(word_ids.device)[:, None])
        weights = self.attention(output).squeeze(-1).masked_fill(~mask, -torch.inf)
        pooled = (weights.softmax(-1).unsqueeze(-1) * output).sum(1)
        return self.head(torch.cat([pooled, self.characters(char_ids)], dim=-1))
