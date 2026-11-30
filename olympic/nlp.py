"""Scratch NLP: masked encoders, structured heads, exact CRF and causal generation."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def mean_pool(hidden, mask):
    return (hidden*mask[..., None]).sum(1)/mask.sum(1, keepdim=True).clamp_min(1)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, width=64, variant='bilstm', layers=2, max_length=512):
        super().__init__()
        self.variant = variant
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        if variant == 'transformer':
            self.position = nn.Embedding(max_length, width)
            layer = nn.TransformerEncoderLayer(width, 4, width*4, .1, batch_first=True, norm_first=True)
            self.sequence = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.out_dim = width
        else:
            bidirectional = variant != 'lstm'
            self.sequence = nn.LSTM(width, width, layers, batch_first=True,
                                    bidirectional=bidirectional, dropout=.1 if layers > 1 else 0)
            self.out_dim = width*(2 if bidirectional else 1)

    def forward(self, ids):
        mask = ids.ne(0)
        x = self.embedding(ids)
        if self.variant == 'transformer':
            x = x + self.position(torch.arange(ids.shape[1], device=ids.device))[None]
            hidden = self.sequence(x, src_key_padding_mask=~mask)
        else:
            packed = pack_padded_sequence(x, mask.sum(1).clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
            packed, _ = self.sequence(packed)
            hidden, _ = pad_packed_sequence(packed, batch_first=True, total_length=ids.shape[1])
        return hidden.masked_fill(~mask[..., None], 0)


class TextClassifier(nn.Module):
    def __init__(self, vocab_size, classes, width=64, variant='bilstm', layers=2, max_length=512):
        super().__init__()
        self.encoder = TextEncoder(vocab_size, width, variant, layers, max_length)
        dim = self.encoder.out_dim
        self.attention = nn.Linear(dim, 1)
        self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(dim, classes))

    def forward(self, ids):
        hidden = self.encoder(ids)
        weights = self.attention(hidden).squeeze(-1).masked_fill(ids.eq(0), -1e4).softmax(1)
        return self.head((hidden*weights[..., None]).sum(1))


class TokenTagger(nn.Module):
    def __init__(self, vocab_size, classes, **kwargs):
        super().__init__()
        self.encoder = TextEncoder(vocab_size, **kwargs)
        self.head = nn.Linear(self.encoder.out_dim, classes)

    def forward(self, ids):
        return self.head(self.encoder(ids))


class CRF(nn.Module):
    """Linear-chain log-partition and Viterbi. Masks are contiguous prefixes."""
    def __init__(self, classes):
        super().__init__()
        self.transition = nn.Parameter(torch.zeros(classes, classes))
        self.start = nn.Parameter(torch.zeros(classes))
        self.end = nn.Parameter(torch.zeros(classes))

    def forward(self, emission, tags, mask):
        if not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError('CRF mask must be a nonempty contiguous prefix')
        tags = tags.clamp_min(0)
        batch = torch.arange(emission.shape[0], device=emission.device)
        gold = self.start[tags[:, 0]] + emission[batch, 0, tags[:, 0]]
        alpha = self.start + emission[:, 0]
        for t in range(1, emission.shape[1]):
            term = self.transition[tags[:, t-1], tags[:, t]] + emission[batch, t, tags[:, t]]
            gold = gold + term*mask[:, t]
            updated = torch.logsumexp(alpha[:, :, None] + self.transition[None], dim=1) + emission[:, t]
            alpha = torch.where(mask[:, t, None], updated, alpha)
        last = tags.gather(1, (mask.sum(1)-1)[:, None]).squeeze(1)
        gold = gold + self.end[last]
        return (torch.logsumexp(alpha+self.end, -1)-gold).mean()

    @torch.no_grad()
    def decode(self, emission, mask):
        sequences = []
        for row, valid in zip(emission, mask):
            score = self.start + row[0]
            back = []
            for t in range(1, int(valid.sum())):
                best, indices = (score[:, None]+self.transition).max(0)
                score = best+row[t]
                back.append(indices)
            last = int((score+self.end).argmax())
            path = [last]
            for indices in reversed(back):
                path.append(int(indices[path[-1]]))
            sequences.append(list(reversed(path)))
        return sequences


def spans(length, max_width):
    return [(a, b) for a in range(length) for b in range(a, min(length, a+max_width))]


def span_features(hidden, candidates):
    return torch.stack([torch.cat([hidden[a], hidden[b], hidden[a:b+1].mean(0)]) for a, b in candidates])


class SpanModel(nn.Module):
    def __init__(self, vocab_size, classes, width=64):
        super().__init__()
        self.encoder = TextEncoder(vocab_size, width)
        self.head = nn.Linear(self.encoder.out_dim*3, classes+1)

    def forward(self, ids, candidates):
        hidden = self.encoder(ids)
        return [self.head(span_features(h, c)) for h, c in zip(hidden, candidates)]


class RelationModel(nn.Module):
    def __init__(self, vocab_size, classes, width=64):
        super().__init__()
        self.encoder = TextEncoder(vocab_size, width)
        self.head = nn.Sequential(nn.Linear(self.encoder.out_dim*6, width), nn.GELU(), nn.Linear(width, classes))

    def forward(self, ids, entities):
        hidden = self.encoder(ids)
        output = []
        for h, mentions in zip(hidden, entities):
            if len(mentions) < 2:
                output.append((h.new_empty(0, self.head[-1].out_features), []))
                continue
            rep = span_features(h, [m[:2] for m in mentions])
            pairs = [(s, o) for s in range(len(mentions)) for o in range(len(mentions)) if s != o]
            output.append((self.head(torch.stack([torch.cat([rep[s], rep[o]]) for s, o in pairs])), pairs))
        return output


class QA(nn.Module):
    def __init__(self, vocab_size, width=64):
        super().__init__()
        self.encoder = TextEncoder(vocab_size, width)
        self.head = nn.Linear(self.encoder.out_dim, 2)

    def forward(self, ids, starts):
        logits = self.head(self.encoder(ids)).transpose(1, 2)
        positions = torch.arange(ids.shape[1], device=ids.device)[None]
        mask = (positions < starts[:, None]) | ids.eq(0)
        return logits.masked_fill(mask[:, None], -1e4)


class Retriever(nn.Module):
    def __init__(self, vocab_size, width=64, variant='dense'):
        super().__init__()
        self.encoder = TextEncoder(vocab_size, width)
        self.variant = variant

    def forward(self, ids):
        hidden = self.encoder(ids)
        if self.variant == 'late':
            return F.normalize(hidden, dim=-1)
        return F.normalize(mean_pool(hidden, ids.ne(0)), dim=-1)

    def scores(self, query, document, qids, dids):
        if self.variant == 'dense':
            return query @ document.T
        # Q,D,Lq,Ld: mask document padding BEFORE MaxSim, then query padding before sum.
        similarity = torch.einsum('qih,djh->qdij', query, document)
        similarity = similarity.masked_fill(~dids.ne(0)[None, :, None, :], -1e4)
        return (similarity.max(-1).values*qids.ne(0)[:, None]).sum(-1)


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, width=64, layers=2, max_length=512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        self.position = nn.Embedding(max_length, width)
        self.model = nn.Transformer(width, 4, layers, layers, width*4, .1, batch_first=True, norm_first=True)
        self.head = nn.Linear(width, vocab_size)

    def embed(self, ids):
        return self.embedding(ids)*math.sqrt(self.embedding.embedding_dim) + self.position(torch.arange(ids.shape[1], device=ids.device))[None]

    def forward(self, source, target):
        causal = torch.ones(target.shape[1], target.shape[1], device=source.device, dtype=torch.bool).triu(1)
        hidden = self.model(self.embed(source), self.embed(target), tgt_mask=causal,
                            src_key_padding_mask=source.eq(0), tgt_key_padding_mask=target.eq(0),
                            memory_key_padding_mask=source.eq(0))
        return self.head(hidden)

    @torch.no_grad()
    def generate(self, source, max_tokens=64):
        output = torch.full((len(source), 1), 2, device=source.device, dtype=torch.long)
        finished = torch.zeros(len(source), device=source.device, dtype=torch.bool)
        for _ in range(max_tokens):
            logits = self(source, output)[:, -1]
            logits[:, [0, 2]] = -torch.inf
            token = logits.argmax(-1)
            token = torch.where(finished, torch.full_like(token, 3), token)
            output = torch.cat([output, token[:, None]], 1)
            finished |= token.eq(3)
            if finished.all():
                break
        return output[:, 1:]


class Parser(nn.Module):
    def __init__(self, vocab_size, relations, width=64):
        super().__init__()
        self.encoder = TextEncoder(vocab_size, width)
        dim = self.encoder.out_dim
        self.root = nn.Parameter(torch.zeros(1, 1, dim))
        self.dependent = nn.Linear(dim, width)
        self.parent = nn.Linear(dim, width)
        self.labels = nn.Linear(dim*2, relations)

    def forward(self, ids, heads=None):
        hidden = self.encoder(ids)
        parents = torch.cat([self.root.expand(len(ids), -1, -1), hidden], 1)
        arc = self.dependent(hidden) @ self.parent(parents).transpose(1, 2)/math.sqrt(self.parent.out_features)
        arc = arc.masked_fill(torch.cat([ids.new_ones(len(ids), 1).bool(), ids.ne(0)], 1)[:, None].logical_not(), -1e4)
        for t in range(ids.shape[1]):
            arc[:, t, t+1] = -1e4
        chosen = arc.argmax(-1) if heads is None else heads.clamp_min(0)
        selected = parents.gather(1, chosen[..., None].expand(-1, -1, hidden.shape[-1]))
        return arc, self.labels(torch.cat([hidden, selected], -1))


class Boundary(nn.Module):
    def __init__(self, vocab_size, width=64):
        super().__init__()
        self.word = nn.Embedding(vocab_size, width, padding_idx=0)
        self.sequence = nn.LSTM(width*3, width, batch_first=True, bidirectional=True)
        self.head = nn.Linear(width*2, 1)

    def forward(self, documents):
        mask = documents.ne(0)
        h = (self.word(documents)*mask[..., None]).sum(2)/mask.sum(2, keepdim=True).clamp_min(1)
        pair = torch.cat([h[:, :-1], h[:, 1:], (h[:, :-1]-h[:, 1:]).abs()], -1)
        hidden, _ = self.sequence(pair)
        return self.head(hidden).squeeze(-1)
