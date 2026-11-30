"""Train-only vocabularies and explicit JSONL manifests. No implicit data downloads."""
import json
import re
import struct
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


def records(path):
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    ids = [str(row['id']) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate sample IDs: {path}")
    return rows


class Vocabulary:
    special = ['[PAD]', '[UNK]', '[BOS]', '[EOS]', '[SEP]']

    def __init__(self, tokens=None, unit='word'):
        self.unit = unit
        self.tokens = list(tokens or self.special)
        self.lookup = {word: i for i, word in enumerate(self.tokens)}

    def split(self, text):
        return list(text) if self.unit == 'char' else text.split()

    def fit(self, texts):
        words = sorted({w for text in texts for w in self.split(text)})
        self.tokens = self.special + [w for w in words if w not in self.special]
        self.lookup = {word: i for i, word in enumerate(self.tokens)}
        return self

    def encode(self, text):
        return [self.lookup.get(w, 1) for w in self.split(text)]

    def decode(self, ids):
        words = []
        for idx in ids:
            if idx == 3:
                break
            if idx not in (0, 2):
                words.append(self.tokens[idx] if idx < len(self.tokens) else '[UNK]')
        return ('' if self.unit == 'char' else ' ').join(words)

    def save(self, path):
        Path(path).write_text(json.dumps({'tokens': self.tokens, 'unit': self.unit}, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def array(value, root, image=False):
    """Images -> CHW float [0,1]; npy tensors retain their documented axis order."""
    if isinstance(value, str):
        path = root / value
        if path.suffix == '.flo':
            with path.open('rb') as stream:
                magic, width, height = struct.unpack('<fii', stream.read(12))
                if magic != 202021.25:
                    raise ValueError(f'Bad .flo header: {path}')
                a = np.frombuffer(stream.read(), '<f4').copy().reshape(height, width, 2)
            return torch.from_numpy(a).permute(2, 0, 1)
        if path.suffix == '.npy':
            return torch.from_numpy(np.load(path, allow_pickle=False).copy())
        with Image.open(path) as im:
            a = np.asarray(im.convert('RGB') if image else im).copy()
        t = torch.from_numpy(a)
        return t.permute(2, 0, 1).float() / 255 if image else t
    return torch.as_tensor(value)


class ManifestDataset(Dataset):
    def __init__(self, path, config, vocab=None, training=False):
        self.path = Path(path)
        self.root = self.path.parent
        self.rows = records(path)
        self.config, self.vocab, self.training = config, vocab, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = dict(self.rows[index])
        task = self.config['task']
        item = {'id': str(row['id']), 'row': row}
        if 'text' in row:
            v = self.vocab
            first = v.encode(row['text'])
            max_len = self.config.get('max_length', 256)
            if task == 'qa':
                question = v.encode(row['question'])
                if not first or len(question)+1 >= max_len:
                    raise ValueError('QA requires nonempty context and room after question/SEP')
                if 'answer' in row and not (0 <= row['answer'][0] <= row['answer'][1] < len(first)):
                    raise ValueError('QA answer offsets outside the context')
                first = question + [4] + first
                item['context_start'] = len(question) + 1
                if 'answer' in row:
                    answer = torch.tensor(row['answer']) + item['context_start']
                    if answer[-1] >= max_len:
                        raise ValueError('QA answer truncated; prepare context windows first')
                    item['y'] = answer.long()
            elif 'text2' in row and task != 'retrieval':
                second = v.encode(row['text2'])
                # Reserve space for BOTH sentences; truncating only the tail erases B.
                budget = max_len - 1
                while len(first) + len(second) > budget:
                    (first if len(first) > len(second) else second).pop()
                first = first + [4] + second
            item['x'] = torch.tensor(first[:max_len] or [1], dtype=torch.long)
            if task in ('tagging', 'span', 'relation', 'parsing', 'coref') and len(first) > max_len:
                raise ValueError('Structured labels require pre-windowed documents, not silent truncation')
            for mention in row.get('entities', []) + row.get('spans', []):
                if not (0 <= mention[0] <= mention[1] < len(first)):
                    raise ValueError('Entity/span offsets outside token sequence')
            if task == 'parsing' and 'heads' in row:
                if len(row['heads']) != len(first) or len(row['labels']) != len(first):
                    raise ValueError('Parsing needs one head and relation label per word')
                if any(h < 0 or h > len(first) for h in row['heads']):
                    raise ValueError('Dependency head outside 0..L')
            if task == 'retrieval':
                item['positive'] = torch.tensor(v.encode(row['positive'])[:max_len] or [1])
            if task == 'seq2seq' and 'target_text' in row:
                item['y'] = torch.tensor([2] + v.encode(row['target_text'])[:max_len-2] + [3])
        elif 'x' in row:
            image = self.config.get('input', 'image') == 'image'
            value = row['x']
            if self.config.get('paired'):
                item['x'] = torch.stack([array(x, self.root, image) for x in value]).float()
            else:
                item['x'] = array(value, self.root, image).float()
        elif task == 'boundary':
            sentences = [self.vocab.encode(s) or [1] for s in row['sentences']]
            item['x'] = pad_sequence([torch.tensor(s[:64]) for s in sentences], batch_first=True)
        elif task == 'robot':
            item['x'] = torch.tensor(row['grid']).long()
            item['mission'] = torch.tensor(self.vocab.encode(row['mission']) or [1])
            item['meta'] = torch.tensor([row['robot_id'], row['direction']] + (row.get('carrying') or [0, 0]))
        else:
            raise ValueError(f'Missing input in sample {row["id"]}')
        if 'y' in row and 'y' not in item:
            item['y'] = array(row['y'], self.root, image=task in ('restoration', 'repair', 'decoder_repair'))
        if 'first_mask' in row:
            item['first_mask'] = array(row['first_mask'], self.root)
        if task == 'image_seq2seq' and 'transcript' in row:
            item['y'] = torch.tensor([2]+self.vocab.encode(row['transcript'])[:self.config.get('max_length', 256)-2]+[3])
        if 'valid' in row:
            item['valid'] = array(row['valid'], self.root).bool()
        return item


def collate(samples):
    result = {'id': [s['id'] for s in samples], 'row': [s['row'] for s in samples]}
    for key in set().union(*(s.keys() for s in samples)) - {'id', 'row'}:
        values = [s.get(key) for s in samples]
        if any(v is None for v in values):
            continue
        if key in ('x', 'positive', 'mission') and values[0].ndim == 1:
            result[key] = pad_sequence(values, batch_first=True)
        elif key == 'y' and values[0].ndim == 1 and len({v.shape for v in values}) > 1:
            result[key] = pad_sequence(values, batch_first=True, padding_value=-100)
        elif key == 'context_start':
            result[key] = torch.tensor(values)
        else:
            try:
                result[key] = torch.stack(values)
            except RuntimeError as exc:
                raise ValueError(f'Variable shapes for {key}; use batch_size=1 or prepare equal shapes') from exc
    return result


def build_vocab(rows, unit='word'):
    texts = []
    for row in rows:
        texts.extend(str(row[k]) for k in ('text', 'text2', 'positive', 'question', 'target_text', 'mission', 'transcript') if k in row)
        texts.extend(row.get('sentences', []))
        texts.extend(row.get('candidates', []))
    return Vocabulary(unit=unit).fit(texts)


def check_split(train, valid):
    if {str(r['id']) for r in train} & {str(r['id']) for r in valid}:
        raise ValueError('Train/validation sample IDs overlap')
    # Group checks only apply when explicitly supplied (patient/video/document/identity).
    a = {str(r['group']) for r in train if 'group' in r}
    b = {str(r['group']) for r in valid if 'group' in r}
    if a & b:
        raise ValueError('Train/validation groups overlap')
