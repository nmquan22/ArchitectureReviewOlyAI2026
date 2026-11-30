"""Unlabelled inference: no task calls the training loss to make predictions."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from .data import Vocabulary, records
from .engine import loader, move, save_predictions, DENSE_TASKS
from .tasks import make_model
from . import nlp
from .algorithms import dependency_tree, prototypes, decode_assignment


def load_checkpoint(path, device='cpu'):
    saved = torch.load(path, map_location=device, weights_only=False)
    c = saved['config']; vocab = Vocabulary(**saved['vocab'])
    model = make_model(c, len(vocab.tokens)).to(device)
    model.load_state_dict(saved['model']); model.eval()
    return model, c, vocab


@torch.no_grad()
def predict(checkpoint, manifest, output, device='cpu', support=None):
    model, c, vocab = load_checkpoint(checkpoint, device)
    task, rows = c['task'], []
    support_feature, support_labels, original_labels = None, None, None
    if task == 'fewshot':
        if not support:
            raise ValueError('Few-shot prediction requires a labelled --support manifest')
        features, labels = [], []
        for batch in loader(support, c, vocab):
            batch = move(batch, device)
            features.append(model(batch['x']).mean((-2, -1))); labels.extend(batch['y'].tolist())
        support_feature = torch.cat(features)
        original_labels = sorted(set(labels))
        support_labels = torch.tensor([original_labels.index(k) for k in labels], device=device)
    for batch in loader(manifest, c, vocab):
        batch = move(batch, device); x = batch['x']; source = batch['row']
        if task in ('classification', 'ood', 'points', 'video', 'text'):
            prediction = model(x).argmax(-1)
        elif task in ('multilabel', 'regression', 'text_regression'):
            value = model(x); prediction = value.sigmoid().gt(c.get('threshold', .5)) if task == 'multilabel' else value
        elif task == 'robot':
            prediction = model(x, batch['mission'], batch['meta']).argmax(-1)
        elif task == 'fewshot':
            score = prototypes(support_feature, support_labels, model(x).mean((-2, -1)), len(original_labels))
            prediction = [original_labels[i] for i in score.argmax(-1).tolist()]
        elif task in ('segmentation', 'change'):
            logits = model(x.flatten(1, 2) if task == 'change' else x)
            prediction = logits[:, 0].gt(0).long() if task == 'change' else logits.argmax(1)
        elif task in ('restoration', 'repair', 'decoder_repair', 'depth', 'stereo', 'counting'):
            prediction = model(x)
            if task == 'counting':
                prediction = F.softplus(prediction)
        elif task == 'flow':
            prediction = model(x)[-1]
        elif task == 'saliency':
            logits = model(x)[:, 0]
            prediction = logits.flatten(1).softmax(1).reshape_as(logits)
        elif task == 'video_mask':
            if 'first_mask' not in batch:
                raise ValueError('Video segmentation requires only the first annotated mask in first_mask')
            prediction = model(x, batch['first_mask']).sigmoid().gt(.5).long()
        elif task == 'keypoint':
            maps = model(x)
            if c.get('variant') == 'coordinate':
                prediction = maps
            else:
                idx = maps.flatten(2).argmax(-1)
                prediction = torch.stack([idx % maps.shape[-1]/max(maps.shape[-1]-1, 1), idx // maps.shape[-1]/max(maps.shape[-2]-1, 1)], -1)
        elif task == 'ocr':
            import itertools
            prediction = [vocab.decode([k for k, _ in itertools.groupby(ids) if k]) for ids in model(x).argmax(-1).tolist()]
        elif task == 'matching':
            prediction = decode_assignment(model(x), c.get('assignment', 'row'))
        elif task == 'ssl':
            prediction = model(x)
        elif task == 'diffusion':
            prediction = (model.sample(x.shape, x.device)+1)/2
        elif task in ('tagging', 'editing'):
            logits = model(x)
            prediction = model.crf.decode(logits, x.ne(0)) if hasattr(model, 'crf') else [r[:int(m.sum())] for r, m in zip(logits.argmax(-1).tolist(), x.ne(0))]
            if task == 'editing':
                names = c['edit_names']; texts = []
                for tags, row in zip(prediction, source):
                    tokens = []
                    for word, tag in zip(row['text'].split(), tags):
                        edit = names[tag]
                        if edit == 'KEEP': tokens.append(word)
                        elif edit == 'DELETE': pass
                        elif edit.startswith('REPLACE_'): tokens.append(edit[8:])
                        elif edit.startswith('APPEND_'): tokens.extend([word, edit[7:]])
                        else: raise ValueError(f'Unknown edit operation: {edit}')
                    texts.append(' '.join(tokens))
                prediction = texts
        elif task == 'span':
            candidates = [nlp.spans(int(ids.ne(0).sum()), c.get('max_span_width', 12)) for ids in x]
            prediction = [[(a, b, k-1) for (a, b), k in zip(cand, logits.argmax(-1).tolist()) if k]
                          for cand, logits in zip(candidates, model(x, candidates))]
        elif task in ('relation', 'coref'):
            prediction = []
            for (logits, pairs), source_row in zip(model(x, [r['entities'] for r in source]), source):
                links = [(i, j, r) for (i, j), values in zip(pairs, logits.sigmoid().tolist()) for r, value in enumerate(values) if value > c.get('threshold', .5)]
                if task == 'coref':
                    # Connected components convert symmetric pair decisions into an equivalence relation.
                    size = len(source_row['entities'])
                    groups = [{i} for i in range(size)]
                    for i, j, _ in links:
                        first = next(g for g in groups if i in g); second = next(g for g in groups if j in g)
                        if first is not second:
                            first.update(second); groups.remove(second)
                    links = [sorted(g) for g in groups]
                prediction.append(links)
        elif task == 'qa':
            logits = model(x, batch['context_start']); prediction = []
            for score, start, ids in zip(logits, batch['context_start'], x):
                positions = torch.arange(len(ids), device=x.device)
                length = positions[None]-positions[:, None]
                values = (score[0, :, None]+score[1, None, :]).masked_fill((length < 0) | (length >= c.get('max_answer_length', 32)), -1e9)
                a, b = divmod(int(values.argmax()), len(ids)); prediction.append([a-int(start), b-int(start)])
        elif task == 'retrieval':
            prediction = model(x)
        elif task in ('seq2seq', 'image_seq2seq'):
            prediction = [vocab.decode(ids) for ids in model.generate(x, min(c.get('max_new_tokens', 64), c.get('max_length', 256)-1)).tolist()]
        elif task == 'candidate':
            prediction = []
            for row in source:
                ids = [torch.tensor((vocab.encode(row['text'])+[4]+vocab.encode(candidate))[:c.get('max_length', 256)] or [1], device=device) for candidate in row['candidates']]
                prediction.append(int(model(pad_sequence(ids, batch_first=True)).flatten().argmax()))
        elif task == 'boundary':
            prediction = model(x).sigmoid().gt(c.get('threshold', .5))
        elif task == 'parsing':
            arc, _ = model(x); prediction = []
            for i, ids in enumerate(x):
                n = int(ids.ne(0).sum()); heads = dependency_tree(arc[i, :n, :n+1].cpu().numpy())
                target = ids.new_zeros(1, len(ids)); target[0, :n] = torch.tensor(heads, device=device)
                _, labels = model(x[i:i+1], target)
                prediction.append({'heads': heads, 'labels': labels[0, :n].argmax(-1).tolist()})
        elif task in ('detection', 'instance'):
            prediction = [{k: v.cpu().tolist() for k, v in p.items()} for p in model(list(x))]
        else:
            raise ValueError(task)
        if torch.is_tensor(prediction):
            prediction = prediction.cpu().tolist()
        if len(prediction) != len(batch['id']):
            raise ValueError('Prediction count differs from input count')
        rows.extend({'id': i, 'prediction': p} for i, p in zip(batch['id'], prediction))
    save_predictions(rows, output, task in DENSE_TASKS)
    return rows
