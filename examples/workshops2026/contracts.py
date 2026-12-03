"""Original teaching helpers: aligned normalization and train-only dictionaries.

No pretrained weights or benchmark scores are bundled with this module.
"""
from collections import Counter, defaultdict


def fit_mfr(rows):
    counts = defaultdict(Counter)
    for row in rows:
        if len(row['raw']) != len(row['norm']):
            raise ValueError('Each source position needs one aligned target string')
        for source, target in zip(row['raw'], row['norm']):
            counts[source][target] += 1
    # Copy wins a tie; remaining ties are deterministic.
    return {source: min(c, key=lambda target: (-c[target], target != source, target))
            for source, c in counts.items()}


def predict_mfr(tokens, lexicon):
    return [lexicon.get(token, token) for token in tokens]


def normalization_scores(raw, gold, pred):
    if not (len(raw) == len(gold) == len(pred)):
        raise ValueError('Sentence counts differ')
    counts = dict(TP=0, FP=0, FN=0, TN=0)
    for source, target, output in zip(raw, gold, pred):
        if not (len(source) == len(target) == len(output)):
            raise ValueError('Source-position alignment was lost')
        for x, y, p in zip(source, target, output):
            if x == y:
                key = 'TN' if p == x else 'FP'
            else:
                key = 'TP' if p == y else 'FN'
            counts[key] += 1
    changed = counts['TP'] + counts['FN']
    total = sum(counts.values())
    return {**counts,
            'ERR': (counts['TP'] - counts['FP']) / changed if changed else None,
            'accuracy': (counts['TP'] + counts['TN']) / total if total else None}


def gated_replacement(source, candidate, confidence, threshold):
    return candidate if candidate != source and confidence >= threshold else source


def read_aligned_tsv(text):
    """Two columns: raw then normalized; empty target is a legitimate merge."""
    result, raw, norm = [], [], []
    for line in text.splitlines() + ['']:
        if line == '':
            if raw:
                result.append({'raw': raw, 'norm': norm})
                raw, norm = [], []
            continue
        fields = line.split('\t')
        if len(fields) != 2:
            raise ValueError('Expected exactly two tab-separated fields')
        raw.append(fields[0]); norm.append(fields[1])
    return result
