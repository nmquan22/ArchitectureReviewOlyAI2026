"""Metrics aggregate counts across examples; they do not average batch F1/IoU."""
from collections import Counter
import numpy as np


def set_counts(prediction, target):
    p, t = set(map(tuple, prediction)), set(map(tuple, target))
    return np.array([len(p & t), len(p-t), len(t-p)], dtype=np.int64)


def f1(counts):
    tp, fp, fn = counts
    return float(2*tp/max(2*tp+fp+fn, 1))


def edit_distance(a, b):
    previous = list(range(len(b)+1))
    for i, first in enumerate(a, 1):
        current = [i]
        for j, second in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(first != second)))
        previous = current
    return previous[-1]


def bio_entities(tags):
    result, start, kind = [], None, None
    for i, tag in enumerate(list(tags)+['O']):
        prefix, _, label = tag.partition('-')
        if start is not None and (prefix not in ('I', 'E') or label != kind):
            result.append((start, i-1, kind)); start = None
        if prefix in ('B', 'S') or (prefix in ('I', 'E') and start is None):
            start, kind = i, label
        if prefix in ('S', 'E') and start is not None:
            result.append((start, i, kind)); start = None
    return result


def confusion(pred, target, classes, ignore=255):
    pred, target = np.asarray(pred).reshape(-1), np.asarray(target).reshape(-1)
    valid = target != ignore
    if ((target[valid] < 0) | (target[valid] >= classes) | (pred[valid] < 0) | (pred[valid] >= classes)).any():
        raise ValueError('Class IDs outside configured classes; check label mapping/config')
    return np.bincount(classes*target[valid].astype(int)+pred[valid].astype(int), minlength=classes**2).reshape(classes, classes)


def miou(matrix):
    union = matrix.sum(0)+matrix.sum(1)-matrix.diagonal()
    valid = union > 0
    return float((matrix.diagonal()[valid]/union[valid]).mean()) if valid.any() else 0.


def classification_scores(pred, target, classes):
    matrix = confusion(pred, target, classes, ignore=-100)
    denom = matrix.sum(0)+matrix.sum(1)
    return {'accuracy': float(matrix.trace()/max(matrix.sum(), 1)),
            'macro_f1': float(np.divide(2*matrix.diagonal(), denom, out=np.zeros(classes, float), where=denom>0).mean())}
