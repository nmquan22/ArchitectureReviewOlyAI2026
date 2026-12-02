"""Educational heads and mechanics; not a benchmark reproduction."""

import torch
from torch import nn
import torch.nn.functional as F

class PairHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * dim, dim), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(dim, 1))

    def forward(self, u, v):
        z = torch.cat([u, v, (u-v).abs(), u*v], dim=-1)
        return self.net(z).squeeze(-1).sigmoid()

# For STR: loss = F.mse_loss(pred, relatedness)
# Select checkpoints by validation Spearman, not MSE only.

class MultipleChoiceHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, choice_vectors):
        # choice_vectors: [B,K,D], one vector per filled question
        return self.score(choice_vectors).squeeze(-1)

# logits: [B,K]; target: [B] with values 0,...,K-1
# loss = F.cross_entropy(logits, target)
# JN666 idea: pair each filled question with its own evidence.
# Candidate strings must be supplied; never read target_num as input.

class PairGrid(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.emotion = nn.Linear(dim, hidden)
        self.cause = nn.Linear(dim, hidden)
        self.bilinear = nn.Parameter(torch.empty(hidden, hidden))
        nn.init.xavier_uniform_(self.bilinear)

    def forward(self, utterances):
        # utterances: [B,U,D]; output: [B,U,U]
        e = torch.tanh(self.emotion(utterances))
        c = torch.tanh(self.cause(utterances))
        return torch.einsum('bih,hk,bjk->bij',
                            e, self.bilinear, c)

def masked_pair_loss(logits, targets, valid_pairs):
    raw = F.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), reduction='none')
    return (raw * valid_pairs).sum() / valid_pairs.sum().clamp_min(1)

import numpy as np

def ancestor_closure(labels, edges):
    y = np.asarray(labels, dtype=bool).copy()
    for _ in range(y.shape[-1]):
        old = y.copy()
        for parent, child in edges:
            y[..., parent] |= y[..., child]
        if np.array_equal(old, y):
            return y
    return y

def hierarchy_penalty(logits, parents, children):
    # Child probability should not exceed parent probability.
    p = logits.float().sigmoid()
    return F.relu(p[:, children] - p[:, parents]).mean()

# loss = BCE(logits, ancestor_labels) + 0.1 * penalty
# Reconcile duplicate leaves after converting a DAG to a tree.

class TokenBiLSTMHead(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.rnn = nn.LSTM(dim, hidden, batch_first=True,
                           bidirectional=True)
        self.head = nn.Linear(2 * hidden, 2)

    def forward(self, h, mask):
        # h [B,L,D]; mask [B,L], right padding, length >= 1
        lengths = mask.sum(-1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths, batch_first=True, enforce_sorted=False)
        packed_h, _ = self.rnn(packed)
        z, _ = nn.utils.rnn.pad_packed_sequence(
            packed_h, batch_first=True, total_length=h.size(1))
        return self.head(z)

# loss = F.cross_entropy(logits.flatten(0,1),
#                        labels.flatten(), ignore_index=-100)

def decode_boundary(p_machine):
    p = np.asarray(p_machine, dtype=float)
    p = np.clip(p, 1e-7, 1-1e-7)
    prefix_human = np.r_[0., np.cumsum(np.log1p(-p))]
    prefix_machine = np.r_[0., np.cumsum(np.log(p))]
    scores = prefix_human + prefix_machine[-1] - prefix_machine
    return int(scores.argmax())

# Example: an isolated false positive must not end the human prefix.
p = [0.01, 0.60, 0.01, 0.01, 0.99, 0.99]
print('First p>0.5:', next(i for i,x in enumerate(p) if x>0.5))
print('Constrained boundary:', decode_boundary(p))

# Compute final MAE in official whitespace-word coordinates.
# This likelihood decoder is not guaranteed to minimize MAE.

def bce_dice(logits, targets, valid, dice_weight=0.3):
    z, y, m = logits.float(), targets.float(), valid.float()
    raw = F.binary_cross_entropy_with_logits(z, y, reduction='none')
    bce = (raw * m).sum() / m.sum().clamp_min(1)
    p = z.sigmoid() * m
    y = y * m
    inter = (p * y).sum(-1)
    denom = p.sum(-1) + y.sum(-1)
    dice = 1 - ((2*inter + 1e-6) / (denom + 1e-6)).mean()
    return bce + dice_weight * dice

from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression

def fit_oof_stack(models, x, y, groups, x_test, n_splits=3):
    oof = np.zeros((len(y), len(models)))
    test_features = np.zeros((len(x_test), len(models)))
    folds = list(GroupKFold(n_splits).split(x, y, groups))
    for m, estimator in enumerate(models):
        for tr, va in folds:
            fitted = clone(estimator).fit(x[tr], y[tr])
            oof[va, m] = fitted.predict_proba(x[va])[:, 1]
            test_features[:, m] += (
                fitted.predict_proba(x_test)[:, 1] / len(folds))
    meta = LogisticRegression(C=1.0).fit(oof, y)
    return meta, oof, meta.predict_proba(test_features)[:, 1]

def emotion_windows(emotions, width=4, pad=-1):
    e = list(emotions) + [pad] * (width-1)
    return np.asarray([e[i:i+width] for i in range(len(emotions))])

def penultimate_rule(n_utterances):
    y = np.zeros(n_utterances, dtype=int)
    if n_utterances >= 2:
        y[n_utterances-2] = 1
    return y

print(emotion_windows([1, 1, 3], width=4))
print(penultimate_rule(5))

def robustness_diagnostics(y0, pred0, y1, pred1):
    y0, p0, y1, p1 = map(np.asarray, (y0, pred0, y1, pred1))
    same = y0 == y1
    changed_correct_anchor = (y0 != y1) & (p0 == y0)
    def mean_or_nan(values):
        return float(np.mean(values)) if len(values) else float('nan')
    return {
        'preserving_consistency': mean_or_nan(p0[same] == p1[same]),
        'altering_correct': mean_or_nan(
            p1[changed_correct_anchor] == y1[changed_correct_anchor]),
        'perturbed_accuracy': mean_or_nan(p1 == y1),
    }
