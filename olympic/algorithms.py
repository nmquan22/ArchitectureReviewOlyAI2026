"""Algorithms that change the learning/inference protocol rather than the backbone."""
import copy
import itertools
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from .vision import Encoder


class SSL(nn.Module):
    def __init__(self, width=32, variant='simclr'):
        super().__init__()
        self.variant = variant
        self.encoder = Encoder(3, width)
        self.project = nn.Sequential(nn.Linear(width, width*2), nn.GELU(), nn.Linear(width*2, width))
        self.predictor = nn.Linear(width, width)
        self.teacher = copy.deepcopy(nn.Sequential(self.encoder, nn.AdaptiveAvgPool2d(1), nn.Flatten(), self.project)).requires_grad_(False)

    def forward(self, x):
        return self.project(self.encoder(x).mean((-2, -1)))

    def loss(self, a, b):
        za, zb = self(a), self(b)
        if self.variant == 'vicreg':
            invariance = F.mse_loss(za, zb)
            variance = (F.relu(1-za.std(0, unbiased=False)) + F.relu(1-zb.std(0, unbiased=False))).mean()
            def covariance(z):
                z = z-z.mean(0)
                cov = z.T @ z / max(len(z)-1, 1)
                return (cov-torch.diag(cov.diag())).square().sum()/z.shape[1]
            return 25*invariance+25*variance+covariance(za)+covariance(zb)
        if self.variant == 'byol':
            with torch.no_grad():
                ta, tb = self.teacher(a), self.teacher(b)
            return (2-2*(F.normalize(self.predictor(za), dim=-1)*F.normalize(tb, dim=-1)).sum(-1)).mean()/2 + (2-2*(F.normalize(self.predictor(zb), dim=-1)*F.normalize(ta, dim=-1)).sum(-1)).mean()/2
        z = F.normalize(torch.cat([za, zb]), dim=-1)
        logits = z @ z.T/.2
        logits.fill_diagonal_(-1e4)
        labels = (torch.arange(len(z), device=z.device)+len(za)) % len(z)
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def update_teacher(self, momentum=.99):
        online = nn.Sequential(self.encoder, nn.AdaptiveAvgPool2d(1), nn.Flatten(), self.project)
        for target, source in zip(self.teacher.parameters(), online.parameters()):
            target.lerp_(source, 1-momentum)


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.strength*gradient, None


def pcgrad(gradients):
    """Project against the ORIGINAL other gradients; caller owns per-task backward."""
    projected = []
    for i, original in enumerate(gradients):
        current = original.clone()
        for j in torch.randperm(len(gradients)).tolist():
            if i != j:
                other = gradients[j]
                dot = current.dot(other)
                if dot < 0:
                    current = current-dot/other.square().sum().clamp_min(1e-12)*other
        projected.append(current)
    return torch.stack(projected).mean(0)


class LoRALinear(nn.Module):
    def __init__(self, base, rank=4):
        super().__init__()
        self.base = copy.deepcopy(base).requires_grad_(False)
        self.a = nn.Parameter(torch.randn(rank, base.in_features)*.02)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x)+F.linear(F.linear(x, self.a), self.b)


def sinkhorn(logits, iterations=30):
    """Equal-size, balanced transport; unmatched/dustbin marginals need a separate protocol."""
    z = logits
    for _ in range(iterations):
        z = z-torch.logsumexp(z, -1, keepdim=True)
        z = z-torch.logsumexp(z, -2, keepdim=True)
    return z.exp()


@torch.no_grad()
def decode_assignment(logits, method='row'):
    """Last column is a reusable unmatched option, not a unique target descriptor."""
    if method == 'row':
        indices = logits.argmax(-1)
        return torch.where(indices == logits.shape[-1]-1, -1, indices)
    if method != 'hungarian':
        raise ValueError('assignment must be row or hungarian')
    output = []
    for scores in logits:
        n, m = scores.shape[0], scores.shape[1]-1
        # N dummy columns permit EVERY source to remain unmatched independently.
        extended = torch.cat([scores[:, :m], scores[:, m:].expand(n, n)], 1)
        rows, columns = linear_sum_assignment(extended.cpu().numpy(), maximize=True)
        matches = torch.full((n,), -1, device=logits.device, dtype=torch.long)
        valid = columns < m
        matches[torch.as_tensor(rows[valid], device=logits.device)] = torch.as_tensor(columns[valid], device=logits.device)
        output.append(matches)
    return torch.stack(output)


def prototypes(support, labels, query, classes):
    means = torch.stack([support[labels == k].mean(0) for k in range(classes)])
    return -torch.cdist(query, means).square()


def pgd(model, image, labels, epsilon=8/255, steps=20, step_size=2/255, protected_model=None, preserve_weight=1.):
    """Untargeted attack in raw [0,1] image space; preprocessing belongs inside model."""
    original = image.detach()
    x = (original+torch.empty_like(original).uniform_(-epsilon, epsilon)).clamp(0, 1)
    with torch.enable_grad():
        for _ in range(steps):
            x = x.detach().requires_grad_(True)
            objective = F.cross_entropy(model(x), labels)
            if protected_model is not None:
                objective = objective-preserve_weight*F.cross_entropy(protected_model(x), labels)
            gradient, = torch.autograd.grad(objective, x)
            x = x + step_size*gradient.sign()
            x = torch.max(torch.min(x, original+epsilon), original-epsilon).clamp(0, 1)
    return x.detach()


def integrated_gradients(model, inputs, labels, baseline=None, steps=32):
    baseline = torch.zeros_like(inputs) if baseline is None else baseline
    total = torch.zeros_like(inputs)
    with torch.enable_grad():
        for index in range(steps+1):
            x = (baseline+(inputs-baseline)*(index/steps)).detach().requires_grad_(True)
            score = model(x).gather(1, labels[:, None]).sum()
            gradient, = torch.autograd.grad(score, x)
            total += gradient*(.5 if index in (0, steps) else 1.)
    return (inputs-baseline)*total/steps


@torch.no_grad()
def coreset(features, count):
    count = min(count, len(features))
    chosen = [0]
    distance = torch.cdist(features, features[:1]).squeeze(1)
    for _ in range(1, count):
        distance[chosen] = -1
        idx = int(distance.argmax())
        chosen.append(idx)
        distance = torch.minimum(distance, torch.cdist(features, features[idx:idx+1]).squeeze(1))
    return features[chosen]


def patch_features(x, stride=4):
    """Checkpoint-free RGB/local-contrast descriptor. A deliberately weak normal-only baseline."""
    mean = F.avg_pool2d(x, 3, 1, 1)
    local = F.avg_pool2d(torch.cat([x, x-mean], 1), stride, stride)
    return local.permute(0, 2, 3, 1).contiguous()


@torch.no_grad()
def anomaly_scores(x, bank, chunk=1024):
    features = patch_features(x)
    flat = features.reshape(-1, features.shape[-1])
    distances = torch.cat([torch.cdist(part, bank).min(1).values for part in flat.split(chunk)])
    return distances.reshape(features.shape[:-1])


def dependency_tree(scores):
    """Single-root directed MST. scores[dependent, head], head=0 is artificial ROOT."""
    import networkx as nx
    scores = np.asarray(scores)
    n = len(scores)
    best_score, best_heads = -np.inf, None
    for root_child in range(1, n+1):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(n+1))
        for dependent in range(1, n+1):
            allowed = [0] if dependent == root_child else range(1, n+1)
            for head in allowed:
                if head != dependent:
                    graph.add_edge(head, dependent, weight=float(scores[dependent-1, head]))
        tree = nx.maximum_spanning_arborescence(graph)
        heads = [next(tree.predecessors(d)) for d in range(1, n+1)]
        total = sum(scores[d, h] for d, h in enumerate(heads))
        if total > best_score:
            best_score, best_heads = total, heads
    return best_heads


def track_frames(rows, threshold=.3, max_age=2):
    """IoU + constant-velocity association, class gating, persistent IDs; one video per call."""
    tracks, next_id, result = {}, 0, []
    def iou(a, b):
        top = np.maximum(a[:2], b[:2]); bottom = np.minimum(a[2:], b[2:])
        inter = np.maximum(bottom-top, 0).prod()
        area = np.maximum(a[2:]-a[:2], 0).prod()+np.maximum(b[2:]-b[:2], 0).prod()-inter
        return inter/max(area, 1e-9)
    for row in sorted(rows, key=lambda r: r['frame']):
        frame = row['frame']; boxes = np.asarray(row['boxes'], dtype=float).reshape(-1, 4)
        labels = row.get('labels', [0]*len(boxes))
        tracks = {k: v for k, v in tracks.items() if frame-v['frame'] <= max_age}
        keys = list(tracks)
        cost = np.ones((len(keys), len(boxes)))
        for i, key in enumerate(keys):
            tr = tracks[key]; predicted = tr['box']+tr['velocity']*(frame-tr['frame'])
            for j, box in enumerate(boxes):
                if tr['label'] == labels[j]:
                    cost[i, j] = 1-iou(predicted, box)
        assignments = {}
        if cost.size:
            ii, jj = linear_sum_assignment(cost)
            assignments = {j: keys[i] for i, j in zip(ii, jj) if cost[i, j] <= 1-threshold}
        identities = []
        for j, box in enumerate(boxes):
            key = assignments.get(j)
            if key is None:
                key = next_id; next_id += 1
                velocity = np.zeros(4)
            else:
                tr = tracks[key]; velocity = (box-tr['box'])/(frame-tr['frame'])
            tracks[key] = dict(box=box, velocity=velocity, frame=frame, label=labels[j])
            identities.append(key)
        result.append({'id': str(row['id']), 'frame': frame, 'track_ids': identities, 'boxes': boxes.tolist()})
    return result
