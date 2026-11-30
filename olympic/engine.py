"""Reproducible training, validation, checkpoints and real-data artifacts."""
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from torchvision.ops import box_iou, masks_to_boxes
from .data import ManifestDataset, Vocabulary, build_vocab, records, collate, check_split, array
from .tasks import make_model, step
from .metrics import classification_scores, f1, confusion, miou


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


class EpisodeSampler(Sampler):
    def __init__(self, data, config):
        self.groups = {}
        for i, row in enumerate(data.rows):
            self.groups.setdefault(int(row['y']), []).append(i)
        self.samples = config.get('shots', 1)+config.get('queries', 1)
        self.labels = [k for k, rows in self.groups.items() if len(rows) >= self.samples]
        self.ways = min(config.get('ways', 2), len(self.labels))
        if self.ways < 2:
            raise ValueError('Few-shot episodes need >=2 classes with shots+queries distinct samples each')
        self.episodes = config.get('episodes_per_epoch', max(1, len(data)//(self.ways*self.samples)))

    def __len__(self):
        return self.episodes

    def __iter__(self):
        for _ in range(self.episodes):
            labels = [self.labels[i] for i in torch.randperm(len(self.labels))[:self.ways].tolist()]
            yield [self.groups[k][i] for k in labels for i in torch.randperm(len(self.groups[k]))[:self.samples].tolist()]


def loader(path, c, vocab, training=False, episodic=False):
    data = ManifestDataset(path, c, vocab, training)
    if episodic:
        return DataLoader(data, batch_sampler=EpisodeSampler(data, c), collate_fn=collate, num_workers=c.get('workers', 0))
    return DataLoader(data, batch_size=c.get('batch_size', 8), shuffle=training,
                      collate_fn=collate, num_workers=c.get('workers', 0), drop_last=False)


def summarize(observations, classes, task):
    merged = {}
    for row in observations:
        for key, value in row.items():
            merged.setdefault(key, []).append(value)
    metrics = {}
    if 'class_true' in merged:
        p = sum(merged['class_pred'], []); t = sum(merged['class_true'], [])
        metrics.update(classification_scores(p, t, classes))
    if 'set' in merged:
        metrics['f1'] = f1(np.asarray(merged['set']).sum(0))
    if 'correct' in merged:
        metrics['accuracy'] = sum(merged['correct'])/max(sum(merged['total']), 1)
    if 'uas_correct' in merged:
        metrics['uas'] = sum(merged['uas_correct'])/max(sum(merged['total']), 1)
        metrics['las'] = metrics.pop('accuracy')
    if 'edits' in merged:
        metrics['cer'] = sum(merged['edits'])/max(sum(merged['characters']), 1)
    if 'mask_true' in merged:
        matrix = sum((confusion(p, t, classes if task == 'segmentation' else 2)
                      for pp, tt in zip(merged['mask_pred'], merged['mask_true']) for p, t in zip(pp, tt)),
                     np.zeros((classes if task == 'segmentation' else 2,)*2, np.int64))
        metrics['miou'] = miou(matrix)
    if 'psnr' in merged:
        metrics['psnr'] = float(np.mean(sum(merged['psnr'], [])))
    if 'absolute_error' in merged:
        metrics['mae'] = float(np.mean(sum(merged['absolute_error'], [])))
    if 'epe_sum' in merged:
        metrics['epe'] = sum(merged['epe_sum'])/max(sum(merged['pixels']), 1)
    if 'feature_std' in merged:
        metrics['feature_std'] = float(np.mean(merged['feature_std']))
    if 'nss' in merged:
        metrics['nss'] = float(np.mean(sum(merged['nss'], [])))
    if 'ood_score' in merged:
        from sklearn.metrics import roc_auc_score
        target = sum(merged['ood_true'], [])
        if len(set(target)) == 2:
            metrics['ood_auroc'] = float(roc_auc_score(target, sum(merged['ood_score'], [])))
    return metrics


def detection_targets(batch, root, device, task):
    targets = []
    for row in batch['row']:
        target = {'boxes': torch.tensor(row['boxes'], dtype=torch.float32, device=device).reshape(-1, 4),
                  'labels': torch.tensor(row['labels'], device=device, dtype=torch.long)}
        if task == 'instance':
            mask = array(row['masks'], root).to(device)
            # Input is an INSTANCE ID map, with zero background, or explicit N,H,W masks.
            if mask.ndim == 2:
                ids = torch.unique(mask); ids = ids[ids != 0]
                mask = mask[None].eq(ids[:, None, None])
            target['masks'] = mask.to(torch.uint8)
            if len(mask) != len(target['boxes']):
                raise ValueError('Instance IDs/boxes/labels must share the same sorted instance order')
        targets.append(target)
    return targets


def detection_ap(predictions, targets, classes, masks=False):
    aps = []
    for threshold in np.arange(.5, 1., .05):
        for label in range(1, classes+1):
            total = sum(int(t['labels'].eq(label).sum()) for t in targets)
            if not total:
                continue
            detections = []
            used = [set() for _ in targets]
            for image, p in enumerate(predictions):
                for index in torch.where(p['labels'] == label)[0].tolist():
                    detections.append((float(p['scores'][index]), image, index))
            tp, fp = [], []
            for _, image, index in sorted(detections, reverse=True):
                p, t = predictions[image], targets[image]
                indices = torch.where(t['labels'] == label)[0]
                if masks:
                    a = p['masks'][index, 0] > .5; b = t['masks'][indices].bool()
                    inter = (a & b).sum((-2, -1)); union = (a | b).sum((-2, -1))
                    overlap = inter/union.clamp_min(1)
                else:
                    overlap = box_iou(p['boxes'][index:index+1], t['boxes'][indices])[0]
                # Match the best UNMATCHED GT, not merely the best GT overall.
                eligible = [(float(iou), int(gt)) for iou, gt in zip(overlap, indices) if int(gt) not in used[image]]
                best, gt = max(eligible, default=(0., -1))
                hit = best >= threshold
                if hit:
                    used[image].add(gt)
                tp.append(int(hit)); fp.append(int(not hit))
            recall = np.cumsum(tp)/total
            precision = np.cumsum(tp)/np.maximum(np.cumsum(tp)+np.cumsum(fp), 1)
            ap = np.mean([precision[recall >= r].max(initial=0.) for r in np.linspace(0, 1, 101)])
            aps.append((threshold, ap))
    return {'map': float(np.mean([a for _, a in aps])) if aps else 0.,
            'ap50': float(np.mean([a for t, a in aps if abs(t-.5) < 1e-8])) if aps else 0.}


def retrieval_metrics(model, observations, device):
    # Evaluate against the WHOLE validation gallery, deduplicated by positive document ID.
    values = lambda key: sum([o[key] for o in observations], [])
    ids = values('positive_ids'); qids, dids = values('query_ids'), values('document_ids')
    queries, docs = values('query_embeddings'), values('document_embeddings')
    maxq, maxd = max(map(len, qids)), max(map(len, dids))
    if model.variant == 'dense':
        query = torch.tensor(queries, device=device); document = torch.tensor(docs, device=device)
    else:
        dim = len(queries[0][0])
        query = torch.zeros(len(ids), maxq, dim, device=device); document = torch.zeros(len(ids), maxd, dim, device=device)
        for i, (q, d) in enumerate(zip(queries, docs)):
            query[i, :len(q)] = torch.tensor(q, device=device); document[i, :len(d)] = torch.tensor(d, device=device)
    qi = torch.tensor([x+[0]*(maxq-len(x)) for x in qids], device=device)
    di = torch.tensor([x+[0]*(maxd-len(x)) for x in dids], device=device)
    unique = list(dict.fromkeys(ids)); selected = [ids.index(i) for i in unique]
    score = model.scores(query, document[selected], qi, di[selected])
    rank = score.argsort(-1, descending=True).tolist()
    return {f'recall@{k}': sum(ids[i] in [unique[j] for j in r[:k]] for i, r in enumerate(rank))/len(ids) for k in (1, 5, 10)}


def run_epoch(model, batches, c, vocab, device, optimizer=None, anchor=None):
    training = optimizer is not None
    model.train(training)
    observations, predictions, total_loss, examples = [], [], 0., 0
    detector = c['task'] in ('detection', 'instance')
    det_predictions, det_targets = [], []
    for batch in batches:
        batch = move(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            if detector:
                target = detection_targets(batch, batches.dataset.root, device, c['task'])
                if training:
                    losses = model(list(batch['x']), target)
                    loss = sum(losses.values()); pred = []
                else:
                    pred = model(list(batch['x'])); loss = torch.zeros((), device=device)
                    det_predictions.extend([{k: v.detach().cpu() for k, v in p.items()} for p in pred])
                    det_targets.extend([{k: v.detach().cpu() for k, v in t.items()} for t in target])
                obs = {}
                pred = [{k: v.detach().cpu().tolist() for k, v in p.items()} for p in pred]
            else:
                loss, pred, obs = step(model, batch, c, vocab, training)
            if anchor and c.get('l2_sp', 0):
                loss = loss+c['l2_sp']*sum((p-anchor[n]).square().sum() for n, p in model.named_parameters())
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss on IDs {batch["id"]}')
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), c.get('grad_clip', 1.))
                optimizer.step()
                if c['task'] == 'ssl':
                    model.update_teacher()
        total_loss += float(loss.detach())*len(batch['id']); examples += len(batch['id'])
        observations.append(obs)
        if c['task'] == 'fewshot':
            predictions.append({'episode_ids': batch['id'], 'query_predictions': pred})
        else:
            predictions.extend({'id': i, 'prediction': p} for i, p in zip(batch['id'], pred))
    metrics = summarize(observations, c.get('classes', 2), c['task'])
    if detector and not training:
        metrics.update(detection_ap(det_predictions, det_targets, c['classes'], c['task'] == 'instance'))
    if c['task'] == 'retrieval':
        with torch.no_grad():
            metrics.update(retrieval_metrics(model, observations, device))
    metrics['loss'] = total_loss/max(examples, 1)
    return metrics, predictions


def train(config, train_path, valid_path, output, resume=None, init=None):
    c = json.loads(Path(config).read_text()) if isinstance(config, (str, Path)) else dict(config)
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    seed_all(c.get('seed', 42)); torch.set_num_threads(c.get('cpu_threads', 2))
    device = torch.device(c.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    training, validation = records(train_path), records(valid_path)
    check_split(training, validation)
    if c.get('novel_classes') and {r['y'] for r in training} & {r['y'] for r in validation}:
        raise ValueError('Novel-class few-shot protocol requires disjoint train/validation classes')
    vocab = build_vocab(training, c.get('unit', 'word'))
    model = make_model(c, len(vocab.tokens)).to(device)
    if init:
        state = torch.load(init, map_location=device, weights_only=False)
        model.load_state_dict(state.get('model', state))
    if c['task'] == 'decoder_repair' and not init and not resume:
        raise ValueError('Repair requires --init with the corrupted decoder checkpoint; scratch is a different experiment')
    anchor = {n: p.detach().clone() for n, p in model.named_parameters()} if c.get('l2_sp', 0) else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.get('lr', .001), weight_decay=c.get('weight_decay', .01))
    first_epoch, best, bad = 0, None, 0
    history = []
    if resume:
        saved = torch.load(resume, map_location=device, weights_only=False)
        if saved['config'] != c or saved['vocab'] != {'tokens': vocab.tokens, 'unit': vocab.unit}:
            raise ValueError('Resume configuration/vocabulary differs from checkpoint')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        first_epoch, best, bad = saved['epoch']+1, saved['best'], saved['bad_epochs']
        history = saved['history']; torch.set_rng_state(saved['rng'].cpu())
        if saved.get('cuda_rng') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        if saved.get('anchor') is not None:
            anchor = {n: p.to(device) for n, p in saved['anchor'].items()}
    vocab.save(out/'vocab.json')
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    provenance = {'train_sha256': digest(train_path), 'valid_sha256': digest(valid_path),
                  'train_examples': len(training), 'valid_examples': len(validation), 'device': str(device),
                  'parameters': sum(p.numel() for p in model.parameters()), 'scope': 'Measured on the supplied manifests only.'}
    if resume and any(saved.get('data', {}).get(k) != provenance[k] for k in ('train_sha256','valid_sha256')):
        raise ValueError('Training/validation manifest changed on resume')
    start = time.monotonic()
    episodes = c['task'] == 'fewshot'
    train_loader, val_loader = loader(train_path, c, vocab, True, episodes), loader(valid_path, c, vocab, episodic=episodes)
    for epoch in range(first_epoch, c.get('epochs', 20)):
        train_metrics, _ = run_epoch(model, train_loader, c, vocab, device, optimizer, anchor)
        # Fix stochastic validation noise/views across epochs for comparable checkpoint selection.
        rng = torch.get_rng_state(); cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(c.get('seed', 42)+1000)
        valid_metrics, predictions = run_epoch(model, val_loader, c, vocab, device)
        torch.set_rng_state(rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        metric = c.get('select_metric', 'loss')
        if metric not in valid_metrics:
            raise ValueError(f'Selection metric {metric} absent: {valid_metrics}')
        score = valid_metrics[metric]
        improved = best is None or (score > best if c.get('maximize', False) else score < best)
        best, bad = (score, 0) if improved else (best, bad+1)
        row = {'epoch': epoch+1, 'train': train_metrics, 'valid': valid_metrics,
               'seconds': round(time.monotonic()-start, 3)}
        history.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
        checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'config': c,
                      'vocab': {'tokens': vocab.tokens, 'unit': vocab.unit}, 'epoch': epoch,
                      'best': best, 'bad_epochs': bad, 'history': history, 'rng': torch.get_rng_state(),
                      'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                      'data': provenance, 'anchor': anchor}
        torch.save(checkpoint, out/'last.pt')
        if improved:
            torch.save(checkpoint, out/'best.pt')
            save_predictions(predictions, out/'validation_predictions.json', dense=c['task'] in DENSE_TASKS)
        (out/'history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2))
        if bad >= c.get('patience', 6):
            break
    provenance['seconds'] = round(time.monotonic()-start, 3)
    provenance['peak_vram_bytes'] = torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0
    (out/'run.json').write_text(json.dumps(provenance, indent=2))
    return history


DENSE_TASKS = {'segmentation', 'saliency', 'change', 'restoration', 'repair', 'decoder_repair', 'depth', 'stereo', 'flow', 'counting', 'video_mask', 'diffusion'}


def save_predictions(rows, path, dense=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if dense:
        folder = path.parent/(path.stem+'_arrays'); folder.mkdir(exist_ok=True)
        compact = []
        for row in rows:
            filename = hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.npy'
            np.save(folder/filename, np.asarray(row['prediction']))
            compact.append({'id': row['id'], 'array': str((folder/filename).relative_to(path.parent))})
        rows = compact
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
