"""Task contracts, supervised objectives and decoders used by the real-data runners."""
import itertools
import math
import importlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from . import vision, nlp
from .algorithms import SSL, prototypes, dependency_tree, decode_assignment
from .metrics import edit_distance, set_counts, bio_entities


def make_model(c, vocab_size=5):
    task, width = c['task'], c.get('width', 32)
    if c.get('model_factory'):
        module, name = c['model_factory'].split(':')
        return getattr(importlib.import_module(module), name)(**c.get('model_kwargs', {}))
    classes, channels = c.get('classes', 2), c.get('channels', 3)
    if task in ('classification', 'multilabel', 'regression', 'ood'):
        model = vision.ImageClassifier(classes, channels, width, c.get('backbone', 'small'))
        if c.get('domain_weight'):
            if c.get('backbone', 'small') != 'small':
                raise ValueError('Domain baseline uses the inspectable small encoder')
            model.domain = nn.Linear(width, c.get('domains', 2))
        return model
    if task == 'fewshot':
        return vision.Encoder(channels, width)
    if task in ('segmentation', 'counting', 'depth', 'change', 'saliency'):
        return vision.UNet(channels*(2 if task == 'change' else 1), classes if task == 'segmentation' else 1, width)
    if task == 'keypoint':
        return vision.Keypoints(c['keypoints'], c.get('variant', 'heatmap'), width)
    if task in ('restoration', 'repair'):
        return vision.Restoration(channels, c.get('scale', 1), width, c.get('depth', 6), c.get('residual', True))
    if task == 'decoder_repair':
        return vision.LatentDecoder(c.get('latent_dim', 128), c.get('image_size', 32), channels, width)
    if task == 'flow':
        return vision.CorrelationFlow(width, c.get('radius', 3), c.get('iterations', 3))
    if task == 'stereo':
        return vision.Stereo(width, c.get('max_disp', 16))
    if task == 'ocr':
        return vision.OCR(vocab_size, width)
    if task == 'image_seq2seq':
        return vision.ImageSeq2Seq(vocab_size, width, c.get('max_length', 256))
    if task == 'video':
        return vision.VideoClassifier(classes, width)
    if task == 'video_mask':
        return vision.VideoMask(width)
    if task == 'points':
        return vision.PointNet(classes, width)
    if task == 'matching':
        return vision.FeatureMatcher(c.get('feature_dim', 128), width)
    if task == 'robot':
        return vision.Robot(vocab_size, width)
    if task == 'ssl':
        return SSL(width, c.get('variant', 'simclr'))
    if task == 'diffusion':
        return vision.Diffusion(channels, width, c.get('noise_steps', 100))
    if task in ('text', 'text_regression', 'candidate'):
        return nlp.TextClassifier(vocab_size, 1 if task == 'candidate' else classes, width,
                                  c.get('variant', 'bilstm'), c.get('layers', 2), c.get('max_length', 256))
    if task in ('tagging', 'editing'):
        model = nlp.TokenTagger(vocab_size, classes, width=width, variant=c.get('variant', 'bilstm'))
        if c.get('crf'):
            model.crf = nlp.CRF(classes)
        return model
    if task == 'span':
        return nlp.SpanModel(vocab_size, classes, width)
    if task in ('relation', 'coref'):
        return nlp.RelationModel(vocab_size, classes if task == 'relation' else 1, width)
    if task == 'qa':
        return nlp.QA(vocab_size, width)
    if task == 'retrieval':
        return nlp.Retriever(vocab_size, width, c.get('variant', 'dense'))
    if task == 'seq2seq':
        return nlp.Seq2Seq(vocab_size, width, c.get('layers', 2), c.get('max_length', 256))
    if task == 'parsing':
        return nlp.Parser(vocab_size, classes, width)
    if task == 'boundary':
        return nlp.Boundary(vocab_size, width)
    if task in ('detection', 'instance'):
        from torchvision.models.detection import FasterRCNN, MaskRCNN
        from torchvision.models.detection.rpn import AnchorGenerator
        from torchvision.ops import MultiScaleRoIAlign
        backbone = vision.Encoder(channels, width)
        backbone.out_channels = width
        constructor = MaskRCNN if task == 'instance' else FasterRCNN
        return constructor(backbone, num_classes=classes+1, min_size=c.get('image_size', 128),
                           max_size=c.get('image_size', 128),
                           rpn_anchor_generator=AnchorGenerator(((8, 16, 32, 64),), ((.5, 1., 2.),)),
                           box_roi_pool=MultiScaleRoIAlign(['0'], 7, 2),
                           rpn_pre_nms_top_n_train=200, rpn_post_nms_top_n_train=100,
                           rpn_pre_nms_top_n_test=100, rpn_post_nms_top_n_test=50)
    raise ValueError(f'Unknown task: {task}')


def _tags(row, length):
    target = list(row['tags'])
    if len(target) != length:
        raise ValueError('Exactly one tag per whitespace token is required')
    return target


def _keypoint_target(points, shape, sigma):
    height, width = shape
    yy, xx = torch.meshgrid(torch.linspace(0, 1, height, device=points.device),
                            torch.linspace(0, 1, width, device=points.device), indexing='ij')
    distance = (xx-points[..., 0, None, None]).square() + (yy-points[..., 1, None, None]).square()
    return (-distance/(2*sigma*sigma)).exp()


def _dense_target(batch, prediction):
    target = batch['y'].float()
    if target.ndim == prediction.ndim-1:
        target = target[:, None]
    if target.shape != prediction.shape:
        raise ValueError(f'Prediction/target shape mismatch: {prediction.shape} / {target.shape}; prepare aligned data')
    return target


def step(model, batch, c, vocab, training):
    """Return differentiable loss, JSON-serializable predictions, additive metric observations."""
    task, x, rows = c['task'], batch['x'], batch['row']
    device = x.device
    obs, prediction = {}, []
    if task in ('classification', 'points', 'video', 'robot', 'text', 'ood'):
        logits = model(x, batch['mission'], batch['meta']) if task == 'robot' else model(x)
        y = batch['y'].long().reshape(-1)
        valid = y.ge(0)
        loss = F.cross_entropy(logits[valid], y[valid]) if valid.any() else logits.sum()*0
        if c.get('keep_fraction', 1.) < 1 and training and valid.any():
            per = F.cross_entropy(logits[valid], y[valid], reduction='none')
            loss = per.topk(max(1, int(len(per)*c['keep_fraction'])), largest=False).values.mean()
        if c.get('domain_weight') and training:
            from .algorithms import GradientReverse
            feature = model.encoder(x).mean((-2, -1))
            domain = torch.tensor([r['domain'] for r in rows], device=device)
            loss = loss + F.cross_entropy(model.domain(GradientReverse.apply(feature, c['domain_weight'])), domain)
        prediction = logits.argmax(-1).tolist()
        obs = {'class_pred': np.asarray(prediction)[valid.cpu().numpy()].tolist(), 'class_true': y[valid].tolist(),
               'probabilities': logits.softmax(-1).detach().cpu().tolist()}
        if task == 'ood':
            obs.update(ood_score=(-torch.logsumexp(logits, -1)).detach().cpu().tolist(), ood_true=y.lt(0).long().tolist())
    elif task in ('multilabel', 'regression', 'text_regression'):
        logits = model(x)
        y = batch['y'].float().reshape_as(logits)
        if task == 'multilabel':
            loss = F.binary_cross_entropy_with_logits(logits, y)
            pred = logits.sigmoid() > c.get('threshold', .5)
            obs = {'set': [int((pred & y.bool()).sum()), int((pred & ~y.bool()).sum()), int((~pred & y.bool()).sum())]}
        else:
            loss = F.mse_loss(logits, y)
            obs = {'absolute_error': (logits-y).abs().detach().flatten().tolist()}
            pred = logits
        prediction = pred.detach().cpu().tolist()
    elif task in ('segmentation', 'change'):
        logits = model(x.flatten(1, 2) if task == 'change' else x)
        y = batch['y'].long()
        if task == 'change':
            logits = torch.cat([torch.zeros_like(logits), logits], 1)
        loss = F.cross_entropy(logits, y, ignore_index=255)
        pred = logits.argmax(1)
        prediction = pred.detach().cpu().tolist()
        obs = {'mask_pred': prediction, 'mask_true': y.cpu().tolist()}
    elif task in ('restoration', 'repair', 'decoder_repair', 'depth', 'stereo', 'counting'):
        pred = model(x)
        if task == 'counting':
            pred = F.softplus(pred)
        y = _dense_target(batch, pred)
        valid = torch.isfinite(y)
        if task in ('depth', 'stereo'):
            valid &= y.gt(0)
        valid &= batch.get('valid', torch.ones_like(y, dtype=torch.bool)).reshape_as(y)
        if not valid.any():
            raise ValueError('Batch has no valid supervised pixels')
        loss = (pred-y).abs()[valid].mean()
        if task == 'counting':
            loss = F.mse_loss(pred, y)
            obs = {'absolute_error': (pred.sum((1, 2, 3))-y.sum((1, 2, 3))).abs().detach().tolist()}
        elif task in ('restoration', 'repair', 'decoder_repair'):
            mse = (pred-y).square().flatten(1).mean(1)
            obs = {'psnr': (-10*mse.clamp_min(1e-12).log10()).detach().tolist()}
        else:
            obs = {'absolute_error': (pred-y).abs()[valid].detach().tolist()}
        prediction = pred.detach().cpu().tolist()
    elif task == 'flow':
        outputs = model(x)
        y = batch['y'].float()
        valid = torch.isfinite(y).all(1) & (y.abs() < 1e8).all(1)
        valid &= batch.get('valid', torch.ones_like(valid)).reshape_as(valid)
        if not valid.any():
            raise ValueError('No valid flow pixels')
        safe = torch.nan_to_num(y)
        loss = sum(.8**(len(outputs)-1-i)*(p-safe).abs().mean(1)[valid].mean() for i, p in enumerate(outputs))
        pred = outputs[-1]
        epe = (pred-safe).square().sum(1).sqrt()
        obs = {'epe_sum': float(epe[valid].detach().sum()), 'pixels': int(valid.sum())}
        prediction = pred.detach().cpu().tolist()
    elif task == 'keypoint':
        pred = model(x)
        points = torch.tensor([r['points'] for r in rows], device=device, dtype=torch.float)
        xy, visibility = points[..., :2], points[..., 2] > 0
        if c.get('variant') == 'coordinate':
            decoded = pred
            per_point = (pred-xy).square().mean(-1)
        else:
            target = _keypoint_target(points, pred.shape[-2:], c.get('sigma', .05))
            per_point = (pred-target).square().mean((-2, -1))
            index = pred.flatten(2).argmax(-1)
            decoded = torch.stack([index % pred.shape[-1]/max(pred.shape[-1]-1, 1),
                                   index // pred.shape[-1]/max(pred.shape[-2]-1, 1)], -1)
        loss = (per_point*visibility).sum()/visibility.sum().clamp_min(1)
        distance = (decoded-xy).square().sum(-1).sqrt()
        obs = {'correct': int(((distance < c.get('pck_radius', .05)) & visibility).sum()), 'total': int(visibility.sum())}
        prediction = decoded.detach().cpu().tolist()
    elif task == 'saliency':
        logits = model(x)[:, 0]
        y = batch['y'].float()
        mass = y.flatten(1).sum(1)
        if (mass <= 0).any(): raise ValueError('Saliency target requires at least one fixation/image')
        density = y/mass[:, None, None]
        logp = logits.flatten(1).log_softmax(1).reshape_as(logits)
        loss = -(density*logp).sum((1, 2)).mean()
        probabilities = logp.exp()
        standardized = (probabilities-probabilities.mean((1, 2), keepdim=True))/probabilities.std((1, 2), keepdim=True).clamp_min(1e-8)
        obs = {'nss': ((standardized*y).sum((1, 2))/mass).detach().tolist()}
        prediction = probabilities.detach().cpu().tolist()
    elif task == 'ocr':
        logits = model(x)
        strings = [r['transcript'] for r in rows]
        targets = [vocab.encode(s) for s in strings]
        lengths = torch.tensor([len(t) for t in targets], device=device)
        if any(len(t)+sum(a == b for a, b in zip(t, t[1:])) > logits.shape[1] for t in targets):
            raise ValueError('CTC path too short for label/repeated characters; increase image width')
        loss = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1),
                         torch.tensor(sum(targets, []), device=device),
                         torch.full((len(x),), logits.shape[1], dtype=torch.long), lengths.cpu(), blank=0)
        for ids in logits.argmax(-1).tolist():
            collapsed = [k for k, _ in itertools.groupby(ids) if k != 0]
            prediction.append(vocab.decode(collapsed))
        obs = {'edits': sum(edit_distance(p, t) for p, t in zip(prediction, strings)),
               'characters': sum(map(len, strings)), 'correct': sum(p == t for p, t in zip(prediction, strings)), 'total': len(x)}
    elif task == 'matching':
        logits = model(x)
        y = batch['y'].long()
        target = torch.where(y.ge(0), y, torch.full_like(y, logits.shape[-1]-1))
        loss = F.cross_entropy(logits.transpose(1, 2), target)
        pred = decode_assignment(logits, c.get('assignment', 'row'))
        prediction = pred.tolist()
        obs = {'correct': int(pred.eq(y).sum()), 'total': y.numel()}
    elif task == 'fewshot':
        feature = model(x).mean((-2, -1))
        y = batch['y'].long()
        eligible = [k for k in y.unique() if (y == k).sum() >= 2]
        if not eligible:
            raise ValueError('Episode needs >=2 samples/class; use a balanced episode manifest/batch')
        support, query, slabel, qlabel = [], [], [], []
        for local, k in enumerate(eligible):
            idx = torch.where(y == k)[0]
            shots = c.get('shots', 1)
            support.extend(feature[idx[:shots]].unbind()); slabel.extend([local]*shots)
            query.extend(feature[idx[shots:]].unbind()); qlabel.extend([local]*(len(idx)-shots))
        logits = prototypes(torch.stack(support), torch.tensor(slabel, device=device), torch.stack(query), len(eligible))
        target = torch.tensor(qlabel, device=device)
        loss = F.cross_entropy(logits, target)
        obs = {'correct': int(logits.argmax(-1).eq(target).sum()), 'total': len(target)}
        # Episode predictions refer only to queries; exports name that protocol explicitly.
        prediction = [{'episode_label': int(k)} for k in logits.argmax(-1)]
    elif task == 'ssl':
        a = (x+.05*torch.randn_like(x)).clamp(0, 1)
        b = (x+.05*torch.randn_like(x)).clamp(0, 1)
        if training:
            b = b.flip(-1)
        loss = model.loss(a, b)
        prediction = model(x).detach().cpu().tolist()
        obs = {'feature_std': model(x).std(0, unbiased=False).mean().detach().item()}
    elif task == 'diffusion':
        time = torch.randint(len(model.beta), (len(x),), device=device)
        clean = x*2-1
        noise = torch.randn_like(clean)
        abar = model.alpha_bar[time][:, None, None, None]
        noisy = abar.sqrt()*clean+(1-abar).sqrt()*noise
        pred = model(noisy, time)
        loss = F.mse_loss(pred, noise)
        prediction = pred.detach().cpu().tolist()
    elif task == 'video_mask':
        y = batch['y'].float()
        logits = model(x, y[:, 0])
        loss = F.binary_cross_entropy_with_logits(logits, y[:, 1:])
        prediction = logits.sigmoid().gt(.5).long().cpu().tolist()
        obs = {'mask_pred': prediction, 'mask_true': y[:, 1:].long().cpu().tolist()}
    elif task in ('tagging', 'editing'):
        logits = model(x)
        tags = torch.full_like(x, -100)
        for i, row in enumerate(rows):
            target = _tags(row, int(x[i].ne(0).sum()))
            tags[i, :len(target)] = torch.tensor(target, device=device)
        mask = tags.ne(-100)
        loss = model.crf(logits, tags, mask) if hasattr(model, 'crf') else F.cross_entropy(logits.transpose(1, 2), tags, ignore_index=-100)
        prediction = model.crf.decode(logits, mask) if hasattr(model, 'crf') else [z[:int(m.sum())] for z, m in zip(logits.argmax(-1).tolist(), mask)]
        if c.get('tag_names'):
            counts = np.zeros(3, dtype=int)
            for p, row in zip(prediction, rows):
                names = c['tag_names']
                counts += set_counts(bio_entities([names[k] for k in p]), bio_entities([names[k] for k in row['tags']]))
            obs = {'set': counts.tolist()}
        else:
            obs = {'correct': sum(sum(a == b for a, b in zip(p, r['tags'])) for p, r in zip(prediction, rows)), 'total': int(mask.sum())}
    elif task == 'span':
        candidates = [nlp.spans(int(ids.ne(0).sum()), c.get('max_span_width', 12)) for ids in x]
        logits = model(x, candidates)
        losses, counts = [], np.zeros(3, int)
        for score, candidate, row in zip(logits, candidates, rows):
            gold = {(a, b): label+1 for a, b, label in row['spans']}
            missing = set(gold)-set(candidate)
            if missing:
                raise ValueError(f'Gold spans pruned by max_span_width: {missing}')
            target = torch.tensor([gold.get(p, 0) for p in candidate], device=device)
            losses.append(F.cross_entropy(score, target))
            pred = [(a, b, k-1) for (a, b), k in zip(candidate, score.argmax(-1).tolist()) if k]
            prediction.append(pred); counts += set_counts(pred, row['spans'])
        loss = torch.stack(losses).mean(); obs = {'set': counts.tolist()}
    elif task in ('relation', 'coref'):
        entities = [r['entities'] for r in rows]
        results = model(x, entities)
        losses, counts = [], np.zeros(3, int)
        for (logits, pairs), row in zip(results, rows):
            if not pairs:
                prediction.append([]); continue
            if task == 'relation':
                gold = {tuple(z) for z in row['relations']}
            else:
                clusters = row['clusters']
                gold = {(i, j, 0) for i, j in pairs if clusters[i] == clusters[j]}
            target = torch.tensor([[float((i, j, r) in gold) for r in range(logits.shape[1])] for i, j in pairs], device=device)
            losses.append(F.binary_cross_entropy_with_logits(logits, target))
            pred = [(i, j, r) for (i, j), scores in zip(pairs, logits.sigmoid().tolist()) for r, score in enumerate(scores) if score > c.get('threshold', .5)]
            prediction.append(pred); counts += set_counts(pred, gold)
        loss = torch.stack(losses).mean() if losses else sum(p.sum() for p in model.parameters())*0
        obs = {'set': counts.tolist()}
    elif task == 'qa':
        logits = model(x, batch['context_start'])
        target = batch['y'].long()
        loss = F.cross_entropy(logits[:, 0], target[:, 0])+F.cross_entropy(logits[:, 1], target[:, 1])
        for score, start in zip(logits, batch['context_start']):
            pair_score = score[0, :, None]+score[1, None, :]
            positions = torch.arange(len(score[0]), device=device)
            length = positions[None]-positions[:, None]
            pair_score = pair_score.masked_fill((length < 0) | (length >= c.get('max_answer_length', 32)), -1e9)
            index = int(pair_score.argmax()); a, b = divmod(index, len(score[0]))
            prediction.append([a-int(start), b-int(start)])
        obs = {'correct': sum(p == r['answer'] for p, r in zip(prediction, rows)), 'total': len(x)}
    elif task == 'retrieval':
        positive = batch['positive']
        q, d = model(x), model(positive)
        score = model.scores(q, d, x, positive)/c.get('temperature', .1)
        docids = [r.get('positive_id', r['positive']) for r in rows]
        mask = torch.tensor([[a == b for b in docids] for a in docids], device=device)
        loss = (torch.logsumexp(score, -1)-torch.logsumexp(score.masked_fill(~mask, -1e4), -1)).mean()
        prediction = q.detach().cpu().tolist()
        obs = {'query_embeddings': prediction, 'document_embeddings': d.detach().cpu().tolist(), 'query_ids': x.tolist(), 'document_ids': positive.tolist(), 'positive_ids': docids}
    elif task in ('seq2seq', 'image_seq2seq'):
        y = batch['y'].long().clamp_min(0)
        logits = model(x, y[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), y[:, 1:], ignore_index=0, label_smoothing=c.get('label_smoothing', .1))
        if not training:
            generated = model.generate(x, min(c.get('max_new_tokens', 64), c.get('max_length', 256)-1))
            prediction = [vocab.decode(ids) for ids in generated.tolist()]
            gold = [r['target_text'] if task == 'seq2seq' else r['transcript'] for r in rows]
            obs = {'correct': sum(p == t for p, t in zip(prediction, gold)), 'total': len(x),
                   'edits': sum(edit_distance(p, t) for p, t in zip(prediction, gold)), 'characters': sum(map(len, gold))}
    elif task == 'candidate':
        from torch.nn.utils.rnn import pad_sequence
        losses = []
        for row in rows:
            ids = [torch.tensor((vocab.encode(row['text'])+[4]+vocab.encode(candidate))[:c.get('max_length', 256)] or [1], device=device) for candidate in row['candidates']]
            score = model(pad_sequence(ids, batch_first=True)).flatten()
            losses.append(F.cross_entropy(score[None], torch.tensor([row['answer_index']], device=device)))
            prediction.append(int(score.argmax()))
        loss = torch.stack(losses).mean()
        obs = {'correct': sum(p == r['answer_index'] for p, r in zip(prediction, rows)), 'total': len(rows)}
    elif task == 'parsing':
        heads = torch.full_like(x, -100); labels = torch.full_like(x, -100)
        for i, row in enumerate(rows):
            heads[i, :len(row['heads'])] = torch.tensor(row['heads'], device=device)
            labels[i, :len(row['labels'])] = torch.tensor(row['labels'], device=device)
        arc, relation = model(x, heads if training else None)
        loss = F.cross_entropy(arc.transpose(1, 2), heads, ignore_index=-100)+F.cross_entropy(relation.transpose(1, 2), labels, ignore_index=-100)
        uas, las, total = 0, 0, 0
        for i, row in enumerate(rows):
            n = len(row['heads'])
            predicted_heads = arc[i, :n].argmax(-1).tolist() if training else dependency_tree(arc[i, :n, :n+1].detach().cpu().numpy())
            fixed = x.new_zeros(1, x.shape[1]); fixed[0, :n] = torch.tensor(predicted_heads, device=device)
            _, fixed_relation = model(x[i:i+1], fixed)
            rel = fixed_relation[0, :n].argmax(-1).tolist()
            prediction.append({'heads': predicted_heads, 'labels': rel})
            uas += sum(a == b for a, b in zip(predicted_heads, row['heads']))
            las += sum(a == b and c1 == d for a, b, c1, d in zip(predicted_heads, row['heads'], rel, row['labels']))
            total += n
        obs = {'uas_correct': uas, 'correct': las, 'total': total}
    elif task == 'boundary':
        logits = model(x)
        y = batch['y'].float()
        loss = F.binary_cross_entropy_with_logits(logits, y)
        p = logits.sigmoid() > c.get('threshold', .5)
        obs = {'set': [int((p & y.bool()).sum()), int((p & ~y.bool()).sum()), int((~p & y.bool()).sum())]}
        prediction = p.cpu().tolist()
    else:
        raise ValueError(task)
    return loss, prediction, obs
