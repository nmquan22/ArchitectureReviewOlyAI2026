"""python -m olympic.run --help; no implicit training on validation/test."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .engine import train, loader, move, save_predictions
from .data import records, build_vocab
from .inference import predict, load_checkpoint
from .algorithms import coreset, patch_features, anomaly_scores, track_frames, pgd, integrated_gradients


def anomaly(config, train_path, valid_path, output):
    from sklearn.metrics import roc_auc_score
    from .data import check_split
    c = json.loads(Path(config).read_text()); out = Path(output); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(c.get('cpu_threads', 2))
    torch.manual_seed(c.get('seed', 42))
    train_rows, valid_rows = records(train_path), records(valid_path); check_split(train_rows, valid_rows)
    if any(int(r.get('y', 0)) != 0 for r in train_rows):
        raise ValueError('Anomaly memory bank must contain NORMAL training samples only')
    features = []
    for batch in loader(train_path, c, None):
        f = patch_features(batch['x']).reshape(-1, 6)
        # Bounded sample per batch, before expensive exact coreset selection.
        features.append(f[torch.randperm(len(f))[:c.get('batch_bank_limit', 1024)]])
    pooled = torch.cat(features)
    pooled = pooled[torch.randperm(len(pooled))[:c.get('bank_candidates', 5000)]]
    bank = coreset(pooled, c.get('bank_size', 256))
    torch.save({'bank': bank, 'config': c}, out/'bank.pt')
    predictions, scores, labels = [], [], []
    for batch in loader(valid_path, c, None):
        maps = anomaly_scores(batch['x'], bank)
        score = maps.flatten(1).max(1).values.tolist()
        scores.extend(score); labels.extend(batch['y'].tolist())
        predictions.extend({'id': i, 'prediction': {'score': s, 'map': m.tolist()}} for i, s, m in zip(batch['id'], score, maps))
    metrics = {'image_auroc': float(roc_auc_score(labels, scores))} if len(set(labels)) == 2 else {'image_auroc': None}
    metrics['descriptor'] = 'RGB/local contrast, no pretrained representation; not PatchCore reproduction'
    save_predictions(predictions, out/'validation_predictions.json')
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2)); print(json.dumps(metrics))


def tfidf(train_path, valid_path, test_path, output):
    import pickle
    from sklearn.pipeline import make_pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from .data import check_split
    train_rows, valid_rows = records(train_path), records(valid_path); check_split(train_rows, valid_rows)
    model = make_pipeline(TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=1), LogisticRegression(max_iter=1000))
    text = lambda row: row['text']+' [SEP] '+row.get('text2', '')
    model.fit([text(r) for r in train_rows], [r['y'] for r in train_rows])
    p = model.predict([text(r) for r in valid_rows]); y = [r['y'] for r in valid_rows]
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    with (out/'model.pkl').open('wb') as stream:
        pickle.dump(model, stream)
    metrics = {'accuracy': accuracy_score(y, p), 'macro_f1': f1_score(y, p, average='macro')}
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2)); print(metrics)
    if test_path:
        test = records(test_path); pred = model.predict([text(r) for r in test])
        save_predictions([{'id': str(r['id']), 'prediction': int(k)} for r, k in zip(test, pred)], out/'predictions.json')


def topics(config, train_path, valid_path, test_path, output):
    import pickle
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation
    from .data import check_split
    c = json.loads(Path(config).read_text()); out = Path(output); out.mkdir(parents=True, exist_ok=True)
    tr, va = records(train_path), records(valid_path); check_split(tr, va)
    vectorizer = CountVectorizer(max_features=c.get('max_features', 10000), min_df=1)
    x = vectorizer.fit_transform([r['text'] for r in tr])
    model = LatentDirichletAllocation(n_components=c.get('classes', 5), max_iter=c.get('epochs', 20), random_state=c.get('seed', 42))
    model.fit(x); valid = vectorizer.transform([r['text'] for r in va])
    if valid.sum() == 0: raise ValueError('Validation corpus has no in-vocabulary words')
    names = vectorizer.get_feature_names_out()
    top = [names[row.argsort()[-10:][::-1]].tolist() for row in model.components_]
    with (out/'model.pkl').open('wb') as stream: pickle.dump((vectorizer, model), stream)
    result = {'perplexity': float(model.perplexity(valid)), 'top_words': top}
    (out/'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False))
    if test_path:
        rows = records(test_path); weights = model.transform(vectorizer.transform([r['text'] for r in rows]))
        save_predictions([{'id': str(r['id']), 'prediction': p.tolist()} for r, p in zip(rows, weights)], out/'predictions.json')


def linear_probe(checkpoint, train_path, valid_path, test_path, output):
    import pickle
    from sklearn.linear_model import LogisticRegression
    from .data import check_split
    from .metrics import classification_scores
    model, c, vocab = load_checkpoint(checkpoint)
    if c['task'] != 'ssl': raise ValueError('Linear probe expects an SSL checkpoint')
    check_split(records(train_path), records(valid_path))
    def features(path, labelled=True):
        all_features, labels, ids = [], [], []
        with torch.no_grad():
            for batch in loader(path, c, vocab):
                all_features.append(model.encoder(batch['x']).mean((-2, -1)).numpy())
                if labelled: labels.extend(batch['y'].tolist())
                ids.extend(batch['id'])
        return np.concatenate(all_features), np.asarray(labels), ids
    train_x, train_y, _ = features(train_path); valid_x, valid_y, _ = features(valid_path)
    probe = LogisticRegression(max_iter=1000).fit(train_x, train_y)
    prediction = probe.predict(valid_x)
    # Preserve arbitrary label IDs by evaluating in the union label space.
    labels = sorted(set(train_y.tolist()+valid_y.tolist()))
    scores = classification_scores([labels.index(i) for i in prediction], [labels.index(i) for i in valid_y], len(labels))
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    with (out/'probe.pkl').open('wb') as stream: pickle.dump(probe, stream)
    (out/'metrics.json').write_text(json.dumps(scores, indent=2)); print(scores)
    if test_path:
        test_x, _, ids = features(test_path, False)
        save_predictions([{'id': i, 'prediction': int(p)} for i, p in zip(ids, probe.predict(test_x))], out/'predictions.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    for key in ('config', 'train', 'valid', 'output'): p.add_argument('--'+key, required=True)
    p.add_argument('--resume'); p.add_argument('--init')
    p = sub.add_parser('predict')
    for key in ('checkpoint', 'data', 'output'): p.add_argument('--'+key, required=True)
    p.add_argument('--device', default='cpu'); p.add_argument('--support')
    p = sub.add_parser('anomaly')
    for key in ('config', 'train', 'valid', 'output'): p.add_argument('--'+key, required=True)
    p = sub.add_parser('anomaly-predict')
    for key in ('bank', 'data', 'output'): p.add_argument('--'+key, required=True)
    p = sub.add_parser('track')
    p.add_argument('--data', required=True); p.add_argument('--output', required=True)
    p.add_argument('--iou', type=float, default=.3); p.add_argument('--max-age', type=int, default=2)
    p = sub.add_parser('tfidf')
    for key in ('train', 'valid', 'output'): p.add_argument('--'+key, required=True)
    p.add_argument('--test')
    p = sub.add_parser('topics')
    for key in ('config', 'train', 'valid', 'output'): p.add_argument('--'+key, required=True)
    p.add_argument('--test')
    p = sub.add_parser('linear-probe')
    for key in ('checkpoint', 'train', 'valid', 'output'): p.add_argument('--'+key, required=True)
    p.add_argument('--test')
    for command in ('attack', 'explain'):
        p = sub.add_parser(command)
        for key in ('checkpoint', 'data', 'output'): p.add_argument('--'+key, required=True)
        p.add_argument('--steps', type=int, default=20)
        if command == 'attack':
            p.add_argument('--epsilon', type=float, default=8/255); p.add_argument('--protected')
    args = parser.parse_args()
    if args.command == 'train':
        train(args.config, args.train, args.valid, args.output, args.resume, args.init)
    elif args.command == 'predict':
        predict(args.checkpoint, args.data, args.output, args.device, args.support)
    elif args.command == 'anomaly':
        anomaly(args.config, args.train, args.valid, args.output)
    elif args.command == 'anomaly-predict':
        saved = torch.load(args.bank, map_location='cpu', weights_only=True)
        rows = []
        for batch in loader(args.data, saved['config'], None):
            maps = anomaly_scores(batch['x'], saved['bank']); scores = maps.flatten(1).max(1).values
            rows.extend({'id': i, 'prediction': {'score': float(s), 'map': m.tolist()}} for i, s, m in zip(batch['id'], scores, maps))
        save_predictions(rows, args.output)
    elif args.command == 'track':
        groups = {}
        for row in records(args.data): groups.setdefault(row.get('video', 'single'), []).append(row)
        rows = []
        for video, group in groups.items():
            rows.extend(dict(row, video=video) for row in track_frames(group, args.iou, args.max_age))
        save_predictions(rows, args.output)
    elif args.command == 'tfidf':
        tfidf(args.train, args.valid, args.test, args.output)
    elif args.command == 'topics':
        topics(args.config, args.train, args.valid, args.test, args.output)
    elif args.command == 'linear-probe':
        linear_probe(args.checkpoint, args.train, args.valid, args.test, args.output)
    else:
        model, c, vocab = load_checkpoint(args.checkpoint)
        if c['task'] not in ('classification', 'ood'):
            raise ValueError('Image attack/explanation runner expects an image classifier checkpoint')
        protected = load_checkpoint(args.protected)[0] if args.command == 'attack' and args.protected else None
        rows, successful, total, norms = [], 0, 0, []
        for batch in loader(args.data, c, vocab):
            x = batch['x']; labels = batch['y'].long()
            if args.command == 'attack':
                result = pgd(model, x, labels, args.epsilon, args.steps, args.epsilon/4, protected)
                success = model(result).argmax(-1).ne(labels)
                clean_correct = model(x).argmax(-1).eq(labels)
                if protected is not None: success &= protected(result).argmax(-1).eq(labels)
                successful += int((success & clean_correct).sum()); total += int(clean_correct.sum())
                norms.extend((result-x).abs().flatten(1).max(1).values.tolist())
                result = result-x
            else:
                result = integrated_gradients(model, x, labels, steps=args.steps)
            rows.extend({'id': i, 'prediction': z.tolist()} for i, z in zip(batch['id'], result))
        save_predictions(rows, args.output, dense=True)
        if args.command == 'attack':
            print(json.dumps({'success_on_initially_correct': successful/max(total, 1), 'clean_correct': total,
                              'max_linf': max(norms, default=0.), 'epsilon': args.epsilon}))


if __name__ == '__main__':
    main()
