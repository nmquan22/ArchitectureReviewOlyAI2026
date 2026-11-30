"""Explicit dataset adapters. Downloads happen only with the chosen download command."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image


def write(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows)+'\n')


def digits(output):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    data = load_digits(); out = Path(output).resolve(); (out/'images').mkdir(parents=True, exist_ok=True)
    indices = np.arange(len(data.target))
    training, valid = train_test_split(indices, test_size=.2, random_state=42, stratify=data.target)
    for split, ids in [('train', training), ('valid', valid)]:
        rows = []
        for i in ids:
            path = out/f'images/{i}.png'
            Image.fromarray((data.images[i]/16*255).astype('uint8')).convert('RGB').save(path)
            rows.append({'id': f'digits-{i}', 'x': str(path), 'y': int(data.target[i])})
        write(out/f'{split}.jsonl', rows)


def imagefolder(root, output):
    root, out = Path(root).resolve(), Path(output)
    names = sorted(p.name for p in (root/'train').iterdir() if p.is_dir())
    mapping = {name: i for i, name in enumerate(names)}
    for split in ('train', 'valid', 'test'):
        rows = []
        if not (root/split).exists(): continue
        for image in sorted((root/split).rglob('*')):
            if image.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.bmp', '.ppm'): continue
            row = {'id': str(image.relative_to(root)), 'x': str(image)}
            if split != 'test':
                row['y'] = mapping[image.parent.name]
            rows.append(row)
        write(out/f'{split}.jsonl', rows)
    (out/'classes.json').write_text(json.dumps(mapping, indent=2))


def flow(root, output, kind, split_file=None, valid_scenes=None):
    root = Path(root).resolve(); out = Path(output); training, validation = [], []
    if kind == 'chairs':
        if not split_file: raise ValueError('FlyingChairs requires the OFFICIAL split file (1=train, 2=validation)')
        split = np.loadtxt(split_file, dtype=int).reshape(-1)
        first = sorted(root.rglob('*_img1.ppm'))
        if len(first) != len(split): raise ValueError('Image count and official split length differ')
        for image, fold in zip(first, split):
            stem = str(image)[:-9]
            row = {'id': image.stem[:-5], 'x': [str(image), stem+'_img2.ppm'], 'y': stem+'_flow.flo'}
            (training if fold == 1 else validation).append(row)
    else:
        if not valid_scenes: raise ValueError('Sintel validation scenes must be specified explicitly')
        held_out = set(valid_scenes.split(','))
        for scene in sorted((root/'training/clean').iterdir()):
            for first in sorted(scene.glob('*.png')):
                frame = int(first.stem.split('_')[-1]); second = scene/f'frame_{frame+1:04}.png'
                target = root/'training/flow'/scene.name/(first.stem+'.flo')
                if not second.exists() or not target.exists(): continue
                row = {'id': scene.name+'/'+first.stem, 'group': scene.name, 'x': [str(first), str(second)], 'y': str(target)}
                (validation if scene.name in held_out else training).append(row)
    if not training or not validation: raise ValueError('Empty training/validation split')
    write(out/'train.jsonl', training); write(out/'valid.jsonl', validation)


def conll(train_file, valid_file, output):
    def read(path):
        documents, words, labels = [], [], []
        for line in Path(path).read_text().splitlines()+['']:
            if not line.strip():
                if words: documents.append((words, labels)); words, labels = [], []
            elif not line.startswith('-DOCSTART-'):
                fields = line.split(); words.append(fields[0]); labels.append(fields[-1])
        return documents
    training, validation = read(train_file), read(valid_file)
    tags = sorted({tag for _, labels in training for tag in labels})
    for split, docs in [('train', training), ('valid', validation)]:
        write(Path(output)/f'{split}.jsonl', [{'id': f'{split}-{i}', 'text': ' '.join(words), 'tags': [tags.index(t) for t in labels]} for i, (words, labels) in enumerate(docs)])
    (Path(output)/'tags.json').write_text(json.dumps(tags))


def coco(images, annotations, output, instances=False):
    data = json.loads(Path(annotations).read_text()); root = Path(images).resolve(); out = Path(output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    categories = {k: i+1 for i, k in enumerate(sorted(c['id'] for c in data['categories']))}
    by_image = {}
    for a in data['annotations']:
        if a.get('iscrowd', 0): continue
        by_image.setdefault(a['image_id'], []).append(a)
    if instances:
        from pycocotools.coco import COCO
        api = COCO(annotations)
        (out.parent/'masks').mkdir(exist_ok=True)
    rows = []
    for image in data['images']:
        boxes, labels, masks = [], [], []
        for a in by_image.get(image['id'], []):
            x, y, w, h = a['bbox']
            if w <= 0 or h <= 0: continue
            boxes.append([x, y, x+w, y+h]); labels.append(categories[a['category_id']])
            if instances: masks.append(api.annToMask(a))
        row = {'id': str(image['id']), 'x': str(root/image['file_name']), 'boxes': boxes, 'labels': labels}
        if instances:
            path = out.parent/'masks'/f'{image["id"]}.npy'
            np.save(path, np.stack(masks) if masks else np.zeros((0, image['height'], image['width']), 'uint8'))
            row['masks'] = str(path)
        rows.append(row)
    write(out, rows)


def hf_text(dataset, subset, output, text, text2, label):
    from datasets import load_dataset
    data = load_dataset(dataset, subset)
    for split in ('train', 'validation', 'test'):
        if split not in data: continue
        rows = []
        for i, sample in enumerate(data[split]):
            row = {'id': f'{split}-{i}', 'text': sample[text]}
            if text2: row['text2'] = sample[text2]
            if label in sample and sample[label] != -1: row['y'] = sample[label]
            rows.append(row)
        write(Path(output)/f'{"valid" if split == "validation" else split}.jsonl', rows)


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('digits'); q.add_argument('--output', required=True)
    q = sub.add_parser('imagefolder'); q.add_argument('--root', required=True); q.add_argument('--output', required=True)
    q = sub.add_parser('flow')
    for key in ('root', 'output'): q.add_argument('--'+key, required=True)
    q.add_argument('--kind', choices=['chairs', 'sintel'], required=True); q.add_argument('--split-file'); q.add_argument('--valid-scenes')
    q = sub.add_parser('conll')
    for key in ('train', 'valid', 'output'): q.add_argument('--'+key, required=True)
    q = sub.add_parser('coco')
    for key in ('images', 'annotations', 'output'): q.add_argument('--'+key, required=True)
    q.add_argument('--instances', action='store_true')
    q = sub.add_parser('hf-text')
    for key in ('dataset', 'output', 'text'): q.add_argument('--'+key, required=True)
    q.add_argument('--subset'); q.add_argument('--text2'); q.add_argument('--label', default='label')
    a = p.parse_args()
    if a.command == 'digits': digits(a.output)
    elif a.command == 'imagefolder': imagefolder(a.root, a.output)
    elif a.command == 'flow': flow(a.root, a.output, a.kind, a.split_file, a.valid_scenes)
    elif a.command == 'conll': conll(a.train, a.valid, a.output)
    elif a.command == 'coco': coco(a.images, a.annotations, a.output, a.instances)
    else: hf_text(a.dataset, a.subset, a.output, a.text, a.text2, a.label)


if __name__ == '__main__': main()
