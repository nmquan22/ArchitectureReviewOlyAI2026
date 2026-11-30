"""Contract/invariant tests on generated fixtures. These are NOT dataset benchmarks."""
import itertools
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image

from olympic.data import Vocabulary, check_split
from olympic.engine import train, detection_ap
from olympic.inference import predict
from olympic.tasks import make_model
from olympic.vision import warp, correlation, PointNet
from olympic.nlp import CRF, TextEncoder
from olympic.algorithms import integrated_gradients, pgd, dependency_tree, pcgrad, LoRALinear, track_frames, decode_assignment

torch.set_num_threads(2)


def test_crf_matches_exhaustive_partition():
    torch.manual_seed(7)
    crf = CRF(2)
    with torch.no_grad():
        crf.transition.copy_(torch.randn(2, 2))
    emission = torch.randn(1, 3, 2, requires_grad=True)
    tags = torch.tensor([[1, 0, 1]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    def score(path):
        return crf.start[path[0]]+crf.end[path[-1]]+sum(emission[0, i, p] for i, p in enumerate(path))+sum(crf.transition[a, b] for a, b in zip(path, path[1:]))
    paths = list(itertools.product(range(2), repeat=3))
    scores = torch.stack([score(p) for p in paths])
    expected = scores.logsumexp(0)-score(tags[0].tolist())
    torch.testing.assert_close(crf(emission, tags, mask), expected)
    assert crf.decode(emission, mask)[0] == list(paths[int(scores.argmax())])
    crf(emission, tags, mask).backward()
    assert emission.grad.isfinite().all()


def test_flow_warp_direction_and_correlation():
    image = torch.arange(20.).reshape(1, 1, 4, 5)
    flow = torch.zeros(1, 2, 4, 5); flow[:, 0] = 1
    torch.testing.assert_close(warp(image, flow)[..., :-1], image[..., 1:])
    torch.testing.assert_close(warp(image, flow*0), image)
    x = torch.randn(1, 8, 4, 5)
    cost = correlation(x, x, 1)
    torch.testing.assert_close(cost[:, 4], torch.ones(1, 4, 5))


def test_padding_and_point_order_invariance():
    encoder = TextEncoder(20, 8).eval()
    ids = torch.tensor([[5, 6, 7]])
    torch.testing.assert_close(encoder(ids), encoder(torch.tensor([[5, 6, 7, 0, 0]]))[:, :3])
    model = PointNet(3, 8).eval(); points = torch.randn(2, 16, 3)
    torch.testing.assert_close(model(points), model(points[:, torch.randperm(16)]))


def test_attack_bounds_and_ig_completeness():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 2)).eval()
    image = torch.rand(2, 3, 2, 2); labels = torch.tensor([0, 1])
    attack = pgd(model, image, labels, epsilon=.05, steps=3, step_size=.03)
    assert (attack-image).abs().max() <= .050001
    assert attack.min() >= 0 and attack.max() <= 1
    attribution = integrated_gradients(model, image, labels, steps=8)
    delta = (model(image)-model(torch.zeros_like(image))).gather(1, labels[:, None]).flatten()
    torch.testing.assert_close(attribution.flatten(1).sum(1), delta)


def test_structured_constraints_and_lora():
    scores = torch.tensor([[[5.,4.,-5.],[4.,0.,-5.]]])
    assert decode_assignment(scores,'hungarian').tolist() == [[1,0]]
    scores[:,:,-1] = 10.
    assert decode_assignment(scores,'hungarian').tolist() == [[-1,-1]]
    scores = np.array([[0, -100, 8], [1, 8, -100]], float)
    heads = dependency_tree(scores)
    assert sum(h == 0 for h in heads) == 1
    assert not (heads[0] == 2 and heads[1] == 1)
    gradient = pcgrad([torch.tensor([1., 0.]), torch.tensor([-1., 1.])])
    assert gradient.dot(torch.tensor([1., 0.])) >= 0
    assert gradient.dot(torch.tensor([-1., 1.])) >= 0
    base = torch.nn.Linear(4, 3); adapted = LoRALinear(base, 2)
    x = torch.randn(2, 4)
    torch.testing.assert_close(base(x), adapted(x))
    adapted(x).sum().backward()
    assert adapted.b.grad.abs().sum() > 0 and adapted.a.grad.abs().sum() == 0


def test_detection_duplicate_penalty_and_empty_gt():
    target = [{'boxes': torch.tensor([[0., 0., 10., 10.]]), 'labels': torch.tensor([1])}]
    good = [{'boxes': torch.tensor([[0., 0., 10., 10.]]), 'scores': torch.tensor([.9]), 'labels': torch.tensor([1])}]
    assert detection_ap(good, target, 1)['ap50'] == pytest.approx(1.)
    wrong_first = [{'boxes': torch.tensor([[20., 20., 30., 30.], [0., 0., 10., 10.]]), 'scores': torch.tensor([.95, .9]), 'labels': torch.tensor([1, 1])}]
    assert detection_ap(wrong_first, target, 1)['ap50'] < 1


def test_tracking_identity_and_split_guard():
    frames = [{'id': str(i), 'frame': i, 'boxes': [[i, 0, i+10, 10]]} for i in range(3)]
    assert [r['track_ids'] for r in track_frames(frames)] == [[0], [0], [0]]
    with pytest.raises(ValueError, match='groups overlap'):
        check_split([{'id': 'a', 'group': 'patient1'}], [{'id': 'b', 'group': 'patient1'}])


TASKS = ['classification', 'multilabel', 'regression', 'ood', 'fewshot', 'segmentation',
         'change', 'restoration', 'depth', 'stereo', 'counting', 'flow', 'keypoint', 'ocr',
         'matching', 'ssl', 'diffusion', 'points', 'video', 'video_mask', 'robot',
         'text', 'text_regression', 'tagging', 'editing', 'span', 'relation', 'coref',
         'qa', 'retrieval', 'seq2seq', 'candidate', 'parsing', 'boundary', 'detection', 'instance', 'decoder_repair', 'image_seq2seq', 'saliency']


def prepare_fixture(root, task):
    rng = np.random.default_rng(42)
    Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(root/'image.png')
    np.save(root/'pair.npy', rng.random((2, 3, 16, 16)).astype('float32'))
    np.save(root/'mask.npy', np.zeros((16, 16), 'int64'))
    np.save(root/'flow.npy', np.zeros((2, 16, 16), 'float32'))
    np.save(root/'depth.npy', np.ones((16, 16), 'float32'))
    np.save(root/'video_mask.npy', np.zeros((2, 16, 16), 'int64'))
    np.save(root/'points.npy', rng.random((16, 3)).astype('float32'))
    np.save(root/'features.npy', rng.random((2, 4, 8)).astype('float32'))
    np.save(root/'latent.npy', rng.random(8).astype('float32'))
    instance = np.zeros((16, 16), 'int64'); instance[3:12, 3:12] = 1
    np.save(root/'instance.npy', instance)
    c = dict(task=task, classes=2, width=8, batch_size=4, epochs=1, layers=1,
             max_length=32, max_new_tokens=4, image_size=32, max_disp=4, feature_dim=8,
             input='image', lr=.001, keypoints=2, iterations=2, noise_steps=4,
             cpu_threads=2, seed=42, patience=2, device='cpu')
    row = {'x': 'image.png', 'y': 0}
    if task == 'multilabel': row['y'] = [1., 0.]
    if task == 'regression': row['y'] = [.2, .7]
    if task in ('segmentation', 'counting'): row['y'] = 'mask.npy'
    if task in ('depth', 'stereo'): row['y'] = 'depth.npy'
    if task in ('change', 'flow', 'stereo'):
        row['x'] = ['image.png', 'image.png']; c['paired'] = True
        if task == 'flow': row['y'] = 'flow.npy'
        if task == 'change': row['y'] = 'mask.npy'
    if task == 'restoration': row['y'] = 'image.png'
    if task == 'keypoint': row['points'] = [[.5, .5, 1], [.25, .75, 0]]
    if task == 'ocr': row['transcript'] = 'ab'; c['unit'] = 'char'
    if task == 'image_seq2seq': row['transcript'] = 'ab'; c['unit'] = 'char'
    if task == 'saliency':
        saliency = np.zeros((16, 16), 'float32'); saliency[8, 8] = 1
        np.save(root/'saliency.npy', saliency); row['y'] = 'saliency.npy'
    if task == 'matching': row = {'x': 'features.npy', 'y': [0, 1, 2, -1]}; c['input'] = 'tensor'
    if task in ('points', 'video', 'video_mask'):
        row['x'] = 'points.npy' if task == 'points' else 'pair.npy'; c['input'] = 'tensor'
        if task == 'video_mask': row.update(y='video_mask.npy', first_mask='mask.npy')
    if task == 'robot':
        c['classes'] = 6
        grid = np.zeros((8, 8, 2), int); grid[..., 0] = 1
        row = dict(grid=grid.tolist(), mission='go red ball', robot_id=0, direction=0, carrying=None, y=2)
    if task in ('text', 'text_regression', 'tagging', 'editing', 'span', 'relation', 'coref', 'qa', 'retrieval', 'seq2seq', 'candidate', 'parsing'):
        row = {'text': 'red blue green', 'y': 0}
        if task == 'text_regression': row['y'] = [.2, .7]
        if task in ('tagging', 'editing'):
            row['tags'] = [0, 1, 0]; c['crf'] = task == 'tagging'
            if task == 'tagging': c['tag_names'] = ['O', 'B-X']
            else: c['edit_names'] = ['KEEP', 'DELETE']
        if task == 'span': row['spans'] = [[0, 0, 0]]
        if task in ('relation', 'coref'):
            row.update(entities=[[0, 0], [1, 1]], relations=[[0, 1, 0]], clusters=[0, 0])
        if task == 'qa': row.update(question='which color', answer=[0, 0])
        if task == 'retrieval': row.update(positive='blue green', positive_id='d0')
        if task == 'seq2seq': row['target_text'] = 'green blue'
        if task == 'candidate': row.update(candidates=['red', 'blue'], answer_index=0)
        if task == 'parsing': row.update(heads=[2, 0, 2], labels=[0, 1, 0])
    if task == 'boundary': row = {'sentences': ['red blue', 'green red'], 'y': [1.]}
    if task in ('detection', 'instance'):
        row = dict(x='image.png', boxes=[[3., 3., 12., 12.]], labels=[1])
        if task == 'instance': row['masks'] = 'instance.npy'
    if task == 'decoder_repair':
        c.update(input='tensor', latent_dim=8, image_size=16, l2_sp=.001)
        row = dict(x='latent.npy', y='image.png')
    training = [dict(row, id=f'train-{i}', **({'y': i//2} if task == 'fewshot' else {})) for i in range(4)]
    validation = [dict(row, id=f'valid-{i}', **({'y': i//2} if task == 'fewshot' else {})) for i in range(4)]
    for filename, rows in [('train.jsonl', training), ('valid.jsonl', validation)]:
        (root/filename).write_text('\n'.join(json.dumps(r) for r in rows))
    label_keys = {'y', 'points', 'tags', 'spans', 'relations', 'answer', 'answer_index', 'heads', 'labels', 'clusters', 'target_text', 'transcript', 'boxes', 'masks'}
    unlabeled = [{k: v for k, v in row.items() if k not in label_keys} for row in validation]
    (root/'test.jsonl').write_text('\n'.join(json.dumps(r) for r in unlabeled))
    return c


@pytest.mark.parametrize('task', TASKS)
def test_real_data_runner_contract(tmp_path, task):
    c = prepare_fixture(tmp_path, task)
    init = None
    if task == 'decoder_repair':
        init = tmp_path/'corrupted.pt'; torch.save(make_model(c).state_dict(), init)
    history = train(c, tmp_path/'train.jsonl', tmp_path/'valid.jsonl', tmp_path/'out', init=init)
    assert np.isfinite(history[-1]['train']['loss'])
    assert (tmp_path/'out/best.pt').exists()
    result = predict(tmp_path/'out/best.pt', tmp_path/'test.jsonl', tmp_path/'out/test_predictions.json',
                     support=tmp_path/'train.jsonl' if task == 'fewshot' else None)
    assert [r['id'] for r in result] == [f'valid-{i}' for i in range(4)]
    assert (tmp_path/'out/test_predictions.json').exists()


@pytest.mark.parametrize('task,update', [
    ('text', {'variant':'lstm'}), ('text', {'variant':'transformer'}),
    ('ssl', {'variant':'byol'}), ('ssl', {'variant':'vicreg'}),
    ('keypoint', {'variant':'coordinate'}), ('retrieval', {'variant':'late'}),
    ('classification', {'domain_weight':.1,'domains':2}),
    ('classification', {'keep_fraction':.5}),
])
def test_ablation_variants(tmp_path, task, update):
    c = prepare_fixture(tmp_path, task); c.update(update)
    if 'domain_weight' in update:
        path = tmp_path/'train.jsonl'; rows = [json.loads(r) for r in path.read_text().splitlines()]
        for i, row in enumerate(rows): row['domain'] = i % 2
        path.write_text('\n'.join(json.dumps(r) for r in rows))
    train(c, tmp_path/'train.jsonl', tmp_path/'valid.jsonl', tmp_path/'out')
    assert len(predict(tmp_path/'out/best.pt', tmp_path/'test.jsonl', tmp_path/'out/pred.json')) == 4


def test_classical_and_anomaly_projects(tmp_path):
    from olympic.run import tfidf, topics, anomaly, linear_probe
    text_train = [{'id':'t1','text':'red ball red ball','y':0}, {'id':'t2','text':'blue key blue key','y':1}]
    text_valid = [{'id':'v1','text':'red ball','y':0}, {'id':'v2','text':'blue key','y':1}]
    for name, rows in [('tr',text_train), ('va',text_valid), ('te',[{'id':'q','text':'red ball'}])]:
        (tmp_path/f'{name}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    tfidf(tmp_path/'tr.jsonl',tmp_path/'va.jsonl',tmp_path/'te.jsonl',tmp_path/'tfidf')
    config=tmp_path/'topics.json'; config.write_text(json.dumps({'classes':2,'epochs':2}))
    topics(config,tmp_path/'tr.jsonl',tmp_path/'va.jsonl',tmp_path/'te.jsonl',tmp_path/'topics')
    assert len(json.loads((tmp_path/'topics/predictions.json').read_text())) == 1
    image = tmp_path/'normal'; image.mkdir(); c=prepare_fixture(image, 'classification')
    c.update(task='anomaly',bank_size=4,bank_candidates=32,batch_bank_limit=8)
    config=image/'config.json';config.write_text(json.dumps(c))
    rows=[json.loads(r) for r in (image/'valid.jsonl').read_text().splitlines()]
    rows[-1]['y']=1;(image/'valid.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    anomaly(config,image/'train.jsonl',image/'valid.jsonl',image/'out')
    assert (image/'out/bank.pt').exists()
    ssl = tmp_path/'ssl'; ssl.mkdir(); c = prepare_fixture(ssl, 'ssl')
    for split in ('train','valid'):
        path = ssl/f'{split}.jsonl'; rows=[json.loads(r) for r in path.read_text().splitlines()]
        for i,row in enumerate(rows): row['y']=i % 2
        path.write_text('\n'.join(json.dumps(r) for r in rows))
    train(c,ssl/'train.jsonl',ssl/'valid.jsonl',ssl/'out')
    linear_probe(ssl/'out/best.pt',ssl/'train.jsonl',ssl/'valid.jsonl',ssl/'test.jsonl',ssl/'probe')
    assert len(json.loads((ssl/'probe/predictions.json').read_text())) == 4
