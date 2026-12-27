"""E6-A2: learn the expected benefit of E2 before running its point head."""
import argparse
import random
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import common as c
import edge_residual as er
from e6.distill import BASE, RES, L_SHA

ROOT = Path('runs/e6_gain_kl')
STUDENT = ROOT/'student/epoch4.pt'
FEATURES = ['uncertainty', 'boundary', 'distance', 'disagreement', 'entropy',
            'p1', 'p2', 'class1', 'class2']


def load_models(head_path):
    cfg = c.read_json(RES.parent/'config.json')
    assert cfg['pid_hash'] == c.sha(c.PID) and cfg['edge_hash'] == c.sha(BASE)
    if head_path == STUDENT:
        meta = c.read_json(head_path.parent/'config.json')
        assert meta['teacher_sha'] == L_SHA and meta['student_sha'] == c.sha(c.PID)
        assert meta['epochs'] == 4 and not meta['smoke']
    net = c.pidnet()
    net.final_layer.load_state_dict(torch.load(head_path, map_location='cpu', weights_only=True))
    point = er.make_head('E2')
    point.load_state_dict(torch.load(RES, map_location='cpu', weights_only=True)['E2'])
    return net.eval().requires_grad_(False), point.eval().requires_grad_(False)


def fit_rows():
    used = set(c.read_json(RES.parent/'config.json')['images'])
    def sequence(name):
        return tuple(name.split('_')[:2])
    excluded = {sequence(name) for name in used}
    rows = [pair for pair in c.pairs('edge_train') if sequence(pair[0].stem) not in excluded]
    selected = random.Random(42).sample(rows, 500)
    assert not set(selected).intersection(c.pairs('edge_dev') + c.pairs('val'))
    return selected


def candidates(data):
    # The same original E2 sampler is used at fit and test time.
    pack = er.select(data, 'E2', SimpleNamespace(k=8192))
    z, _, boundary, _ = data
    assert z.shape[0] == 1 and pack[0].numel() == 8192
    ids = pack[0][0].cpu().numpy()
    probs = pack[2][0].softmax(-1)
    top, classes = probs.topk(2, dim=1)
    h, w = z.shape[-2:]
    uncertainty = np.zeros((h, w), dtype=np.float32)
    uncertainty.flat[ids] = (1 - (top[:, 0] - top[:, 1])).cpu().numpy()
    b = c.up(boundary, (h,w))[0,0].sigmoid().cpu().numpy()
    pred = z[0].argmax(0).byte().cpu().numpy()
    basic = c.bs.features(pred, uncertainty, b, ids)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(1)
    x = np.column_stack((basic, entropy.cpu().numpy(), top.cpu().numpy(),
                         classes.cpu().numpy())).astype(np.float32)
    return pack, x


def positive_indices(gain):
    positive = np.flatnonzero(gain > 0)
    return positive[np.argsort(-gain[positive], kind='stable')[:2048]]


@torch.no_grad()
def refine(data, point, predictor=None):
    if predictor is None:
        pack = er.select(data, 'E2', SimpleNamespace(k=2048))
    else:
        pack, x = candidates(data)
        chosen = positive_indices(predictor.predict(x))
        if not len(chosen):
            return data[0], torch.zeros_like(data[0][:,0], dtype=torch.bool)
        idx = torch.as_tensor(chosen, device=c.DEVICE)
        pack = tuple(t.index_select(1, idx) for t in pack)
    values = er.correct(point, pack, data[0].shape[-2:], 0.5)
    return er.writeback(data[0], pack[0], values)


@torch.no_grad()
def samples(net, point, pair):
    img, gt = c.read(pair)
    data = er.extract(net, c.tensor(img[None]), False)
    pack, x = candidates(data)
    ids = pack[0][0].cpu().numpy()
    old = pack[2][0].argmax(1).cpu().numpy()
    new = er.correct(point, pack, gt.shape, 0.5)[0].argmax(1).cpu().numpy()
    y = gt.ravel()[ids]
    gain = (new == y).astype(np.int8) - (old == y).astype(np.int8)
    return x[y != 255], gain[y != 255]


def fit(branch):
    c.init()
    path = BASE if branch == 'G3' else STUDENT
    net, point = load_models(path)
    out = ROOT/branch
    out.mkdir(exist_ok=False)
    rows = fit_rows()
    c.save_json(out/'config.json', dict(images=[p.stem for p, _ in rows],
        head=c.sha(path), point=c.sha(RES), branch=branch, seed=42,
        candidate_k=8192, budget=2048, alpha=0.5, threshold=0, features=FEATURES))
    records = []
    for i, pair in enumerate(rows, 1):
        records.append(samples(net, point, pair))
        if i % 50 == 0:
            print(branch, i, flush=True)
    x = np.concatenate([r[0] for r in records])
    y = np.concatenate([r[1] for r in records])
    del records
    counts = np.bincount(y+1, minlength=3).tolist()
    print('negative zero positive', counts, flush=True)
    assert min(counts) > 0 and np.isfinite(x).all()
    tree = HistGradientBoostingRegressor(loss='squared_error', max_iter=60,
        max_leaf_nodes=15, learning_rate=.08, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=False, random_state=42,
        categorical_features=[7, 8])
    with threadpool_limits(limits=4):
        tree.fit(x, y)
        joblib.dump(tree, out/'gain.tmp')
        restored = joblib.load(out/'gain.tmp')
        assert np.array_equal(tree.predict(x[:8192]), restored.predict(x[:8192]))
    (out/'gain.tmp').rename(out/'gain.joblib')
    c.save_json(out/'labels.json', dict(negative=counts[0], zero=counts[1], positive=counts[2]))
    print('DONE', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('branch', choices=['G3', 'G5'])
    fit(parser.parse_args().branch)
