"""Reproducible five-arm comparison. Inference runs independently per arm."""
import argparse
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import common as c
import edge_residual as er
from e6.gain import BASE, RES, STUDENT, ROOT, load_models, refine


def predictor(name, head):
    folder = ROOT/name
    config = c.read_json(folder/'config.json')
    assert config['head'] == c.sha(head) and config['point'] == c.sha(RES)
    return joblib.load(folder/'gain.joblib')


def totals(counts):
    values = c.scores(counts)
    inter, union, _, _ = np.split(counts[5:], 4)
    values['wall_iou'] = float(inter[3]/union[3]) if union[3] else None
    values['net'] = values['fixed'] - values['damaged']
    changed = values['changed_valid']
    values['correction_precision'] = values['fixed'] / changed if changed else None
    return values


@torch.no_grad()
def predict(img, net, point, method, tree):
    x = c.tensor(img[None])
    if method == 'G1':
        logits = c.up(net(x)[1], img.shape[:2])
        return logits.argmax(1)[0].byte().cpu().numpy(), None, None
    data = er.extract(net, x, False)
    z, mask = refine(data, point, tree)
    pred = z.argmax(1)[0].byte().cpu().numpy()
    er.sync()
    end = time.perf_counter()
    # The pre-refinement output and mask are used for accounting only.
    raw = data[0].argmax(1)[0].byte().cpu().numpy()
    return pred, (raw, mask[0].cpu().numpy()), end


def evaluate(split, n, out):
    c.init()
    base, point = load_models(BASE)
    kl, _ = load_models(STUDENT)
    trees = {'G3': predictor('G3', BASE), 'G5': predictor('G5', STUDENT)}
    assert c.read_json(ROOT/'G3/config.json')['images'] == c.read_json(ROOT/'G5/config.json')['images']
    rows = er.files(split, n, 42)
    methods = ['G1','G2','G3','G4','G5']
    counts = {m: [] for m in methods}
    records = []
    out.mkdir(parents=True, exist_ok=False)
    five = {r['image'] for r in c.read_json('e6/frozen_five.json')['entries']}
    for i in range(-3, len(rows)):
        pair = rows[max(i, 0)]
        image = pair[0].stem
        img, y = c.read(pair)
        fixed = c.bs.fixed_masks(y, 3, 19)
        inner = cv2.erode((y == 3).astype(np.uint8), np.ones((9,9), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        j = i % len(methods)
        refs = {}
        for name in methods[j:] + methods[:j]:
            net = kl if name in ('G4','G5') else base
            er.sync()
            start = time.perf_counter()
            pred, audit, end = predict(img, net, point, name, trees.get(name))
            ms = 1000*((end or time.perf_counter()) - start)
            if i < 0:
                continue
            raw, mask = audit if audit is not None else (pred, np.zeros_like(y, dtype=bool))
            assert np.array_equal(raw[~mask], pred[~mask])
            assert np.array_equal(refs.setdefault(net, raw), raw)
            if name in ('G2','G4'):
                assert mask.sum() == 2048
            assert mask.sum() <= 2048
            arr = c.bs.stats(raw, pred, y, mask, 19, 3, fixed)
            assert arr[3] - arr[4] == int((pred == y).sum()) - int((raw == y).sum())
            counts[name].append(arr.tolist())
            records.append(dict(image=image, method=name, ms=ms,
                five=image.removesuffix('_leftImg8bit') in five,
                inner=int(inner.sum()), inner_error=int((inner & (pred != 3)).sum()),
                **totals(arr)))
        if i >= 0 and (i+1) % 10 == 0:
            print('Evaluated', i+1, flush=True)
    summary = []
    for name in methods:
        subset = [r for r in records if r['method'] == name]
        area = sum(r['inner'] for r in subset)
        errors = sum(r['inner_error'] for r in subset)
        times = [r['ms'] for r in subset]
        entry = dict(method=name, n=len(rows), **totals(np.sum(counts[name], axis=0)),
                     inner_error_rate=errors/area if area else None,
                     avg_k=float(np.mean([r['selected'] for r in subset])),
                     skipped=sum(r['selected'] == 0 for r in subset) if name != 'G1' else None,
                     median_ms=float(np.median(times)), p90_ms=float(np.percentile(times, 90)))
        summary.append(entry)
        print(name, entry['mIoU'], entry['boundary_mIoU'], entry['net'])
    c.save_csv(out/'summary.csv', summary)
    c.save_csv(out/'per_image.csv', records)
    c.save_json(out/'counts.json', counts)
    c.save_json(out/'manifest.json', dict(split=split, images=[p.stem for p,_ in rows],
        hashes={str(p): c.sha(p) for p in [BASE, STUDENT, RES, ROOT/'G3/gain.joblib', ROOT/'G5/gain.joblib']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['edge_dev', 'val'], default='edge_dev')
    parser.add_argument('--n', type=int, default=30, help='0 = entire split')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        evaluate(args.split, args.n, args.out)
