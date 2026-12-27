"""Train boundary-guided gain predictors on a shared set of E2 corrections."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import numpy as np
import torch
import joblib
from threadpoolctl import threadpool_limits
import common as c
import edge_residual as er
from e6 import gain
from e6.evaluate import predictor, totals
from post.evaluate import metrics

OUT = Path('runs/boundary_gain42')
ARGS = SimpleNamespace(k=8192, lam=1., alpha=.5, lr=.0003, batch=2, epochs=4, seed=42)


def guided(data, k=8192):
    # E4 uses the boundary score, but returns exactly the 53 E2 input features.
    return er.select(data, 'E4', SimpleNamespace(k=k, lam=1.))


def candidates(data):
    pack = guided(data)
    z, _, boundary, _ = data
    ids = pack[0][0].cpu().numpy()
    probs = pack[2][0].softmax(-1)
    top, classes = probs.topk(2, dim=1)
    h, w = z.shape[-2:]
    uncertainty = np.zeros((h,w), np.float32)
    uncertainty.flat[ids] = (1 - (top[:,0] - top[:,1])).cpu().numpy()
    b = c.up(boundary, (h,w))[0,0].sigmoid().cpu().numpy()
    pred = z[0].argmax(0).byte().cpu().numpy()
    basic = c.bs.features(pred, uncertainty, b, ids)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(1)
    x = np.column_stack((basic, entropy.cpu().numpy(), top.cpu().numpy(),
                         classes.cpu().numpy())).astype(np.float32)
    return pack, x


@torch.no_grad()
def sample(net, point, pair):
    image, gt = c.read(pair)
    data = er.extract(net, c.tensor(image[None]), False)
    pack, features = candidates(data)
    ids = pack[0][0].cpu().numpy()
    old = pack[2][0].argmax(1).cpu().numpy()
    new = er.correct(point, pack, gt.shape, .5)[0].argmax(1).cpu().numpy()
    y = gt.ravel()[ids]
    valid = y != 255
    edge = c.bs.fixed_masks(gt, 3, 19)[2].ravel()[ids]
    target = (new == y).astype(np.int8) - (old == y).astype(np.int8)
    return features[valid], target[valid], edge[valid]


def fit(net, point, names, checkpoint):
    rows = gain.fit_rows()
    images = [p.stem for p, _ in rows]
    cfg = c.read_json(gain.ROOT/'G3/config.json')
    assert images == cfg['images'] and len(set(images)) == 500
    assert cfg['point'] == c.sha(gain.RES) and cfg['head'] == c.sha(gain.BASE)
    records = []
    for i, pair in enumerate(rows, 1):
        records.append(sample(net, point, pair))
        if i % 50 == 0:
            print('collect', names, i, flush=True)
    x, y, edge = [np.concatenate(col) for col in zip(*records)]
    del records
    assert np.isfinite(x).all() and set(np.unique(y)) == {-1,0,1}
    for name in names:
        folder = OUT/name
        folder.mkdir()
        weight = 1 if name == 'A' else 3
        target = y * np.where(edge, weight, 1)
        tree = gain.HistGradientBoostingRegressor(loss='squared_error', max_iter=60,
            max_leaf_nodes=15, learning_rate=.08, min_samples_leaf=40,
            l2_regularization=1., early_stopping=False, random_state=42,
            categorical_features=[7, 8])
        tree.fit(x, target)
        file = folder/'gain.joblib'
        joblib.dump(tree, file)
        assert np.array_equal(tree.predict(x[:8192]), joblib.load(file).predict(x[:8192]))
        c.save_json(folder/'config.json', dict(cfg, branch=name, point=c.sha(checkpoint),
            candidate='U*(1+B)', edge_weight=weight, edge_radius=3, gain_hash=c.sha(file),
            valid=len(y), edge=int(edge.sum()), labels=np.bincount(y+1).tolist()))
        print('fitted', name, len(y), int(edge.sum()), flush=True)


def train_c(net):
    cfg = c.read_json(gain.RES.parent/'config.json')
    rows = er.files('edge_train', 100, 42)
    assert [p.stem for p,_ in rows] == cfg['images']
    assert all(cfg[k] == v for k,v in vars(ARGS).items() if k != 'k') and cfg['k']==2048
    folder = OUT/'mlp'
    folder.mkdir()
    c.save_json(folder/'config.json', dict(cfg, models=['E2'], selection='U*(1+B)',out=str(folder)))
    torch.manual_seed(42)
    head = er.make_head('E2')
    # Keep the original training loop and optimizer. Change only the point sampler.
    original = er.select
    er.select = lambda data, name, a: original(data, 'E4', a)
    try:
        er.train(net, {'E2':head}, rows, SimpleNamespace(**dict(vars(ARGS),k=2048,out=folder)))
    finally:
        er.select = original
    return head.eval().requires_grad_(False)


def train():
    OUT.mkdir(exist_ok=False)
    net, point = gain.load_models(gain.BASE)
    fit(net, point, ['A','B'], gain.RES)
    new = train_c(net)
    fit(net, new, ['C'], OUT/'mlp/epoch4.pt')
    print('TRAIN_COMPLETE', flush=True)

import time
import cv2

METHODS = ['E1','E2','G3','D','A','B','C0','C']


@torch.no_grad()
def infer(image, net, point, tree, name):
    x = c.tensor(image[None])
    if name == 'E1':
        z = c.up(net(x)[1], image.shape[:2])
        mask = torch.zeros_like(z[:,0],dtype=torch.bool)
    else:
        data = er.extract(net, x, False)
        if name in ('E2','G3'):
            z, mask = gain.refine(data, point, tree)
        else:
            if tree is None:
                pack = guided(data,2048)
            else:
                pack, features = candidates(data)
                ids = gain.positive_indices(tree.predict(features))
                idx = torch.as_tensor(ids,device=c.DEVICE)
                pack = tuple(t.index_select(1,idx) for t in pack)
            values = er.correct(point,pack,image.shape[:2],.5)
            z, mask = er.writeback(data[0],pack[0],values)
    return z.argmax(1)[0].byte().cpu().numpy(), mask[0].cpu().numpy()


def evaluate(split, folder):
    net, old = gain.load_models(gain.BASE)
    new = er.make_head('E2')
    checkpoint = OUT/'mlp/epoch4.pt'
    new.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['E2'])
    new.eval().requires_grad_(False)
    trees = {'G3':predictor('G3',gain.BASE)}
    for name in ('A','B','C'):
        cfg = c.read_json(OUT/name/'config.json')
        assert cfg['point'] == c.sha(checkpoint if name=='C' else gain.RES)
        file = OUT/name/'gain.joblib'
        assert cfg['gain_hash'] == c.sha(file)
        trees[name] = joblib.load(file)
    rows = er.files(split,0,42)
    images = [p.stem for p,_ in rows]
    previous = gain.ROOT/folder
    manifest = c.read_json(previous/'manifest.json')
    assert images == manifest['images'] and len(set(images))==len(images)
    assert all(c.sha(path)==h for path,h in manifest['hashes'].items())
    ref = c.read_json(previous/'counts.json')
    assert not set(images) & set(c.read_json(OUT/'A/config.json')['images'])
    out = OUT/folder
    out.mkdir()
    records, counts = [],{m:[] for m in METHODS}
    five = {r['image'] for r in c.read_json('e6/frozen_five.json')['entries']}
    for i in range(-3,len(rows)):
        img,y = c.read(rows[max(0,i)])
        results = {}
        j = i%len(METHODS)
        for name in METHODS[j:]+METHODS[:j]:
            point = new if name in ('C0','C') else old
            er.sync()
            start = time.perf_counter()
            pred, mask = infer(img,net,point,trees.get(name),name)
            er.sync()
            results[name] = (pred,mask,(time.perf_counter()-start)*1000)
        if i < 0:
            continue
        raw = results['E1'][0]
        fixed = c.bs.fixed_masks(y,3,19)
        inner = cv2.erode((y==3).astype(np.uint8),np.ones((9,9),np.uint8),
                          borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        for name in METHODS:
            pred,mask,ms = results[name]
            assert np.array_equal(pred[~mask],raw[~mask])
            assert mask.sum() <= 2048
            if name in ('E2','D','C0'):
                assert mask.sum()==2048
            arr,edge = metrics(raw,pred,y,mask,fixed)
            if name in ('E1','E2','G3'):
                key = {'E1':'G1','E2':'G2','G3':'G3'}[name]
                assert np.array_equal(arr,ref[key][i]),(name,i)
            counts[name].append(arr.tolist())
            records.append(dict(image=images[i],method=name,ms=ms,**totals(arr),**edge,
                edge_wrong=int((fixed[2] & (raw!=y)).sum()),
                edge_wrong_selected=int((fixed[2] & (raw!=y) & mask).sum()),
                inner=int(inner.sum()),inner_error=int((inner & (pred!=3)).sum()),
                five=images[i].removesuffix('_leftImg8bit') in five))
        if (i+1)%25==0:
            print(folder,i+1,flush=True)
    summary = []
    for name in METHODS:
        subset = [r for r in records if r['method']==name]
        row = dict(method=name,n=len(rows),**totals(np.sum(counts[name],axis=0)))
        for key in ('selected_edge','edge_fixed','edge_damaged','edge_wrong','edge_wrong_selected','inner','inner_error'):
            row[key] = sum(r[key] for r in subset)
        f,d = row['edge_fixed'],row['edge_damaged']
        times = [r['ms'] for r in subset]
        row.update(edge_net=f-d,edge_precision=f/(f+d) if f+d else None,
            edge_hit=row['selected_edge']/row['selected'] if row['selected'] else None,
            edge_repair=f/row['edge_wrong_selected'] if row['edge_wrong_selected'] else None,
            edge_recall=f/row['edge_wrong'],avg_k=row['selected']/len(rows),
            inner_error_rate=row['inner_error']/row['inner'],
            median_ms=float(np.median(times)),p90_ms=float(np.percentile(times,90)))
        summary.append(row)
        print(name,row['boundary_mIoU'],row['edge_net'],flush=True)
    c.save_csv(out/'summary.csv',summary)
    c.save_csv(out/'per_image.csv',records)
    c.save_json(out/'counts.json',counts)
    c.save_json(out/'manifest.json',dict(images=images,split=split,hashes=manifest['hashes'],
        new_hashes={str(p):c.sha(p) for p in [checkpoint,*OUT.glob('*/gain.joblib')]}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['train','eval'])
    args = parser.parse_args()
    c.init()
    with threadpool_limits(limits=4):
        if args.mode=='train':
            train()
        else:
            for split,folder in [('edge_dev','dev150'),('val','val500')]:
                evaluate(split,folder)
            print('EVAL_COMPLETE',flush=True)
