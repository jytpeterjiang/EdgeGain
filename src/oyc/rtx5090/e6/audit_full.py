"""Offline ranking audit. Does not affect the five timed inference paths."""
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import common as c
import edge_residual as er
from e6.gain import BASE, STUDENT, ROOT, load_models, candidates, positive_indices
from e6.evaluate import predictor

@torch.no_grad()
def audit(name, path, rows, records):
    net, point = load_models(path)
    tree = predictor(name, path)
    result = []
    for i, pair in enumerate(rows):
        img, gt = c.read(pair)
        data = er.extract(net, c.tensor(img[None]), False)
        er.sync()
        start = time.perf_counter()
        pack, features = candidates(data)
        er.sync()
        mid = time.perf_counter()
        scores = tree.predict(features)
        chosen = positive_indices(scores)
        stop = time.perf_counter()
        idx = pack[0][0].cpu().numpy()
        old = pack[2][0].argmax(1).cpu().numpy()
        new = er.correct(point, pack, gt.shape, .5)[0].argmax(1).cpu().numpy()
        y = gt.ravel()[idx]
        gain = (new == y).astype(np.int8) - (old == y).astype(np.int8)
        valid = y != 255
        original = records[name, pair[0].stem]
        assert len(chosen) == int(original['selected'])
        selected = chosen[valid[chosen]]
        assert (gain[selected] == 1).sum() == int(original['fixed'])
        assert (gain[selected] == -1).sum() == int(original['damaged'])
        matched = gain[:len(chosen)][valid[:len(chosen)]]
        record = dict(method=name, image=pair[0].stem, k=len(chosen),
                      positive=int((scores > 0).sum()), valid=len(selected),
                      net=int(gain[selected].sum()), matched_net=int(matched.sum()),
                      matched_valid=len(matched), candidate_ms=1000*(mid-start),
                      tree_ms=1000*(stop-mid))
        ranked = np.argsort(-scores, kind='stable')
        ranked = ranked[valid[ranked]]
        for rank, ids in enumerate(np.array_split(ranked, 5), 1):
            record[f'n{rank}'] = len(ids)
            record[f'gain{rank}'] = int(gain[ids].sum())
            record[f'pred{rank}'] = float(scores[ids].sum())
        result.append(record)
        if (i+1) % 100 == 0:
            print(name, i+1, flush=True)
    return result

if __name__ == '__main__':
    import csv
    c.init()
    folder = ROOT/'val500'
    with (folder/'per_image.csv').open(encoding='utf-8-sig') as f:
        records = {(r['method'], r['image']): r for r in csv.DictReader(f)}
    rows = c.pairs('val')
    assert len(rows) == 500 and len(records) == 2500
    with threadpool_limits(limits=4):
        values = audit('G3', BASE, rows, records) + audit('G5', STUDENT, rows, records)
    c.save_csv(folder/'ranking_audit.csv', values)
    print('AUDIT_COMPLETE')
