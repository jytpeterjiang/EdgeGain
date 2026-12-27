"""Check held-out ranking and compare original E1/E2 counts after dev30."""
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import common as c
from e6.evaluate import predictor
from e6.gain import BASE, STUDENT, ROOT, load_models, samples


def ranking(branch, path, rows):
    net, point = load_models(path)
    tree = predictor(branch, path)
    cfg = c.read_json(ROOT/branch/'config.json')
    assert not set(cfg['images']).intersection(pair[0].stem for pair in rows)
    # Valid labels only enter the audit. Each row contributes five within-image bins.
    totals = np.zeros((5, 5))
    for pair in rows:
        x, y = samples(net, point, pair)
        if not len(y):
            continue
        score = tree.predict(x)
        for i, ids in enumerate(np.array_split(np.argsort(-score, kind='stable'), 5)):
            totals[i] += [len(ids), score[ids].sum(), y[ids].sum(),
                          (y[ids] == 1).sum(), (y[ids] == -1).sum()]
    for i, (n, expected, gain, fixed, damaged) in enumerate(totals):
        if n:
            yield dict(branch=branch, rank=i+1, valid=int(n), predicted=expected/n,
                       actual=gain/n, fixed=int(fixed), damaged=int(damaged))


if __name__ == '__main__':
    c.init()
    folder = ROOT/'dev30'
    new = c.read_json(folder/'counts.json')
    old = c.read_json(Path('runs/res42/dev30/counts.json'))
    for ours, theirs in [('G1','E1'), ('G2','E2')]:
        assert np.array_equal(new[ours], old[theirs]), f'{theirs} count mismatch'
    print('Original E1 and E2 dev30 counts agree on all images')
    images = c.read_json(folder/'manifest.json')['images']
    lookup = {p.stem: (p,g) for p,g in c.pairs('edge_dev')}
    rows = [lookup[name] for name in images]
    assert len(set(rows)) == 30
    with threadpool_limits(limits=4):
        results = list(ranking('G3', BASE, rows)) + list(ranking('G5', STUDENT, rows))
    c.save_csv(folder/'gain_ranks.csv', results)
    for r in results:
        print(r['branch'], r['rank'], r['valid'], round(100*r['actual'],3))
