"""Aggregate the five-arm run from stored per-image counts."""
import csv
from pathlib import Path
import numpy as np
import common as c
from e6.gain import ROOT
from e6.evaluate import totals

NAMES = ['G1','G2','G3','G4','G5']
PAIRS = [('G2','G1'),('G3','G2'),('G4','G2'),('G5','G4'),('G5','G2'),('G5','G3')]


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def bootstrap(counts):
    # Resample the same images for all methods, then pool intersections and unions.
    n = counts.shape[1]
    rng = np.random.default_rng(42)
    weights = rng.multinomial(n, np.full(n, 1/n), size=2000)
    pooled = (weights @ counts[:,:,5:]).reshape(5, 2000, 4, 19)
    for key, index in [('mIoU',0), ('boundary_mIoU',2)]:
        i, u = pooled[:,:,index], pooled[:,:,index+1]
        scores = np.nanmean(np.divide(i, u, out=np.full(i.shape, np.nan), where=u>0), axis=-1)
        for a,b in PAIRS:
            delta = 100*(scores[NAMES.index(a)] - scores[NAMES.index(b)])
            lo, hi = np.percentile(delta, [2.5,97.5])
            yield dict(pair=a+'-'+b, metric=key, lower_pp=float(lo), upper_pp=float(hi))


def analyze(folder, n):
    rows = read(folder/'per_image.csv')
    summary = {r['method']:r for r in read(folder/'summary.csv')}
    images = c.read_json(folder/'manifest.json')['images']
    assert len(set(images)) == n and len(rows) == 5*n
    data = c.read_json(folder/'counts.json')
    counts = np.array([data[m] for m in NAMES], dtype=np.int64)
    assert counts.shape == (5,n,81)
    per_class = []
    groups = []
    for m, arr in zip(NAMES, counts):
        records = [r for r in rows if r['method']==m]
        assert [r['image'] for r in records] == images
        s = summary[m]
        for k,v in totals(arr.sum(0)).items():
            if v is not None:
                assert np.isclose(float(s[k]), v), (m,k)
        assert int(s['net']) == int(s['fixed'])-int(s['damaged'])
        assert np.array_equal(arr[:,:5], [[int(r[k]) for k in ('selected','selected_valid','changed_valid','fixed','damaged')] for r in records])
        i,u,bi,bu = np.split(arr.sum(0)[5:],4)
        for j,label in enumerate(c.CLASSES):
            per_class.append(dict(method=m,category=label,iou=i[j]/u[j] if u[j] else None,
                                  boundary_iou=bi[j]/bu[j] if bu[j] else None))
        five = np.array([r['five']=='True' for r in records])
        if n == 500:
            assert five.sum()==5
            for k,mask in [('five',five),('other',~five),('all',np.ones(n,dtype=bool))]:
                area = sum(int(r['inner']) for r,t in zip(records,mask) if t)
                errors = sum(int(r['inner_error']) for r,t in zip(records,mask) if t)
                groups.append(dict(method=m,group=k,n=int(mask.sum()),area=area,errors=errors,
                                   error_rate=errors/area,**totals(arr[mask].sum(0))))
    c.save_csv(folder/'per_class.csv', per_class)
    c.save_csv(folder/'groups.csv', groups)
    c.save_csv(folder/'bootstrap.csv', list(bootstrap(counts)))
    if n==500:
        c.save_csv(folder/'five.csv', [r for r in rows if r['five']=='True'])
    print('verified', folder, len(rows), flush=True)


def ranking(folder):
    rows = read(folder/'ranking_audit.csv')
    result = []
    for name in ['G3','G5']:
        records = [r for r in rows if r['method']==name]
        assert len(records)==500
        total = lambda key: sum(float(r[key]) for r in records)
        for rank in range(1,6):
            n=total(f'n{rank}')
            result.append(dict(method=name, rank=rank, valid=int(n),
                predicted=total(f'pred{rank}')/n, actual=total(f'gain{rank}')/n))
        print(name,'matched net',total('matched_net'),'actual',total('net'),
              'valid',total('valid'),'matched valid',total('matched_valid'),
              'median candidate/tree',*[round(np.median([float(r[k]) for r in records]),2)
                                         for k in ('candidate_ms','tree_ms')])
    c.save_csv(folder/'gain_ranks.csv',result)


if __name__=='__main__':
    analyze(ROOT/'dev150',150)
    analyze(ROOT/'val500',500)
    ranking(ROOT/'val500')
