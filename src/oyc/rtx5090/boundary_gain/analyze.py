"""Paired image bootstrap. Scores are computed after summing class counts."""
import numpy as np
from common import read_json, save_csv
from post.analyze import read
from priority.priority_compare import metric
from boundary_gain.experiment import OUT, METHODS


def analyze(folder):
    loc = OUT/folder
    raw = read_json(loc/'counts.json')
    images = read_json(loc/'manifest.json')['images']
    n = len(images)
    assert n == (500 if folder=='val500' else 150)
    records = read(loc/'per_image.csv')
    summary = {r['method']:r for r in read(loc/'summary.csv')}
    weights = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
    scores, boot, classes, walls = {}, {}, [], []
    for name in METHODS:
        rows = [r for r in records if r['method']==name]
        assert [r['image'] for r in rows]==images
        counts = np.asarray(raw[name])
        assert counts.shape == (n,81)
        total = counts.sum(0)
        scores[name] = metric(total)
        boot[name] = metric(weights@counts)
        for key,score in zip(('mIoU','boundary_mIoU','thin_boundary_mIoU'),scores[name]):
            assert np.isclose(float(summary[name][key])*100,score,atol=1e-9)
        edge = np.array([[int(r[k]) for k in ('edge_fixed','edge_damaged','selected_edge','selected','edge_wrong_selected')] for r in rows])
        if name != 'E1':
            def edge_metrics(x):
                f,d,hit,k,wrong = x.T
                return [100*hit/k,100*f/(f+d),100*f/wrong]
            scores[name] = [*scores[name],*edge_metrics(edge.sum(0))]
            boot[name] = [*boot[name],*edge_metrics(weights@edge)]
        i,u,bi,bu = np.split(total[5:],4)
        for j,cls in enumerate(__import__('common').CLASSES):
            classes.append(dict(method=name,category=cls,iou=i[j]/u[j],boundary_iou=bi[j]/bu[j]))
        for subset in ['all','five','others']:
            selected = [r for r in rows if subset=='all' or (r['five']=='True')==(subset=='five')]
            if selected:
                walls.append(dict(method=name,subset=subset,n=len(selected),
                    inner=sum(int(r['inner']) for r in selected),errors=sum(int(r['inner_error']) for r in selected)))
    pairs = [('A','D'),('B','A'),('C','B'),('C0','D'),('C','C0'),('D','E2')]
    pairs += [(m,b) for m in ('A','B','C') for b in ('E2','G3')]
    pairs += [(m,'E1') for m in METHODS[1:]] + [('G3','E2')]
    out = []
    for name,base in pairs:
        diff = np.subtract(scores[name][:len(scores[base])],scores[base])
        delta = np.subtract(boot[name][:len(boot[base])],boot[base])
        keys = ['mIoU','boundary_mIoU','thin_boundary_mIoU','edge_hit','edge_precision','edge_repair']
        for key,value,dist in zip(keys,diff,delta):
            lo,hi = np.percentile(dist,[2.5,97.5])
            out.append(dict(model=name,reference=base,metric=key,delta_pp=value,lo_pp=lo,hi_pp=hi))
    save_csv(loc/'paired.csv',out)
    save_csv(loc/'per_class.csv',classes)
    save_csv(loc/'wall.csv',walls)
    print('verified',folder,n,flush=True)


if __name__=='__main__':
    for folder in ['dev150','val500']:
        analyze(folder)
