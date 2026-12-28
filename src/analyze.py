"""Compute per-class scores, paired intervals and wall-interior sensitivity."""
import csv
import numpy as np
import common as c
from evaluate import METHODS


def metric(c):
    # Unpack full and boundary intersections and unions along the last axis.
    # The leading axes can represent a single dataset or many bootstrap samples.
    i,u,bi,bu=np.split(c[...,5:],4,axis=-1)
    def avg(a,b):
        return 100*np.nanmean(a/np.where(b>0,b,np.nan),axis=-1)
    # Indices 5 through 7 correspond to poles, traffic lights and traffic signs.
    return avg(i,u),avg(bi,bu),avg(bi[...,5:8],bu[...,5:8])


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def compare():
    out = c.OUTPUT/'val500'
    ids = c.read_json(out/'manifest.json')['images']
    counts = c.read_json(out/'counts.json')
    records = read(out/'per_image.csv')
    n = len(ids)
    assert n==500
    # Resample identical images for each comparison and pool counts before taking ratios.
    weights = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
    scores,bootstrap,classes,wall,summary = {},{ },[],[],[]
    for name,rows in counts.items():
        data = np.asarray(rows)
        # Each image contributes five edit counts followed by four 19-class histograms.
        assert data.shape==(n,81)
        total = data.sum(0)
        scores[name] = metric(total)
        # Each row of weights records how often each image was drawn. Matrix multiplication
        # pools the counts for all 2,000 resamples using the same draws for every model.
        bootstrap[name] = metric(weights@data)
        summary.append(dict(method=name,source='rerun' if name in METHODS else 'archive',
            mIoU=scores[name][0]/100,boundary_mIoU=scores[name][1]/100,
            thin_boundary_mIoU=scores[name][2]/100))
        a,b,d,e = np.split(total[5:],4)
        for k,cls in enumerate(c.CLASSES):
            classes.append(dict(method=name,category=cls,iou=a[k]/b[k],boundary_iou=d[k]/e[k]))
        if name not in METHODS:
            continue
        subset = [r for r in records if r['method']==name]
        assert [r['image'] for r in subset]==ids
        # The five cases were identified from earlier errors. Their removal measures
        # sensitivity to difficult scenes and does not define a new validation split.
        for group in ['all','five','others']:
            selected = [r for r in subset if group=='all' or (r['five']=='True')==(group=='five')]
            wall.append(dict(method=name,group=group,n=len(selected),errors=sum(int(r['inner_error']) for r in selected),
                            area=sum(int(r['inner']) for r in selected)))
        if name in ('E0','E1'):
            continue
        raw = np.array([[int(r[k]) for k in ('edge_fixed','edge_damaged','selected_edge','selected','edge_wrong_selected')] for r in subset])
        def extra(x):
            f,d,hit,selected,wrong=x.T
            # Report band hit rate, the fraction of decisive edits that fix errors,
            # and the fraction of selected boundary errors that were corrected.
            return [100*hit/selected,100*f/(f+d),100*f/wrong]
        scores[name] = [*scores[name],*extra(raw.sum(0))]
        bootstrap[name] = [*bootstrap[name],*extra(weights@raw)]
    pairs = [(m,b) for m in counts for b in ['E0','E1'] if m not in ('E0',b)]
    pairs.extend([('G3_full','E2_full'),('B_full','E2_full'),('B_full','G3_full')])
    output = []
    for name,base in pairs:
        # E0 and E1 have no selection statistics. Compare only metrics defined for both arms.
        k = min(len(scores[name]),len(scores[base]))
        delta = np.subtract(scores[name][:k],scores[base][:k])
        # Compute a difference within each paired draw, then take its central 95% interval.
        # These intervals capture image sampling variation with the trained weights fixed.
        samples = np.subtract(bootstrap[name][:k],bootstrap[base][:k])
        for key,value,dist in zip(['mIoU','boundary_mIoU','thin_boundary_mIoU','edge_hit','edge_precision','edge_repair'],delta,samples):
            lo,hi = np.percentile(dist,[2.5,97.5])
            output.append(dict(model=name,reference=base,metric=key,delta_pp=value,lo_pp=lo,hi_pp=hi))
    for key,rows in [('paired',output),('all_models',summary),('wall',wall),('per_class',classes)]:
        c.save_csv(out/(key+'.csv'),rows)
    print('ANALYSIS_COMPLETE',flush=True)


if __name__ == '__main__':
    compare()
