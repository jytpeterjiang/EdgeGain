"""Verify sequence separation and compare all methods by paired image resampling."""
import csv
import numpy as np
import common as c
from full_train.train import ROOT
from full_train.evaluate import METHODS
from priority.priority_compare import metric


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def audit():
    folds = c.read_json(ROOT/'folds.json')['folds']
    all_ids = [img for fold in folds for img in fold]
    assert len(all_ids)==len(set(all_ids))==2825
    assert set(all_ids)==set(c.read_json(ROOT/'final/config.json')['images'])
    assert set(all_ids)=={p.stem for p,_ in c.pairs('edge_train')}
    def seq(names):
        return {tuple(img.split('_')[:2]) for img in names}
    for i,held in enumerate(folds,1):
        folder = ROOT/f'fold{i}'
        train = c.read_json(folder/'config.json')['images']
        meta = c.read_json(folder/'heldout.json')
        assert len(held)==565 and len(train)==2260 and held==meta['images']
        assert not seq(train)&seq(held) and set(train)|set(held)==set(all_ids)
        assert meta['point']==c.sha(folder/'epoch4.pt')
        for name,detail in meta['details'].items():
            assert detail['sha']==c.sha(folder/(name+'.npz'))
            assert len(detail['per_image'])==565 and min(detail['per_image'])>0
    for name in ('G3','B'):
        cfg = c.read_json(ROOT/name/'config.json')
        assert cfg['images']==all_ids
        assert cfg['gain_hash']==c.sha(ROOT/name/'gain.joblib')
    print('FOLD_AUDIT_OK',flush=True)


def compare():
    out = ROOT/'val500'
    ids = c.read_json(out/'manifest.json')['images']
    counts = c.read_json(out/'counts.json')
    records = read(out/'per_image.csv')
    n = len(ids)
    assert n==500
    # Historical runs are compared using the original per-image counts.
    historical = [
        ('context42/expand500_val','config.json',{'E2':'E2_500','E3':'E3_500'}),
        ('context42/context500_val','config.json',{'E6A':'E6A','E6B':'E6B'}),
        ('e6_gain_kl/val500','manifest.json',{'G4':'G4','G5':'G5'}),
        ('post_gate42/val500','images.json',{'E2_post':'E2_post','Gain_post':'G3_post'}),
        ('boundary_gain42/val500','manifest.json',{'D':'D','A':'A','C0':'C0','C':'C'})]
    for path,manifest,keys in historical:
        loc = ROOT.parent/path
        names = c.read_json(loc/manifest)
        assert ids==(names if isinstance(names,list) else names['images'])
        existing = c.read_json(loc/'counts.json')
        base = 'G1' if 'G1' in existing else 'E1'
        assert existing[base]==counts['E1']
        for key,name in keys.items():
            counts[name] = existing[key]
    weights = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
    scores,bootstrap,classes,wall,summary = {},{ },[],[],[]
    for name,rows in counts.items():
        data = np.asarray(rows)
        assert data.shape==(n,81)
        total = data.sum(0)
        scores[name] = metric(total)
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
        for group in ['all','five','others']:
            selected = [r for r in subset if group=='all' or (r['five']=='True')==(group=='five')]
            wall.append(dict(method=name,group=group,n=len(selected),errors=sum(int(r['inner_error']) for r in selected),
                            area=sum(int(r['inner']) for r in selected)))
        if name in ('E0','E1'):
            continue
        raw = np.array([[int(r[k]) for k in ('edge_fixed','edge_damaged','selected_edge','selected','edge_wrong_selected')] for r in subset])
        def extra(x):
            f,d,hit,selected,wrong=x.T
            return [100*hit/selected,100*f/(f+d),100*f/wrong]
        scores[name] = [*scores[name],*extra(raw.sum(0))]
        bootstrap[name] = [*bootstrap[name],*extra(weights@raw)]
    pairs = [(m,b) for m in counts for b in ['E0','E1'] if m not in ('E0',b)]
    pairs.extend((m+'_full',m) for m in ('E2','G3','B'))
    pairs.extend([('G3_full','E2_full'),('B_full','E2_full'),('B_full','G3_full'),
                  ('G3','E2'),('B','E2'),('B','G3'),('E2_full','E2_500')])
    output = []
    for name,base in pairs:
        k = min(len(scores[name]),len(scores[base]))
        delta = np.subtract(scores[name][:k],scores[base][:k])
        samples = np.subtract(bootstrap[name][:k],bootstrap[base][:k])
        for key,value,dist in zip(['mIoU','boundary_mIoU','thin_boundary_mIoU','edge_hit','edge_precision','edge_repair'],delta,samples):
            lo,hi = np.percentile(dist,[2.5,97.5])
            output.append(dict(model=name,reference=base,metric=key,delta_pp=value,lo_pp=lo,hi_pp=hi))
    for key,rows in [('paired',output),('all_models',summary),('wall',wall),('per_class',classes)]:
        c.save_csv(out/(key+'.csv'),rows)
    print('ANALYSIS_COMPLETE',flush=True)


if __name__=='__main__':
    audit()
    compare()
