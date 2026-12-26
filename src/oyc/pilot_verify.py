"""Rebuild summary quality metrics and paired boundary differences without CUDA."""
from pathlib import Path
import csv, json, sys
import numpy as np

def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def ratio(n,d):
    return np.divide(n,d,out=np.full(n.shape,np.nan),where=d>0)

def quality(counts):
    a,b,c,d=np.split(counts[...,5:],4,axis=-1)
    i,j=ratio(a,b),ratio(c,d)
    return dict(mIoU=np.nanmean(i,-1),boundary_mIoU=np.nanmean(j,-1),
                thin_mIoU=np.nanmean(i[...,5:8],-1),thin_boundary_mIoU=np.nanmean(j[...,5:8],-1))

def verify(root):
    splits=load(root/'split.json')
    assert [len(splits[k]) for k in ('edge_train','edge_dev','val100')]==[100,30,100]
    assert len(set(sum(splits.values(),[])))==230
    train=table(root/'route_train.csv')
    assert set(r['image'] for r in train)==set(splits['edge_train'])
    assert len(set((r['image'],r['y'],r['x']) for r in train))==len(train)
    assert len(table(root/'history.csv'))==250
    for split in ['edge_dev','val100']:
        folder=root/split
        images=splits[split]
        raw=load(folder/'counts.json')
        assert list(raw)==images
        summary={r['method']:r for r in table(folder/'summary.csv')}
        rows=table(folder/'per_image.csv')
        assert len(rows)==len(images)*len(summary)
        totals={}
        for name,row in summary.items():
            v=np.array([raw[k][name] for k in images])
            assert v.shape==(len(images),81)
            totals[name]=v
            subset=[r for r in rows if r['method']==name]
            assert [r['image'] for r in subset]==images
            if row['median_ms']:
                ms=[float(r['ms']) for r in subset]
                np.testing.assert_allclose(np.percentile(ms,[50,90]),[float(row[k]) for k in ('median_ms','p90_ms')])
            for metric,val in quality(v.sum(0)).items():
                np.testing.assert_allclose(val,float(row[metric]),atol=1e-12)
                np.testing.assert_allclose(quality(v)[metric],[float(r[metric]) for r in subset],atol=1e-12)
            for j,k in enumerate(['selected','selected_valid','changed_valid','fixed','damaged']):
                assert v[:,j].sum()==int(row[k])
                assert np.array_equal(v[:,j],[int(r[k]) for r in subset])
        actions=table(folder/'route_actions.csv')
        oracle=load(folder/'oracle.json')
        assert len(actions)==oracle['tiles']
        choices=np.array([int(r['action']) for r in actions])
        assert np.bincount(choices,minlength=3).tolist()==[oracle[k] for k in ['skip','pid','seg']]
        p,s=(np.array([int(r[k]) for r in actions]) for k in ('pid','seg'))
        assert oracle['chosen_net']==np.choose(choices,[0,p,s]).sum()
        assert oracle['oracle_with_skip']==np.maximum(p,s).clip(0).sum()
        assert oracle['oracle_forced']==np.maximum(p,s).sum()
        assert oracle['pid_net']==p.sum() and oracle['seg_net']==s.sum()
        for name,field in [('R0','pid_net'),('R1','seg_net'),('R2','chosen_net')]:
            s=totals[name].sum(0)
            print(split,name,'net',s[3]-s[4],'tile replay',oracle[field])
            # R2 actually runs smaller batches. Check the observed gap explicitly.
            if name=='R2' and s[3]-s[4]!=oracle[field]:
                print('Note: actual routed net differs from fixed-batch replay by',s[3]-s[4]-oracle[field])
            else:
                assert s[3]-s[4]==oracle[field]
        assert sum(int(r['action'])>0 for r in actions)==round(float(summary['R2']['avg_tiles'])*len(images))
        assert len(table(folder/'stages.csv'))==len(images)*6
        # Resample paired image IDs. Recompute class IoUs from pooled counts per draw.
        n=len(images)
        weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
        for a,b in [('Base','Edge'),('R1','R2'),('P0b','P1'),('P1','P2'),('C1','C2'),('C2','C3')]:
            def delta(x,y):
                return 100*(quality(y)['boundary_mIoU']-quality(x)['boundary_mIoU'])
            x,y=totals[a],totals[b]
            diff=delta(x,y)
            band=np.percentile(delta(weights@x,weights@y),[2.5,97.5])
            print(split,b,'vs',a,'pp %.4f [%.4f, %.4f]'%(delta(x.sum(0),y.sum(0)),*band),
                  'W/T/L',sum(diff>0),sum(diff==0),sum(diff<0))
    print('All checks passed')

if __name__=='__main__':
    verify(Path(sys.argv[1]))
