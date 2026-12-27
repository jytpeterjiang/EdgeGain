"""Paired image bootstrap on saved counts. IoUs are aggregated by class before averaging."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def metric(c):
    i,u,bi,bu=np.split(c[...,5:],4,axis=-1)
    def avg(a,b):
        return 100*np.nanmean(a/np.where(b>0,b,np.nan),axis=-1)
    return avg(i,u),avg(bi,bu),avg(bi[...,5:8],bu[...,5:8])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--val',action='store_true')
    a=p.parse_args()
    root=a.root
    groups={}
    ref=None
    ref_ids=None
    ref_train=None
    suffix='_val' if a.val else '_dev'
    for group,folder in [('old','diag'),('repeat','repeat100'),('expand','expand500'),('context','context500')]:
        if a.val and group in ['old','repeat']:
            continue
        loc=root/(folder if group=='old' else folder+suffix)
        if not (loc/'counts.json').exists():
            continue
        config=load(loc/'config.json')
        ids=config['images']
        data=load(loc/'counts.json')
        if group=='old':
            assert [r[0] for r in data['images']]==ids
            data=dict(zip(data['methods'],np.asarray([r[1] for r in data['images']]).transpose(1,0,2)))
        else:
            train=load(root/folder/'config.json')
            assert not set(ids)&set(train['images'])
            if group in ('expand','context'):
                settings=(train['images'],train['seed'],train['batch'],train['k'],train['alpha'],train['lr'],train['epochs'])
                if ref_train is None:
                    ref_train=settings
                assert settings==ref_train,'500-image training configs differ'
        if ref is None:
            ref=np.asarray(data['E1'])
            ref_ids=ids
        assert ids==ref_ids and np.array_equal(data['E1'],ref),'Different evaluation images or Edge outputs'
        for k,v in data.items():
            if k in ('E2','E3','E6A','E6B'):
                groups[group+'_'+k]=np.asarray(v)
    if not groups:
        raise ValueError('Run at least one evaluation first')
    groups['E1']=ref
    pairs=[(k,'E1') for k in groups if k!='E1']
    pairs.extend([(g+'_E3',g+'_E2') for g in ['old','repeat','expand']])
    for m in ['E2','E3']:
        pairs.extend([('repeat_'+m,'old_'+m),('expand_'+m,'repeat_'+m),('expand_'+m,'old_'+m)])
    pairs.extend([('context_E6A','expand_E2'),('context_E6B','context_E6A'),('context_E6B','expand_E3')])
    rows=[]
    for tag,start in [('all',0)]+([('remaining120',30)] if not a.val and len(ref)==150 else []):
        n=len(ref)-start
        w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
        means={k:metric(v[start:].sum(0)) for k,v in groups.items()}
        bootstrap={k:metric(w@v[start:])[1] for k,v in groups.items()}
        for new,base in pairs:
            if new not in groups or base not in groups:
                continue
            lo,hi=np.percentile(bootstrap[new]-bootstrap[base],[2.5,97.5])
            f,b,t=np.subtract(means[new],means[base])
            rows.append(dict(subset=tag,n=n,model=new,reference=base,delta_boundary_pp=b,lo_pp=lo,hi_pp=hi,
                             delta_full_pp=f,delta_thin_pp=t))
            print(tag,new,'vs',base,round(b,5),[round(lo,5),round(hi,5)])
    with (root/('paired'+suffix+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    main()
