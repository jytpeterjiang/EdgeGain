"""Pairwise bootstrap and post-MLP rejection accounting."""
import csv
from pathlib import Path
import numpy as np
from common import save_csv, read_json
from post.gate import OUT, ARMS


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def analyze(folder):
    loc=OUT/folder
    rows=read(loc/'per_image.csv')
    counts=read_json(loc/'counts.json')
    n=len(counts['E1'])
    assert len(rows)==4*n
    w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
    def metrics(c):
        a,b,d,e=np.split(c[...,5:],4,axis=-1)
        mean=lambda i,u: 100*np.nanmean(i/np.where(u>0,u,np.nan),axis=-1)
        return [mean(a,b),mean(d,e),mean(d[...,5:8],e[...,5:8])]
    output=[]
    for name in ARMS:
        old=np.array(counts[name])
        new=np.array(counts[name+'_post'])
        assert np.array_equal(old[:,:2],new[:,:2]) and (old[:,2:5]>=new[:,2:5]).all()
        full=np.subtract(metrics(new.sum(0)),metrics(old.sum(0)))
        boot=np.subtract(metrics(w@new),metrics(w@old))
        for j,k in enumerate(['mIoU','boundary_mIoU','thin_boundary_mIoU']):
            lo,hi=np.percentile(boot[j],[2.5,97.5])
            output.append(dict(method=name,metric=k,delta_pp=float(full[j]),lower_pp=float(lo),
                          upper_pp=float(hi)))
        a=[r for r in rows if r['method']==name]
        b=[r for r in rows if r['method']==name+'_post']
        assert [r['image'] for r in a]==[r['image'] for r in b]
        for k in ['fixed','damaged','edge_fixed','edge_damaged']:
            pre=sum(int(x[k]) for x in a)
            post=sum(int(x[k]) for x in b)
            print(folder,name,k,pre,post,pre-post)
        print(folder,name,'boundary delta',full[1],output[-2])
    save_csv(loc/'paired.csv',output)


if __name__=='__main__':
    for folder in ['dev150','val500']:
        analyze(folder)
