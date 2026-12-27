import numpy as np
import cv2
import csv
import multiprocessing as mp
from contour_eval import MODELS,OUT,T
import common as c

def previous(pair):
    p,g = pair
    y = c.LUT[cv2.imread(str(g),0)]
    fixed = c.bs.fixed_masks(y,3,19)
    wall = cv2.erode((y==3).astype('uint8'),np.ones((9,9),np.uint8),
                     borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    result = []
    for m in MODELS:
        pred = cv2.imread(str(OUT/m/(p.stem+'.png')),0)
        counts = c.bs.stats(pred,pred,y,pred!=pred,19,3,fixed)
        result.append([*counts[5:],(wall & (pred!=3)).sum(),wall.sum()])
    return np.array(result)

def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)

def scores(x):
    # Inputs are sums across images, with class as the penultimate axis.
    p,g = x[...,0:1],x[...,1:2]
    precision = ratio(x[...,2:6],p)
    recall = ratio(x[...,6:10],g)
    f = ratio(2*precision*recall,precision+recall)
    f = np.where((p+g>0)&~np.isfinite(f),0,f)
    assd = ratio(x[...,10:11],x[...,11:12])
    return np.concatenate([100*precision[...,2:3],100*recall[...,2:3],100*f,assd],axis=-1)

KEYS = ['precision3','recall3','BF1_1','BF1_2','BF1_3','BF1_5','ASSD']
def macro(x):
    return np.nanmean(scores(x),axis=-2)

def aggregate(raw,indices):
    data = raw[indices]
    p,g = data[...,0],data[...,1]
    present = (p>0)&(g>0)
    shared = present[:,:3].all(1)
    valid = present.copy()
    valid[:,:3] = shared[:,None]
    counts = np.concatenate([data[...,:10],(data[...,10]*valid)[...,None],
                              ((p+g)*valid)[...,None]],axis=-1)
    return counts,valid

def main():
    config = c.read_json(OUT/'config.json')
    names = config['images']
    rows = c.pairs('val')
    assert [p.stem for p,g in rows]==names
    for m in MODELS:
        assert {p.stem for p in (OUT/m).glob('*.png')}==set(names)
    raw = np.stack([np.load(OUT/'stats'/(n+'.npy')) for n in names])
    assert np.isfinite(raw).all() and (raw[...,1]==raw[:,:1,:,1]).all()
    assert (raw[...,2:6]<=raw[...,0:1]).all() and (raw[...,6:10]<=raw[...,1:2]).all()
    if not (OUT/'legacy.npy').exists():
        with mp.get_context('fork').Pool(8) as pool:
            legacy = np.stack(pool.map(previous,rows))
        np.save(OUT/'legacy.npy',legacy)
    legacy = np.load(OUT/'legacy.npy')
    five = np.array([n in config['five'] for n in names])
    assert five.sum()==5
    results,classes,intervals,detail = [],[],[],[]
    for i,n in enumerate(names):
        for j,m in enumerate(MODELS):
            for k,cls in enumerate(c.CLASSES):
                a = raw[i,j,k]
                detail.append(dict(image=n,model=m,category=cls,p=int(a[0]),g=int(a[1]),
                    **{f'{s}{t}':int(a[2+4*l+h]) for l,s in enumerate(['p','g']) for h,t in enumerate(T)},
                    distance_sum=a[10] if a[0]*a[1] else '',shared=int((raw[i,:3,k,:2]>0).all())))
    c.save_csv(OUT/'per_image_class.csv',detail)
    for group,idx in [('500',~np.zeros(500,bool)),('495',~five),('5',five)]+[(n,np.array(names)==n) for n in config['five']]:
        counts,valid = aggregate(raw,idx)
        p,g = counts[...,0],counts[...,1]
        combined = counts.sum(0)
        old = legacy[idx].sum(0)
        full = ratio(old[:,:19],old[:,19:38])
        edge = ratio(old[:,38:57],old[:,57:76])
        metrics = macro(combined)
        for j,m in enumerate(MODELS):
            row = dict(group=group,model=m,full=100*np.nanmean(full[j]),edge=100*np.nanmean(edge[j]),
                thin=100*np.nanmean(edge[j,5:8]),wall_error=100*ratio(old[j,76],old[j,77]),
                **dict(zip(KEYS,metrics[j])),missing=int(((p[:,j]==0)&(g[:,j]>0)).sum()),
                extra=int(((p[:,j]>0)&(g[:,j]==0)).sum()),pairs=int(valid[:,j].sum()),
                gt_pairs=int((g[:,j]>0).sum()),classes=int((combined[j,:,11]>0).sum()))
            results.append(row)
            for k,cls in enumerate(c.CLASSES):
                classes.append(dict(group=group,model=m,category=cls,**dict(zip(KEYS,scores(combined[j])[k])),
                    pairs=int(valid[:,j,k].sum()),gt_pairs=int((g[:,j,k]>0).sum())))
        if group not in ('500','495'):
            continue
        n = idx.sum()
        w = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
        samples = macro((w@counts.reshape(n,-1)).reshape(2000,len(MODELS),19,12))
        for i,j in [(1,0),(2,0),(1,2),(1,3),(2,4),(5,6)]:
            # Use a common support for the two models in each module comparison.
            if j>=3:
                pair = counts[:,[i,j]].copy()
                pair[...,10] = raw[idx][:,[i,j]][...,10]
                present = (pair[...,:2]>0).all(axis=(1,3))
                pair[...,10] *= present[:,None]
                pair[...,11] = pair[...,:2].sum(-1)*present[:,None]
                vals = macro(pair.sum(0))
                boot = macro((w@pair.reshape(n,-1)).reshape(2000,2,19,12))
                delta,draw = vals[0]-vals[1],boot[:,0]-boot[:,1]
            else:
                delta,draw = metrics[i]-metrics[j],samples[:,i]-samples[:,j]
            for k,key in enumerate(KEYS):
                lo,hi = np.quantile(draw[:,k],[.025,.975])
                intervals.append(dict(group=group,comparison=MODELS[i]+'-'+MODELS[j],metric=key,
                                      difference=delta[k],lower=lo,upper=hi))
    for name,table in [('summary',results),('per_class',classes),('paired',intervals)]:
        c.save_csv(OUT/(name+'.csv'),table)
    ref = [[78.75813,25.16903,31.48494],[78.72574,25.80033,32.48532],[78.70396,25.77946,32.40814],
           [78.71052,25.76599,32.45024],[78.69849,25.75379,32.40022],[78.79562,25.82443,32.49054],
           [78.79034,25.79954,32.48326]]
    diff = np.array([[r['full'],r['edge'],r['thin']] for r in results[:7]])-ref
    print('Legacy check',diff)
    assert np.abs(diff).max()<.001
    print('Passed')
if __name__=='__main__':
    main()
