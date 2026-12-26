"""A-G protocol: same data, same features and tree settings, corrected structure labels.
Run with --legacy-align to isolate the void fix under the old interpolation convention."""
import argparse
from collections import defaultdict
from threadpoolctl import threadpool_limits
from common import *

@torch.inference_mode()
def inference(model,pair,align):
    img,gt=read(pair)
    x=tensor(img[None])
    lo=model(F.interpolate(x,scale_factor=.5,mode='bilinear',align_corners=False,antialias=True))
    z=up(lo[1],gt.shape,align)[0]
    p=z.softmax(0)
    u=(-torch.special.xlogy(p,p).sum(0)/np.log(19)).clamp(0,1).cpu().numpy()
    b=up(lo[2],gt.shape,align)[0,0].sigmoid().cpu().numpy()
    low=z.argmax(0).int().cpu().numpy()
    high=up(model(x)[1],gt.shape,align)[0].argmax(0).int().cpu().numpy()
    return low,high,u,b,gt.astype(np.int32)

def train(model,files,align):
    rng=np.random.default_rng(42)
    samples=[]
    for i,pair in enumerate(files):
        data=inference(model,pair,align)
        row=bs.training_rows(*data,5,4096,rng,.3)
        if row is not None:
            samples.append(row)
        if i%20==0:
            print('fit',i+1,flush=True)
    x,wrong,gain,weight,joint=[np.concatenate(s) for s in zip(*samples)]
    return bs.fit_trees(x,wrong,gain,weight,joint,42)

def evaluate(model,trees,files,align,out):
    counts=defaultdict(int)
    rows=[]
    for i,pair in enumerate(files):
        low,high,u,b,gt=inference(model,pair,align)
        fixed=bs.fixed_masks(gt,3,19)
        idx=np.flatnonzero(bs.band(low,5))
        np.random.default_rng(42+i).shuffle(idx)
        forecasts=bs.predict_scores(trees,bs.features(low,u,b,idx))
        for m in ['low','high','random','entropy','risk_tree','gain_tree','structure_gain_tree']:
            sel=np.full(low.shape,m=='high',bool)
            if m not in ('low','high'):
                order=idx
                if m!='random':
                    s=u.ravel()[idx] if m=='entropy' else forecasts[m]
                    order=idx[np.argsort(-s.astype(float),kind='stable')]
                sel.flat[order[:max(1,round(.25*len(idx)))]]=True
            stat=bs.stats(low,high,gt,sel,19,3,fixed)
            counts[m]+=stat
            rows.append(dict(image=pair[0].stem,method=m,**scores(stat)))
        if i%20==0:
            print(out.name,i+1,flush=True)
    out.mkdir()
    summary=[dict(method=m,**scores(z)) for m,z in counts.items()]
    save_csv(out/'summary.csv',summary)
    save_csv(out/'per_image.csv',rows)
    print(out,summary,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--legacy-align',action='store_true')
    a=parser.parse_args()
    init()
    align=not a.legacy_align
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/'config.json',dict(align_corners=align,structure_weight=.3,seed=42,void_excluded=True,
              torch=torch.__version__,pid_sha256=sha(PID),fit=100,dev=30,val100=100))
    model=pidnet()
    with threadpool_limits(limits=4):
        fit=pairs('fit')
        trees=train(model,fit,align)
        for split in ['dev','val100']:
            files=pairs(split)
            assert not set(files)&set(fit)
            evaluate(model,trees,files,align,out/split)
    print('DONE',out)
