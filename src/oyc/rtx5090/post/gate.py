"""Predict benefit of accepting an already computed E2 correction."""
import time
from pathlib import Path
from types import SimpleNamespace
import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import common as c
import edge_residual as er
from e6.gain import BASE, RES, ROOT, load_models, fit_rows, candidates, positive_indices
from e6.evaluate import predictor

OUT = Path('runs/post_gate42')
ARMS = ['E2','Gain']
FEATURES = ['old_class','new_class','old_conf','new_conf','old_margin','new_margin',
            'old_entropy','new_entropy','old_p_new','new_p_old','delta_norm',
            'delta_old','delta_new','boundary','old_support','new_support','gain_before']


def models():
    c.init()
    net, mlp = load_models(BASE)
    return net, mlp, predictor('G3', BASE)


def propose(data, mlp, tree):
    if tree is None:
        pack = er.select(data,'E2',SimpleNamespace(k=2048))
        prior = np.zeros(pack[0].shape[1],np.float32)
    else:
        pack, x = candidates(data)
        scores = tree.predict(x)
        chosen = positive_indices(scores)
        prior = scores[chosen]
        take = torch.as_tensor(chosen,device=c.DEVICE)
        pack = tuple(t.index_select(1,take) for t in pack)
    z, _, _, _ = data
    ids = pack[0][0]
    original = pack[2][0]
    revised = er.correct(mlp,pack,z.shape[-2:],.5)[0] if ids.numel() else original
    return ids, original, revised, prior


def features(data, proposal):
    ids, before, after, prior = proposal
    old = before.argmax(1)
    new = after.argmax(1)
    changed = old != new
    if not changed.any():
        return np.empty((0,len(FEATURES)),np.float32), np.array([],dtype=np.int64)
    idx = ids[changed]
    a,b = before[changed], after[changed]
    u,v = old[changed],new[changed]
    p,q = a.softmax(1), b.softmax(1)
    t1,t2 = p.topk(2,dim=1).values, q.topk(2,dim=1).values
    entropy = lambda r: -(r*r.clamp_min(1e-12).log()).sum(1)
    delta = b-a
    at = torch.arange(len(idx),device=idx.device)
    z,_,boundary,_ = data
    h,w = z.shape[-2:]
    bg = c.up(boundary,(h,w))[0,0].flatten()[idx].sigmoid()
    offset = torch.arange(-2,3,device=idx.device)
    dx,dy = torch.meshgrid(offset,offset,indexing='ij')
    dx,dy = dx.flatten(),dy.flatten()
    keep = (dx!=0)|(dy!=0)
    row = (idx[:,None]//w + dy[keep]).clamp(0,h-1)
    col = (idx[:,None]%w + dx[keep]).clamp(0,w-1)
    neighbors = z[0].flatten(1)[:,row*w+col].argmax(0)
    x = torch.stack([u,v,t1[:,0],t2[:,0],t1[:,0]-t1[:,1],t2[:,0]-t2[:,1],
                     entropy(p),entropy(q),p[at,v],q[at,u],delta.norm(dim=1),
                     delta[at,u],delta[at,v],bg,(neighbors==u[:,None]).float().mean(1),
                     (neighbors==v[:,None]).float().mean(1)],1).cpu().numpy()
    return np.column_stack([x,prior[changed.cpu().numpy()]]).astype(np.float32),idx.cpu().numpy()


def decide(data, proposal, gate):
    x,idx = features(data,proposal)
    if not len(idx):
        return idx,idx
    gain = gate.predict(x)
    return idx,idx[gain>0]


@torch.no_grad()
def fit():
    net,mlp,tree = models()
    rows = fit_rows()
    names = [pair[0].stem for pair in rows]
    assert names == c.read_json(ROOT/'G3/config.json')['images']
    OUT.mkdir(exist_ok=False)
    c.save_json(OUT/'config.json',dict(images=names,features=FEATURES,threshold=0,
        boundary_weight=3,seed=42,teacher=None,base=c.sha(BASE),mlp=c.sha(RES),
        gain=c.sha(ROOT/'G3/gain.joblib'),pid=c.sha(c.PID),torch=str(torch.__version__)))
    records={k:[] for k in ARMS}
    for n,pair in enumerate(rows,1):
        img,y = c.read(pair)
        data = er.extract(net,c.tensor(img[None]),False)
        boundary = c.bs.fixed_masks(y,3,19)[2].ravel()
        for name in ARMS:
            proposal=propose(data,mlp,tree if name=='Gain' else None)
            x,idx=features(data,proposal)
            gt=y.ravel()[idx]
            ok=gt!=255
            truth=(x[:,1]==gt).astype(np.int8)-(x[:,0]==gt).astype(np.int8)
            weights=np.where(boundary[idx],3.,1.)
            records[name].append((x[ok],truth[ok],weights[ok]))
        if n%50==0:
            print('sampled',n,flush=True)
    for name in ARMS:
        x,y,w = [np.concatenate(items) for items in zip(*records[name])]
        assert np.isfinite(x).all() and x.shape[1]==len(FEATURES)
        print(name, 'train counts',np.bincount(y+1,minlength=3), flush=True)
        model=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=15,learning_rate=.08,
          min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42,
          categorical_features=[0,1])
        model.fit(x,y,sample_weight=w/w.mean())
        f=OUT/(name+'.joblib')
        joblib.dump(model,f)
        assert np.array_equal(model.predict(x[:512]),joblib.load(f).predict(x[:512]))
        c.save_json(OUT/(name+'_train.json'),dict(counts=np.bincount(y+1,minlength=3).tolist(),
                  boundary_count=int((w==3).sum()),total=len(y),hash=c.sha(f)))
    print('TRAINED')

if __name__=='__main__':
    with threadpool_limits(limits=4):
        fit()
