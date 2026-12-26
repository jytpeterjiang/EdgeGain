"""Train on selected blocks from edge_train. Never load validation labels for fitting."""
from pathlib import Path
import random, sys, json
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from common import init, pairs, pidnet, segformer, read, save_csv, save_json, sha, PID, SEG
from compare import low_pass, select, tiles, refine
import boundary_selector as bs

FEATURES = ['n','entropy_mean','entropy_std','entropy_max','boundary_fraction'] + [
    f'class_{i}' for i in range(19)]

def splits():
    rng = random.Random(42)
    groups = {s:rng.sample(pairs(s), n) for s,n in [('edge_train',100),('edge_dev',30)]}
    groups['val100'] = pairs('val100')
    assert len({p.stem for files in groups.values() for p,_ in files}) == 230
    return groups

def inputs(low, entropy, mask, coords):
    boundary = bs.band(low,1)
    rows = []
    for y,x in coords:
        sl = np.s_[y:y+256,x:x+256]
        sel = mask[sl]
        u = entropy[sl][sel]
        hist = np.bincount(low[sl][sel],minlength=19)/len(u)
        rows.append([len(u),u.mean(),u.std(),u.max(),boundary[sl][sel].mean(),*hist])
    return np.asarray(rows,dtype=np.float64).reshape(-1,len(FEATURES))

def gain(low, pred, gt, sel):
    return int((pred[sel]==gt[sel]).sum() - (low[sel]==gt[sel]).sum())

def actions(models, X):
    if not len(X):
        return np.empty(0,dtype=int)
    gains = np.stack([m.predict(X) for m in models],1)
    return np.where(gains.max(1)>0,1+gains.argmax(1),0)

def execute(img, low, mask, coords, action, pid, seg):
    out, used = low.copy(), np.zeros_like(mask)
    for key,net in [(1,pid),(2,seg)]:
        loc = [c for c,a in zip(coords,action,strict=True) if a==key]
        if not loc:
            continue
        pred = refine(img,low,mask,loc,net,key==2,32,8)
        for y,x in loc:
            sl = np.s_[y:y+256,x:x+256]
            out[sl] = pred[sl]
            used[sl] = mask[sl]
    return out,used

def fit(rows):
    valid = [r for r in rows if int(r['valid'])>0]
    X = np.array([[float(r[k]) for k in FEATURES] for r in valid])
    return [HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,learning_rate=.05,
        random_state=42,early_stopping=False).fit(X,[int(r[k]) for r in valid])
        for k in ['pid','seg']]

@torch.inference_mode()
def train(root):
    import joblib
    root.mkdir(parents=True,exist_ok=False)
    init()
    pid,seg = pidnet(),segformer()
    groups = splits()
    save_json(root/'split.json',{k:[p.stem for p,_ in files] for k,files in groups.items()})
    save_json(root/'route_config.json',dict(seed=42,features=FEATURES,pid=sha(PID),
        seg=sha(SEG/'pytorch_model.bin'),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        max_iter=100,max_leaf_nodes=15,learning_rate=.05,early_stopping=False))
    rows = []
    for i,pair in enumerate(groups['edge_train']):
        img,gt = read(pair)
        low,u = low_pass(img,pid)
        mask = select(low,u)
        coords = tiles(mask)
        X = inputs(low,u,mask,coords)
        a = refine(img,low,mask,coords,pid,False,32,8)
        b = refine(img,low,mask,coords,seg,True,32,8)
        if i==0:
            for key,expected in enumerate([low,a,b]):
                result,_ = execute(img,low,mask,coords,[key]*len(coords),pid,seg)
                assert np.array_equal(result,expected)
            print('forced actions agree with low, pid32 and seg32')
        for (y,x),row in zip(coords,X,strict=True):
            sl = np.s_[y:y+256,x:x+256]
            valid = mask[sl] & (gt[sl]!=255)
            rows.append(dict(image=pair[0].stem,y=y,x=x,**dict(zip(FEATURES,row)),
                valid=int(valid.sum()),pid=gain(low[sl],a[sl],gt[sl],valid),
                seg=gain(low[sl],b[sl],gt[sl],valid)))
        if (i+1)%10==0:
            print(i+1,len(rows),flush=True)
    save_csv(root/'route_train.csv',rows)
    models=fit(rows)
    joblib.dump(models,root/'router.pkl')
    print('TRAINED',len(rows))

if __name__=='__main__':
    with threadpool_limits(limits=4):
        train(Path(sys.argv[1]))
