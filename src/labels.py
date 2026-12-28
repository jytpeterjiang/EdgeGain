"""Generate held-out labels and fit both gain trees on all five folds."""
import numpy as np
import joblib
import torch
from train_points import ROOT, prefetch
import edgegain as bg
import gain
import common as c
import edge_residual as er


@torch.no_grad()
def sample(net,head,image,gt):
    data = er.extract(net,c.tensor(image[None]),False)
    # The annotation supplies the training weight in Eq. (3). It never enters
    # the nine predictor features, which must also be available at inference.
    edge = c.bs.fixed_masks(gt,3,19)[2].ravel()
    result = {}
    # Use the same frozen scores and fold MLP for both pools. G3 ranks by U,
    # whereas B ranks by U * (1 + b) before estimating the gain.
    for name,choose in [('G3',gain.candidates),('B',bg.candidates)]:
        pack,x = choose(data)
        ids = pack[0][0].cpu().numpy()
        y = gt.ravel()[ids]
        # Evaluate every proposed edit against its original class at the same pixel.
        # A switch between two incorrect classes contributes zero to the target.
        old = pack[2][0].argmax(1).cpu().numpy()
        new = er.correct(head,pack,gt.shape,.5)[0].argmax(1).cpu().numpy()
        valid = y!=255
        # A fix is +1, a regression is -1 and unchanged correctness is zero.
        target = (new==y).astype(np.int8)-(old==y).astype(np.int8)
        assert len(ids)==8192
        # Drop void labels only after proposing points, preserving the inference-time ranking.
        result[name] = (x[valid],target[valid],edge[ids][valid])
    return result


def collect(net,head,rows,folder,pool):
    manifest = folder/'heldout.json'
    names = [p.stem for p,_ in rows]
    sha = c.sha(folder/'epoch4.pt')
    # Reuse targets only when the same fold head scored the same ordered images.
    if manifest.exists():
        cfg = c.read_json(manifest)
        assert cfg['images']==names and cfg['point']==sha
        return
    records = {'G3':[],'B':[]}
    for i,(image,gt) in enumerate(prefetch(pool,c.read,rows),1):
        for name,row in sample(net,head,image,gt).items():
            records[name].append(row)
        if i%100==0:
            print(folder.name,'heldout',i,flush=True)
    details = {}
    for name,values in records.items():
        # Keep features, signed edits and band flags aligned across variable-length images.
        x,y,edge = [np.concatenate(col) for col in zip(*values)]
        assert np.isfinite(x).all() and x.shape==(len(y),9)
        path = folder/(name+'.npz')
        np.savez(path,x=x,y=y,edge=edge)
        details[name] = dict(valid=len(y),edge=int(edge.sum()),labels=np.bincount(y+1).tolist(),
            sha=c.sha(path),per_image=[len(r[1]) for r in values])
    c.save_json(manifest,dict(images=names,point=sha,details=details))
    print(folder.name,'heldout complete',flush=True)


def fit(rows):
    folds = [ROOT/f'fold{i}' for i in range(1,6)]
    meta = [c.read_json(f/'heldout.json') for f in folds]
    # Each training frame must supply targets exactly once, from its held-out fold.
    images = [img for m in meta for img in m['images']]
    assert len(images)==len(set(images))==2825 and set(images)=={p.stem for p,_ in rows}
    for name in ['G3','B']:
        folder = ROOT/name
        folder.mkdir(exist_ok=True)
        file = folder/'gain.joblib'
        if (folder/'config.json').exists():
            assert c.read_json(folder/'config.json')['gain_hash']==c.sha(file)
            continue
        sets = []
        for f,m in zip(folds,meta):
            path = f/(name+'.npz')
            assert c.sha(path)==m['details'][name]['sha']
            with np.load(path) as z:
                sets.append((z['x'],z['y'],z['edge']))
        x,y,edge = [np.concatenate(col) for col in zip(*sets)]
        del sets
        # Triple rewards and penalties on the annotated band only for EdgeGain.
        target = y if name=='G3' else y*np.where(edge,3,1)
        print('fitting',name,len(y),flush=True)
        # Squared loss estimates the conditional mean of the signed target.
        # The last two features are class IDs, so treat them as unordered categories.
        tree = gain.HistGradientBoostingRegressor(loss='squared_error',max_iter=60,
            max_leaf_nodes=15,learning_rate=.08,min_samples_leaf=40,
            l2_regularization=1.,early_stopping=False,random_state=42,
            categorical_features=[7,8],verbose=1)
        tree.fit(x,target)
        joblib.dump(tree,file)
        assert np.array_equal(tree.predict(x[:8192]),joblib.load(file).predict(x[:8192]))
        c.save_json(folder/'config.json',dict(images=images,features=gain.FEATURES,
            seed=42,head=c.sha(gain.BASE),fold_points=[m['point'] for m in meta],
            candidate_k=8192,budget=2048,threshold=0,alpha=.5,
            candidate='U' if name=='G3' else 'U*(1+B)',edge_weight=1 if name=='G3' else 3,
            valid=len(y),edge=int(edge.sum()),labels=np.bincount(y+1).tolist(),gain_hash=c.sha(file)))
        print('fit complete',name,flush=True)
        del tree,x,y,edge,target
