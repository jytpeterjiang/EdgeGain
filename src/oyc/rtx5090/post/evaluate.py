"""Paired comparison on identical predictions, with matched selection and ground truth."""
import time
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import common as c
import edge_residual as er
from e6.evaluate import totals
from post.gate import models, propose, decide, ARMS, OUT, ROOT


def inference(data, mlp, tree, gate):
    er.sync()
    t = time.perf_counter()
    pack = propose(data,mlp,tree)
    ids,_,updated,_ = pack
    idx = ids.cpu().numpy()
    preds = updated.argmax(1).cpu().numpy()
    er.sync()
    end = time.perf_counter()
    changed,accepted = decide(data,pack,gate)
    er.sync()
    elapsed = (time.perf_counter()-end)*1000
    return idx,preds,changed,accepted,(end-t)*1000,elapsed


def metrics(raw, pred, y, selected, fixed):
    counts = c.bs.stats(raw,pred,y,selected,19,3,fixed)
    assert counts[3]-counts[4]==int((pred==y).sum())-int((raw==y).sum())
    edge=fixed[2]
    good=(pred==y)
    old=(raw==y)
    return counts,dict(edge_fixed=int((edge & good & ~old).sum()),
                       edge_damaged=int((edge & ~good & old).sum()),
                       selected_edge=int((edge & selected).sum()))


@torch.no_grad()
def evaluate(split, folder, net, mlp, tree, gates):
    rows = er.files(split,0,42)
    ref = c.read_json(ROOT/folder/'counts.json')
    images = [p[0].stem for p in rows]
    assert images == c.read_json(ROOT/folder/'manifest.json')['images']
    assert not set(images)&set(c.read_json(OUT/'config.json')['images'])
    output=OUT/folder
    output.mkdir(exist_ok=False)
    records=[]
    counts={k:[] for k in ['E1','E2','E2_post','Gain','Gain_post']}
    for n in range(-3,len(rows)):
        pair = rows[max(0,n)]
        img,y=c.read(pair)
        er.sync()
        start=time.perf_counter()
        data=er.extract(net,c.tensor(img[None]),False)
        base=data[0].argmax(1)[0].byte().cpu().numpy()
        er.sync()
        base_ms=(time.perf_counter()-start)*1000
        proposals={k:inference(data,mlp,tree if k=='Gain' else None,gates[k])
                   for k in (ARMS if n%2==0 else ARMS[::-1])}
        if n<0:
            continue
        fixed = c.bs.fixed_masks(y,3,19)
        a=c.bs.stats(base,base,y,np.zeros_like(y,bool),19,3,fixed)
        assert np.array_equal(a,ref['G1'][n])
        counts['E1'].append(a.tolist())
        for method in ARMS:
            ids,preds,changed,accepted,mlp_ms,gate_ms=proposals[method]
            pred=base.copy()
            pred.flat[ids]=preds
            assert np.array_equal(np.sort(changed),np.flatnonzero(base!=pred))
            selected=np.zeros_like(y,dtype=bool)
            selected.flat[ids]=True
            final=base.copy()
            final.flat[accepted]=pred.flat[accepted]
            assert np.isin(accepted,changed).all()
            for name, result in [(method,pred),(method+'_post',final)]:
                arr,edge=metrics(base,result,y,selected,fixed)
                if name==method:
                    assert np.array_equal(arr,ref['G2' if name=='E2' else 'G3'][n]),(name,n)
                counts[name].append(arr.tolist())
                records.append(dict(method=name,image=images[n],**totals(arr),**edge,
                    accepted=int((result!=base).sum()),attempted=len(changed),
                    gate_ms=gate_ms if name.endswith('_post') else 0,
                    ms=base_ms+mlp_ms+(gate_ms if name.endswith('_post') else 0)))
        if (n+1)%25==0:
            print(folder,n+1,flush=True)
    summary=[]
    for name in counts:
        subset=[r for r in records if r['method']==name]
        row=dict(method=name,n=len(rows),**totals(np.sum(counts[name],0)))
        for k in ('selected_edge','edge_fixed','edge_damaged','accepted','attempted'):
            row[k]=sum(r[k] for r in subset)
        for k in ('gate_ms','ms'):
            row['median_'+k]=float(np.median([r[k] for r in subset])) if subset else None
        summary.append(row)
        print(folder,name,row['mIoU'],row['boundary_mIoU'],row['net'],row['edge_fixed'],row['edge_damaged'],flush=True)
    c.save_csv(output/'summary.csv',summary)
    c.save_csv(output/'per_image.csv',records)
    c.save_json(output/'counts.json',counts)
    c.save_json(output/'images.json',images)
    print(folder,'BASELINE_VERIFIED',flush=True)


def run():
    net, mlp, tree=models()
    gates={k:joblib.load(OUT/(k+'.joblib')) for k in ARMS}
    for k in ARMS:
        assert c.sha(OUT/(k+'.joblib'))==c.read_json(OUT/(k+'_train.json'))['hash']
    for split,folder in [('edge_dev','dev150'),('val','val500')]:
        evaluate(split,folder,net,mlp,tree,gates)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        run()
