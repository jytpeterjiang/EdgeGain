"""Repeat the eight principal methods on the same images and audit old results."""
import time
import numpy as np
import torch
import joblib
import cv2
from threadpoolctl import threadpool_limits
import common as c
import edge_residual as er
from e6 import gain
from e6.evaluate import predictor,totals
from post.evaluate import metrics
from boundary_gain import experiment as bg
from full_train.train import ROOT,split

METHODS = ['E0','E1','E2','G3','B','E2_full','G3_full','B_full']


def models():
    official = c.pidnet().eval().requires_grad_(False)
    net,old = gain.load_models(gain.BASE)
    new = er.make_head('E2')
    checkpoint = ROOT/'final/epoch4.pt'
    new.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['E2'])
    new.eval().requires_grad_(False)
    trees = {'G3':predictor('G3',gain.BASE)}
    for name,folder in [('B',bg.OUT/'B'),('G3_full',ROOT/'G3'),('B_full',ROOT/'B')]:
        file = folder/'gain.joblib'
        cfg = c.read_json(folder/'config.json')
        assert cfg['gain_hash']==c.sha(file) and cfg['head']==c.sha(gain.BASE)
        trees[name] = joblib.load(file)
    return official,net,old,new,trees


@torch.no_grad()
def evaluate():
    official,net,old,new,trees = models()
    rows = er.files('val',0,42)
    names = [p.stem for p,_ in rows]
    assert len(set(names))==500
    prev = bg.OUT/'val500'
    manifest = c.read_json(prev/'manifest.json')
    assert names==manifest['images']
    assert all(c.sha(p)==h for p,h in {**manifest['hashes'],**manifest['new_hashes']}.items())
    baseline = c.read_json(prev/'counts.json')
    original = c.read_json('runs/context42/expand500_val/counts.json')
    assert names==c.read_json('runs/context42/expand500_val/config.json')['images']
    baseline['E0'] = original['E0']
    assert not set(names)&set(c.read_json(ROOT/'final/config.json')['images'])
    out = ROOT/'val500'
    out.mkdir(exist_ok=False)
    records,counts = [],{m:[] for m in METHODS}
    five = {r['image'] for r in c.read_json('e6/frozen_five.json')['entries']}
    for i in range(-3,len(rows)):
        img,y = c.read(rows[max(i,0)])
        outputs = {}
        j = i%len(METHODS)
        for name in METHODS[j:]+METHODS[:j]:
            er.sync()
            start = time.perf_counter()
            model = official if name=='E0' else net
            point = new if name.endswith('_full') else old
            pred,mask = bg.infer(img,model,point,trees.get(name),name.split('_')[0].replace('E0','E1'))
            er.sync()
            outputs[name] = (pred,mask,(time.perf_counter()-start)*1000)
        if i<0:
            continue
        fixed = c.bs.fixed_masks(y,3,19)
        raw = outputs['E1'][0]
        inner = cv2.erode((y==3).astype(np.uint8),np.ones((9,9),np.uint8),
                          borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        for name in METHODS:
            pred,mask,ms = outputs[name]
            base = pred if name=='E0' else raw
            assert np.array_equal(pred[~mask],base[~mask])
            assert mask.sum()<=2048
            arr,edge = metrics(base,pred,y,mask,fixed)
            if name in baseline:
                assert np.array_equal(arr,baseline[name][i]),(name,i)
            counts[name].append(arr.tolist())
            records.append(dict(image=names[i],method=name,ms=ms,**totals(arr),**edge,
                edge_wrong=int((fixed[2] & (base!=y)).sum()),
                edge_wrong_selected=int((fixed[2] & (base!=y) & mask).sum()),
                inner=int(inner.sum()),inner_error=int((inner & (pred!=3)).sum()),
                five=names[i].removesuffix('_leftImg8bit') in five))
        if (i+1)%25==0:
            print('val500',i+1,flush=True)
        if (i+1)%100==0:
            c.save_json(out/'partial.json',dict(counts=counts,records=records))
    summary = []
    for name in METHODS:
        subset = [r for r in records if r['method']==name]
        row = dict(method=name,n=len(rows),**totals(np.sum(counts[name],axis=0)))
        for key in ('selected_edge','edge_fixed','edge_damaged','edge_wrong','edge_wrong_selected','inner','inner_error'):
            row[key] = sum(r[key] for r in subset)
        f,d = row['edge_fixed'],row['edge_damaged']
        times = [r['ms'] for r in subset]
        row.update(edge_net=f-d,edge_precision=f/(f+d) if f+d else None,
            edge_hit=row['selected_edge']/row['selected'] if row['selected'] else None,
            edge_repair=f/row['edge_wrong_selected'] if row['edge_wrong_selected'] else None,
            edge_recall=f/row['edge_wrong'],avg_k=row['selected']/len(rows),
            inner_error_rate=row['inner_error']/row['inner'],
            median_ms=float(np.median(times)),p90_ms=float(np.percentile(times,90)))
        summary.append(row)
        print(name,row['mIoU'],row['boundary_mIoU'],row['edge_net'],flush=True)
    c.save_csv(out/'summary.csv',summary)
    c.save_csv(out/'per_image.csv',records)
    c.save_json(out/'counts.json',counts)
    c.save_json(out/'manifest.json',dict(images=names,split='val',hashes=manifest['hashes'],
        new_hashes={str(p):c.sha(p) for p in [ROOT/'final/epoch4.pt',*ROOT.glob('*/gain.joblib')]}))
    (out/'partial.json').unlink()
    print('EVAL_COMPLETE',flush=True)


if __name__=='__main__':
    c.init()
    with threadpool_limits(limits=4):
        evaluate()
