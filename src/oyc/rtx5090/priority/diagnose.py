"""Place in src/oyc at commit 1d3eccd. No retraining. Run .venv/bin/python diagnose_residual.py
Defaults to edge_dev. GT_* rows are offline diagnostics, NEVER model scores.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import edge_residual as er
from e6.gain import ROOT, refine
from e6.evaluate import predictor

def report(out, group, rows, prefix):
    if not rows:
        return
    counts = np.asarray([r[1] for r in rows], dtype=np.int64)
    agg = counts.sum(0)
    def boundary(c):
        i,u = np.split(c[...,43:],2,axis=-1)
        return 100*np.nanmean(i / np.where(u>0,u,np.nan),axis=-1)
    weights=np.random.default_rng(42).multinomial(len(rows),np.full(len(rows),1/len(rows)),size=2000)
    base=boundary(agg[0])
    b0=boundary(weights@counts[:,0])
    table=[]
    for j,name in enumerate(group):
        score=er.scores(agg[j])
        diff=boundary(weights@counts[:,j])-b0
        lo,hi=np.percentile(diff,[2.5,97.5])
        table.append(dict(method=name,gt_diagnostic=int('GT_' in name),n=len(rows),
            delta_boundary_pp=boundary(agg[j])-base,lo_pp=lo,hi_pp=hi,
            net=score['fixed']-score['damaged'],**score))
    er.save_csv(out/(prefix+'.csv'),table)
    print(prefix, 'boundary mIoU difference vs E1 (percentage points)')
    for r in table:
        print(r['method'],round(r['delta_boundary_pp'],5),'net',r['net'])

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--edge',type=Path,default=Path('runs/heads/native_2_ep4.pt'))
    p.add_argument('--ckpt',type=Path,default=Path('runs/res42/train100/epoch4.pt'))
    p.add_argument('--out',type=Path,default=Path('runs/res42/diagnostic150'))
    p.add_argument('--split',choices=['edge_dev','val'],default='edge_dev')
    p.add_argument('--n',type=int,default=0)
    a=p.parse_args()
    er.init()
    cfg=er.read_json(a.ckpt.parent/'config.json')
    if er.sha(er.PID)!=cfg['pid_hash'] or er.sha(a.edge)!=cfg['edge_hash']:
        raise ValueError('Check the PIDNet and Edge weight hashes against training config.')
    a.alpha,a.k,a.lam=(cfg[k] for k in ['alpha','k','lam'])
    net=er.pidnet().eval().requires_grad_(False)
    net.final_layer.load_state_dict(torch.load(a.edge,map_location='cpu',weights_only=True))
    models={}
    state=torch.load(a.ckpt,map_location='cpu',weights_only=True)
    for k in er.NAMES:
        m=er.make_head(k)
        m.load_state_dict(state[k])
        models[k]=m.eval()
    tree=predictor('G3',a.edge)
    assert er.read_json(ROOT/'G3/config.json')['point']==er.sha(a.ckpt)
    pairs=er.files(a.split,a.n,cfg['seed'])
    ids=[pair[0].stem for pair in pairs]
    assert len(set(ids))==len(ids) and not set(ids)&set(cfg['images'])
    assert not set(ids)&set(er.read_json(ROOT/'G3/config.json')['images'])
    a.out.mkdir(parents=True,exist_ok=False)
    er.save_json(a.out/'config.json',dict(images=ids,split=a.split,alpha=a.alpha,k=a.k,lam=a.lam,
        gain_hash=er.sha(ROOT/'G3/gain.joblib'),ckpt_hash=er.sha(a.ckpt),pid_hash=cfg['pid_hash'],edge_hash=cfg['edge_hash'],torch=str(torch.__version__)))
    metric_rows,raw=[],[]
    for ix,(pair,key) in enumerate(zip(pairs,ids)):
        img,gt=er.read(pair)
        data=er.extract(net,er.tensor(img[None]))
        base=data[0].argmax(1)[0].byte().cpu().numpy()
        predictions={}
        for name,m in models.items():
            pack=er.select(data,name,a)
            at=pack[0][0].cpu().numpy()
            val=er.correct(m,pack,img.shape[:2],a.alpha)
            # Only the selected points may change. Keep all other predictions.
            pred=base.copy()
            pred.flat[at]=val.argmax(-1)[0].cpu().numpy()
            mask=np.zeros_like(base,bool)
            mask.flat[at]=True
            predictions[name]=(pred,mask)
        gain_z, gain_mask=refine(data,models['E2'],tree)
        predictions['GainMLP']=(gain_z.argmax(1)[0].byte().cpu().numpy(),gain_mask[0].cpu().numpy())
        assert np.array_equal(predictions['E2'][1],predictions['E3'][1])
        assert np.array_equal(predictions['E4'][1],predictions['E5'][1])
        # GT used from this point onward for scoring and diagnostic rows only.
        fixed=er.bs.fixed_masks(gt,3,19)
        stats={}
        def add(name,pred,mask):
            c=er.bs.stats(base,pred,gt,mask,19,3,fixed)
            stats[name]=c.tolist()
            metric_rows.append(dict(image=key,method=name,gt_diagnostic=int('GT_' in name),
                valid_window_points=int((mask&fixed[1]).sum()),
                true_boundary_points=int((mask&fixed[2]).sum()),**er.scores(c)))
        add('E1',base,np.zeros_like(base,bool))
        for name,(pred,mask) in predictions.items():
            add(name,pred,mask)
            # Accept a correction only if it turns an error into a correct answer.
            clean=np.where((pred==gt)&mask,pred,base)
            add(name+'_GT_keep_fixes',clean,mask)
            if name in ('E2','E4','GainMLP'):
                perfect=np.where(mask&(gt!=255),gt,base)
                add({'E2':'U','E4':'UB','GainMLP':'Gain'}[name]+'_GT_fill',perfect,mask)
        raw.append((key,list(stats.values())))
        if (ix+1)%10==0:
            print('scored',ix+1,flush=True)
    names=list(stats)
    er.save_csv(a.out/'per_image.csv',metric_rows)
    er.save_json(a.out/'counts.json',dict(methods=names,images=raw))
    report(a.out,names,raw,'summary')
    if a.split=='edge_dev' and len(raw)>30:
        report(a.out,names,raw[:30],'pilot30')
        report(a.out,names,raw[30:],'remaining_dev')
if __name__=='__main__':
    main()
