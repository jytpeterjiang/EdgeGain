"""End-to-end batch-one timings and paired diagnostics on the fixed pilot splits."""
import argparse, csv, time, platform
from pathlib import Path
import numpy as np
import torch
import sklearn, transformers
from threadpoolctl import threadpool_limits
from common import init, pidnet, segformer, read, tensor, scores, up, bs, save_csv, save_json, read_json, sha
from compare import low_pass, select, tiles, refine
from pilot_route import splits, inputs, actions, execute, gain, fit
from pilot_train import heads
from pilot_models import extract, points, targets, global_pass, fusion_predict

METHODS=['Base','Edge','Low','R0','R1','R2','P0b','P1','P2','C1','C2','C3']

def predict(name,img,pid,edge,seg,models,router):
    shape=img.shape[:2]
    if name in ['Base','Edge']:
        m=pid if name=='Base' else edge
        z=up(m(tensor(img[None]))[1],shape)
    elif name.startswith('P'):
        fine,z=extract(pid,tensor(img[None]))
        z,trace=points(models.get(name),fine,z,shape)
        return z.argmax(1)[0].byte().cpu().numpy(),None,trace
    elif name.startswith('C'):
        low,mask,coords,g=global_pass(img,pid)
        return fusion_predict(img,low,mask,coords,g,models[name]),mask,len(coords)
    else:
        low,u=low_pass(img,pid)
        if name=='Low':
            return low,None,None
        mask=select(low,u)
        coords=tiles(mask)
        if name=='R2':
            a=actions(router,inputs(low,u,mask,coords))
            pred,used=execute(img,low,mask,coords,a,pid,seg)
            return pred,used,a
        net=pid if name=='R0' else seg
        return refine(img,low,mask,coords,net,name=='R1',32,8),mask,len(coords)
    return z.argmax(1)[0].byte().cpu().numpy(),None,None

def summarize_routes(rows):
    p,s,a=(np.array([r[k] for r in rows]) for k in ['pid','seg','action'])
    best=np.maximum(p,s)
    return dict(tiles=len(rows),skip=int((a==0).sum()),pid=int((a==1).sum()),seg=int((a==2).sum()),
        pid_net=int(p.sum()),seg_net=int(s.sum()),chosen_net=int(np.choose(a,[0,p,s]).sum()),
        oracle_forced=int(best.sum()),oracle_with_skip=int(best.clip(0).sum()),
        missed_on_skip=int(best[a==0].clip(0).sum()))

def evaluate(out,files,nets,diagnose):
    out.mkdir(exist_ok=True)
    rows,route,stages,totals,raw=[],[],[],{},{}
    for pair in files[:3]:
        img,_=read(pair)
        for name in METHODS:
            predict(name,img,*nets)
    if diagnose:
        previous=global_pass(read(files[-1])[0],nets[0])[-1]
    for i,pair in enumerate(files):
        img,gt=read(pair)
        key=pair[0].stem
        raw[key]={}
        outputs={}
        j=i%len(METHODS)
        for name in METHODS[j:]+METHODS[:j]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            pred,mask,extra=predict(name,img,*nets)
            torch.cuda.synchronize()
            ms=(time.perf_counter()-start)*1000
            peak=torch.cuda.max_memory_allocated()/2**20
            outputs[name]=(pred,mask,extra,ms,peak)
        low=outputs['Low'][0]
        sel=outputs['R0'][1]
        coords=tiles(sel)
        a=outputs['R2'][2]
        # Only here, after every timed method has finished, look at GT and both branches.
        for (y,x),choice in zip(coords,a,strict=True):
            sl=np.s_[y:y+256,x:x+256]
            valid=sel[sl] & (gt[sl]!=255)
            route.append(dict(image=key,y=y,x=x,action=int(choice),selected=int(sel[sl].sum()),
                valid=int(valid.sum()),pid=gain(low[sl],outputs['R0'][0][sl],gt[sl],valid),
                seg=gain(low[sl],outputs['R1'][0][sl],gt[sl],valid)))
        if diagnose:
            _,_,_,g=global_pass(img,nets[0])
            wrong=fusion_predict(img,low,sel,coords,previous,nets[3]['C3'])
            outputs['C3_swap']=(wrong,sel,len(coords),None,None)
            previous=g
        fixed=bs.fixed_masks(gt,3,19)
        for name,(pred,mask,extra,ms,peak) in outputs.items():
            base,blocks,npoints=pred,0,0
            if name.startswith(('R','C')):
                base=low
                assert np.array_equal(pred[~mask],low[~mask])
                if name!='R2':
                    assert np.array_equal(mask,sel)
                blocks=int(np.count_nonzero(extra)) if name=='R2' else extra
                npoints=int(mask.sum())
            elif name in ['P1','P2']:
                base=outputs['P0b'][0]
                mask=np.ones_like(sel)
                for d,(grid,before,after,length) in enumerate(extra):
                    t=targets(torch.from_numpy(gt).cuda()[None],grid)
                    valid=t!=255
                    old,new=before.argmax(-1)==t,after.argmax(-1)==t
                    npoints+=t.numel()
                    stages.append(dict(image=key,method=name,stage=d+1,points=t.numel(),
                        valid=int(valid.sum()),fixed=int((valid & new & ~old).sum()),
                        damaged=int((valid & old & ~new).sum()),
                        groups=None if length is None else len(length),
                        singletons=None if length is None else int((length==1).sum())))
            if mask is None:
                mask=np.zeros_like(sel)
            counts=bs.stats(base,pred,gt,mask,19,3,fixed)
            if name in ['P1','P2']:
                # Whole-map changes propagate outside the points through interpolation.
                counts[:2]=0
            raw[key][name]=counts.tolist()
            totals[name]=totals.get(name,0)+counts
            rows.append(dict(image=key,method=name,ms=ms,peak_MiB=peak,tiles=blocks,
                             points=npoints,**scores(counts)))
        if (i+1)%10==0:
            print(out.name,i+1,flush=True)
    summary=[]
    for name in METHODS+(['C3_swap'] if diagnose else []):
        subset=[r for r in rows if r['method']==name]
        ms=[r['ms'] for r in subset if r['ms'] is not None]
        summary.append(dict(method=name,n=len(subset),**scores(totals[name]),
            median_ms=np.median(ms) if ms else None,p90_ms=np.percentile(ms,90) if ms else None,
            peak_MiB=max(r['peak_MiB'] for r in subset) if ms else None,
            avg_tiles=np.mean([r['tiles'] for r in subset]),avg_points=np.mean([r['points'] for r in subset])))
    save_csv(out/'summary.csv',summary)
    save_csv(out/'per_image.csv',rows)
    save_csv(out/'route_actions.csv',route)
    save_csv(out/'stages.csv',stages)
    save_json(out/'counts.json',raw)
    save_json(out/'oracle.json',summarize_routes(route))
    print(out.name,[(r['method'],round(r['boundary_mIoU']*100,3)) for r in summary])

@torch.inference_mode()
def main(root,edge_path):
    init()
    pid,edge,seg=pidnet(),pidnet(),segformer()
    edge.final_layer.load_state_dict(torch.load(edge_path,map_location='cpu',weights_only=True))
    models=heads()
    ckpt=root/'heads4.pt'
    state=torch.load(ckpt,map_location='cpu',weights_only=True)
    for k,m in models.items():
        m.load_state_dict(state[k])
        m.eval()
    with (root/'route_train.csv').open(encoding='utf-8-sig') as f:
        router=fit(list(csv.DictReader(f)))
    groups=splits()
    assert read_json(root/'split.json')=={k:[p.stem for p,_ in files] for k,files in groups.items()}
    save_json(root/'eval_config.json',dict(torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),sklearn=sklearn.__version__,transformers=transformers.__version__,
        python=platform.python_version(),numpy=np.__version__,edge_sha256=sha(edge_path),
        heads_sha256=sha(ckpt),warmup=3,batch=1,tile_batch=8,fp='float32',eval_band_radius=3))
    for split in ['edge_dev','val100']:
        evaluate(root/split,groups[split],(pid,edge,seg,models,router),split=='edge_dev')
    print('DONE')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--edge',type=Path,default=Path('runs/heads/native_2_ep4.pt'))
    args=p.parse_args()
    with threadpool_limits(limits=4):
        main(args.root,args.edge)
