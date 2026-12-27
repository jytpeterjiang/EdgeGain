import argparse, random, time, shutil
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import common as c
import train_heads as h

SEEDS = (42, 43)
TRAIN = {'ohem': 0, 'mid': 1, 'edge': 2, 'semantic': 2}
LABELS = dict(official='官方 PIDNet-S', ohem='普通微调', mid='边界权重 1',
              edge='边界权重 2', semantic='边界权重 2 加语义聚合微调',
              mean='普通平滑', protected='D 分支保护平滑')
PAIRS = [('edge','official'),('ohem','official'),('edge','ohem'),
         ('mid','edge'),('semantic','edge'),('mean','edge'),
         ('protected','edge'),('protected','mean'),
         ('mid','official'),('semantic','official'),('protected','official')]
COLS = ['full','boundary','thin_boundary','wall','fence','bus','inner_error']
DEVICE = c.DEVICE

def setup(key):
    m = c.pidnet().eval().requires_grad_(False)
    m.final_layer.requires_grad_(True)
    groups = [dict(params=list(m.final_layer.parameters()), base=1e-3)]
    if key == 'semantic':
        m.spp.requires_grad_(True)
        groups.append(dict(params=list(m.spp.parameters()), base=1e-4))
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n == 150419 + 712384*(key == 'semantic'), n
    opt = torch.optim.SGD(groups, lr=.001, momentum=.9, weight_decay=.0005, nesterov=True)
    return m, opt

def fit(key, seed, rows, out, smoke):
    path = out / (key+'.pt')
    if path.exists():
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    m, opt = setup(key)
    if smoke:
        loader = [(torch.randint(256,(2,128,256,3),dtype=torch.uint8),
                   torch.randint(19,(2,128,256)))]
    else:
        loader = DataLoader(h.Crops(rows),batch_size=4,shuffle=True,drop_last=True,
                            generator=torch.Generator().manual_seed(seed),
                            num_workers=4,pin_memory=True)
    epochs = 1 if smoke else 4
    cw = torch.tensor(h.CLASS_W,device=DEVICE)
    bn = {k:v.clone() for k,v in m.named_buffers()}
    log = []
    start = time.monotonic()
    for ep in range(epochs):
        total = 0.
        for i,(img,y) in enumerate(loader):
            x = c.tensor(img.numpy())
            y = y.to(DEVICE).long()
            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:
                group['lr'] = group['base']*(1-(ep*len(loader)+i)/(epochs*len(loader)))**.9
            z = m(x)[1]
            loss = h.objective(z,y,cw,h.gt_band(y),TRAIN[key])
            if not torch.isfinite(loss):
                raise RuntimeError((key,ep,i,'nonfinite'))
            loss.backward()
            if ep == i == 0:
                for group in opt.param_groups:
                    assert any(p.grad is not None and p.grad.abs().max().item()>0 for p in group['params'])
                assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
            opt.step()
            total += loss.item()
            if i%200 == 0:
                print(seed,key,ep+1,i,len(loader),round(loss.item(),5),flush=True)
        assert all(torch.equal(bn[k],v) for k,v in m.named_buffers())
        log.append(dict(epoch=ep+1,steps=len(loader),loss=total/len(loader),
                        elapsed=time.monotonic()-start))
        c.save_json(out/(key+'_train.json'),log)
    tmp = path.with_suffix('.tmp')
    torch.save(m.state_dict(),tmp)
    tmp.replace(path)

def smooth(z,b):
    p = z.softmax(1)
    # 两次可分离平均与 15×15 等权均值相同。图像外不补零计数。
    q = F.avg_pool2d(p,(1,15),1,(0,7),count_include_pad=False)
    q = F.avg_pool2d(q,(15,1),1,(7,0),count_include_pad=False)
    d = F.max_pool2d(b.sigmoid(),15,1,7)
    a = .5*(1-d)*(d < .5)
    raw = z.argmax(1)
    plain = (p+.5*(q-p)).argmax(1)
    guarded = torch.where(d[:,0]>=.5,raw,(p+a*(q-p)).argmax(1))
    return plain,guarded,d[:,0]>=.5

def cpu(a):
    return a[0].byte().cpu().numpy()

@torch.inference_mode()
def evaluate(rows,out,smoke,ckpts):
    models = {'official':c.pidnet().eval()}
    for k in TRAIN:
        m = c.pidnet().eval()
        m.load_state_dict(torch.load(ckpts/(k+'.pt'),map_location='cpu',weights_only=True))
        models[k] = m
    data = {k:[] for k in LABELS}
    records = []
    for i,pair in enumerate(rows):
        if smoke:
            im = np.random.default_rng(i).integers(0,256,(128,256,3),dtype=np.uint8)
            y = np.zeros((128,256),np.uint8)
            y[12:100,10:128] = 3
            y[:,200:] = 5
            y[:4] = 255
            name = 'synthetic'+str(i)
        else:
            im,y = c.read(pair)
            name = pair[0].stem
        x = c.tensor(im[None])
        pred = {}
        for k,m in models.items():
            _,z,b = m(x)
            z = c.up(z,y.shape)
            pred[k] = cpu(z.argmax(1))
            if k == 'edge':
                plain,guarded,mask = smooth(z,c.up(b,y.shape))
                pred['mean'],pred['protected'],guard = cpu(plain),cpu(guarded),cpu(mask).astype(bool)
                assert np.array_equal(pred['protected'][guard],pred['edge'][guard])
            del z,b
        fixed = c.bs.fixed_masks(y,3,19)
        inner = cv2.erode((y==3).astype('uint8'),np.ones((9,9),np.uint8),
                          borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        base = pred['edge']
        off = pred['official']
        newerr = inner & (off==3) & (base!=3)
        local = cv2.boxFilter((base==3).astype('float32'),-1,(15,15),borderType=cv2.BORDER_CONSTANT)
        for k,o in pred.items():
            arr = c.bs.stats(base,o,y,base!=o,19,3,fixed)
            bad = inner & (o!=3)
            data[k].append([*arr.tolist(),int(bad.sum()),int(inner.sum())])
            records.append(dict(image=name,model=k,inner=int(inner.sum()),wrong=int(bad.sum()),
                to_building=int((inner & (o==2)).sum()),to_vegetation=int((inner & (o==8)).sum()),
                damaged_vs_official=int((bad & (off==3)).sum()),
                repaired_vs_official=int((inner & (off!=3) & (o==3)).sum()),
                lost_vs_edge=int((bad & (base==3)).sum()),
                fixed_vs_edge=int((inner & (base!=3) & (o==3)).sum()),
                new_error_recovered=int((newerr & (o==3)).sum()),
                new_error_local_wall_majority=int((newerr & (local>.5)).sum()),
                new_error_protected=int((newerr & guard).sum()),
                protected_pixels=int(guard.sum()),pixels=y.size,
                changed_vs_edge=int(arr[2]),fixed_all_vs_edge=int(arr[3]),lost_all_vs_edge=int(arr[4])))
        if i%50==0:
            print(out,i,len(rows),flush=True)
    c.save_csv(out/'pixels.csv',records)
    c.save_json(out/'counts.json',data)
    return {k:np.array(v,dtype=np.float64) for k,v in data.items()}

def score(t):
    def div(x,y):
        return np.divide(x,y,out=np.full_like(x,np.nan),where=y>0)
    a,b,d,e = np.split(t[...,5:81],4,axis=-1)
    full,edge = div(a,b),div(d,e)
    return 100*np.stack([np.nanmean(full,-1),np.nanmean(edge,-1),
        np.nanmean(edge[...,5:8],-1),full[...,3],full[...,4],full[...,15],
        div(t[...,81],t[...,82])],axis=-1)

def summarize(out,runs,smoke):
    n = len(runs[0]['edge'])
    weights = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=20 if smoke else 2000)
    points,rep = {},{}
    rows,paired = [],[]
    for k in LABELS:
        samples = [r[k] for r in runs]
        vals = [score(a.sum(0)) for a in samples]
        for seed,v in zip(SEEDS,vals):
            rows.append(dict(seed=seed,model=k,**dict(zip(COLS,v))))
        points[k] = np.mean(vals,axis=0)
        rows.append(dict(seed='avg',model=k,**dict(zip(COLS,points[k]))))
        rep[k] = np.mean([score(weights@a) for a in samples],axis=0)
    if not smoke:
        assert np.allclose(points['official'][:2],[78.75813,25.16903],atol=.01,rtol=0) or out.name=='dev'
    for k,ref in PAIRS:
        delta = points[k]-points[ref]
        for i,col in enumerate(COLS):
            diff = rep[k][:,i]-rep[ref][:,i]
            valid = diff[np.isfinite(diff)]
            lo,hi = np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
            paired.append(dict(model=k,reference=ref,metric=col,delta_pp=delta[i],
                               low=lo,high=hi,valid_resamples=len(valid)))
    c.save_csv(out/'scores.csv',rows)
    c.save_csv(out/'paired.csv',paired)
    table = ['# '+out.name+' / '+str(n)+' images','',
             '| 模型 | 全图 | 边缘 | 细类边缘 | 墙 | 栅栏 | 公交车 | 墙内错误率 ↓ |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in points.items():
        table.append('| '+LABELS[k]+' | '+' | '.join(f'{x:.5f}' for x in v)+' |')
    (out/'summary.md').write_text('\n'.join(table)+'\n',encoding='utf-8')
    print('\n'.join(table),flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true')
    args = ap.parse_args()
    c.init()
    root = args.out
    smoke = args.smoke
    digest = c.sha(c.PID)
    assert digest == 'b51aa935bdb64a0779d776f38267fd49f7cce59413910abbbf0a74934b3d7c01', digest
    if smoke:
        train,dev,val = [],[None,None],[]
    else:
        assert DEVICE=='cuda', '正式训练需要 CUDA'
        train,dev,val = [c.pairs(k) for k in ('edge_train','edge_dev','val')]
        assert [len(x) for x in (train,dev,val)]==[2825,150,500]
        assert len(set(p.stem for p,_ in train+dev+val))==3475
    meta = dict(smoke=smoke,pid=digest,seeds=list(SEEDS),torch=str(torch.__version__),
                code=[c.sha(Path(p)) for p in (__file__,h.__file__,c.__file__,c.bs.__file__)],
                images={k:[p.stem for p,_ in s] for k,s in
                        [('train',train),('dev',dev),('val',val)]} if not smoke else {})
    config = root/'config.json'
    if config.exists():
        assert c.read_json(config)==meta,'配置变化，请换新输出目录'
    else:
        root.mkdir(parents=True,exist_ok=False)
        c.save_json(config,meta)
        shutil.copyfile(__file__,root/'source.py')
    for seed in SEEDS:
        folder = root/str(seed)
        folder.mkdir(exist_ok=True)
        for key in TRAIN:
            fit(key,seed,train,folder,smoke)
    for split,rows in [('dev',dev),('val',val)]:
        if not rows:
            continue
        d = root/split
        d.mkdir(exist_ok=True)
        runs = []
        for seed in SEEDS:
            target = d/str(seed)
            target.mkdir(exist_ok=True)
            runs.append(evaluate(rows,target,smoke,root/str(seed)))
        summarize(d,runs,smoke)
    print('SMOKE_OK' if smoke else 'FINAL_OK')

if __name__=='__main__':
    main()
