"""Run from src/oyc of DLCV_Project oyc @ dcb24aa. See accompanying guide."""
import argparse, copy, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import (init, pidnet, tensor, read, pairs, up, scores, save_csv, save_json,
                    read_json, bs, sha, PID, DEVICE)
import common
from pilot_models import PointHead, xy_grid

NAMES = ('E2','E3','E4','E5')

def make_head(name):
    m = PointHead(name != 'E2')
    if name == 'E5':
        # Extra D channels start at zero contribution, matching E4.
        old = m.project
        m.project = nn.Linear(53+64,64)
        with torch.no_grad():
            m.project.weight.zero_()
            m.project.weight[:,:53].copy_(old.weight)
            m.project.bias.copy_(old.bias)
    out = m.mlp[-1] if name == 'E2' else m.fc
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    return m.to(DEVICE)

@torch.no_grad()
def extract(net,x,need_d=True):
    cache = {}
    def fine_hook(m,ins,out):
        cache['fine'] = out.detach().clone()
    def d_hook(m,ins):
        cache['d'] = ins[0].detach().clone()
    handles = [net.layer1.register_forward_hook(fine_hook)]
    if need_d:
        handles.append(net.seghead_d.register_forward_pre_hook(d_hook))
    try:
        _,z,b = net(x)
    finally:
        for h in handles:
            h.remove()
    assert cache['fine'].shape[1]==32 and b.shape[1]==1
    if need_d:
        assert cache['d'].shape[1]==64
    return up(z,x.shape[-2:]),cache['fine'],b,cache.get('d')

@torch.no_grad()
def select(data,name,a):
    z,fine,b,d = data
    B,C,H,W = z.shape
    assert H%64==W%64==0 and C==19
    k = min(H*W,max(1,round(a.k*H*W/(1024*2048))))
    top = z.softmax(1).topk(2,dim=1).values
    score = 1-(top[:,0]-top[:,1])
    if name in ('E4','E5'):
        score *= 1 + a.lam*up(b,(H,W))[:,0].sigmoid()
    ids = score.flatten(1).topk(k).indices
    grid = xy_grid(ids,H,W)
    def sample(t):
        return F.grid_sample(t,grid[:,None],align_corners=True)[:,:,0].transpose(1,2)
    coarse = z.flatten(2).gather(2,ids[:,None].expand(-1,C,-1)).transpose(1,2)
    features = [sample(fine),coarse,grid]
    if name=='E5':
        features.append(sample(d))
    return ids,grid,coarse,torch.cat(features,-1)

def correct(m,pack,hw,alpha):
    ids,grid,coarse,tokens = pack
    delta,_ = m(tokens,grid,hw)
    return coarse + alpha*delta

@torch.no_grad()
def writeback(z,ids,values):
    out = z.clone()
    out.flatten(2).scatter_(2,ids[:,None].expand(-1,19,-1),values.transpose(1,2))
    mask = torch.zeros_like(z[:,0],dtype=torch.bool)
    mask.flatten(1).scatter_(1,ids,True)
    return out,mask

def step(m,opt,pack,y,a):
    m.train()
    target = y.flatten(1).gather(1,pack[0])
    if not (target!=255).any():
        return None
    opt.zero_grad(set_to_none=True)
    logits = correct(m,pack,y.shape[-2:],a.alpha)
    loss = F.cross_entropy(logits.reshape(-1,19),target.reshape(-1),ignore_index=255)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    return loss.item()

def smoke(net,a):
    # Synthetic labels only check the gradient path. They have no accuracy meaning.
    im,_ = read((common.SAMPLE if hasattr(common,'SAMPLE') else pairs('edge_train')[0][0],None))
    x = tensor(np.stack([im[:256,:512],im[256:512,512:1024]]))
    data = extract(net,x)
    z = data[0]
    y = (z.argmax(1)+1)%19
    assert torch.equal(z,up(net(x)[1],x.shape[-2:]))
    for name in NAMES:
        m = make_head(name)
        pack = select(data,name,a)
        ids = pack[0]
        val = correct(m.eval(),pack,x.shape[-2:],a.alpha)
        out,mask = writeback(z,ids,val)
        assert torch.equal(z,out) and mask.sum().item()==ids.numel()
        opt = torch.optim.AdamW(m.parameters(),lr=a.lr)
        first = step(m,opt,pack,y,a)
        last = step(m,opt,pack,y,a)
        assert any(p.grad is not None and p.grad.abs().max()>0 for p in m.parameters())
        assert all(p.grad is None for p in net.parameters())
        val = correct(m.eval(),pack,x.shape[-2:],a.alpha)
        out,mask = writeback(z,ids,val)
        assert torch.equal(out.movedim(1,-1)[~mask],z.movedim(1,-1)[~mask])
        assert (out!=z).any()
        print(name,'identity, gradients, sparse writeback OK',first,last,flush=True)

def files(split,n,seed):
    rows = pairs(split)
    if split in ('edge_train','edge_dev'):
        saved = read_json(common.REPO/'results/oyc/pilot42/split.json' if hasattr(common,'REPO') else Path('runs/pilot42/split.json'))[split]
        by_name = {p.stem:(p,g) for p,g in rows}
        rest = [r for r in rows if r[0].stem not in set(saved)]
        random.Random(seed).shuffle(rest)
        rows = [by_name[s] for s in saved]+rest
    if n<0 or n>len(rows):
        raise ValueError(f'{split} contains {len(rows)} images')
    return rows[:n or None]

def train(edge,heads,rows,a):
    opts = {k:torch.optim.AdamW(m.parameters(),lr=a.lr) for k,m in heads.items()}
    rng = random.Random(a.seed)
    history = []
    for ep in range(1,a.epochs+1):
        order = list(rows)
        rng.shuffle(order)
        losses = {k:[] for k in heads}
        for i in range(0,len(order),a.batch):
            ims,ys = [],[]
            for pair in order[i:i+a.batch]:
                im,y = read(pair)
                r,c = rng.randint(0,512),rng.randint(0,1024)
                ims.append(im[r:r+512,c:c+1024])
                ys.append(y[r:r+512,c:c+1024])
            data = extract(edge,tensor(np.stack(ims)),'E5' in heads)
            y = torch.as_tensor(np.stack(ys),device=DEVICE,dtype=torch.long)
            for name,m in heads.items():
                pack = select(data,name,a)
                loss = step(m,opts[name],pack,y,a)
                if loss is not None:
                    losses[name].append(loss)
        if not all(losses.values()):
            raise RuntimeError('No valid training points')
        rec = dict(epoch=ep,**{k:float(np.mean(v)) for k,v in losses.items()})
        print(rec,flush=True)
        history.append(rec)
        save_csv(a.out/'history.csv',history)
        torch.save({k:m.state_dict() for k,m in heads.items()},a.out/f'epoch{ep}.pt')

def sync():
    if DEVICE=='cuda':
        torch.cuda.synchronize()

@torch.no_grad()
def evaluate(base,edge,heads,rows,a):
    for m in heads.values():
        m.eval()
    names = ['E0','E1',*heads]
    records,raw = [],{k:[] for k in names}
    for i in range(-3,len(rows)):
        pair = rows[max(0,i)]
        im,y = read(pair)
        pred,masks,ms = {},{},{}
        j = i%len(names)
        for name in names[j:]+names[:j]:
            sync()
            start = time.perf_counter()
            x = tensor(im[None])
            if name in heads:
                data = extract(edge,x,name=='E5')
                pack = select(data,name,a)
                v = correct(heads[name],pack,im.shape[:2],a.alpha)
                z,mask = writeback(data[0],pack[0],v)
                masks[name] = mask[0].cpu().numpy()
                del data,pack,v,mask
            else:
                z = up((base if name=='E0' else edge)(x)[1],im.shape[:2])
            pred[name] = z.argmax(1)[0].byte().cpu().numpy()
            sync()
            ms[name] = (time.perf_counter()-start)*1000
            del z,x
        if i<0:
            continue
        fixed = bs.fixed_masks(y,3,19)
        for name in names:
            mask = masks.get(name,np.zeros_like(y,dtype=bool))
            ref = pred['E1'] if name in heads else pred[name]
            assert np.array_equal(pred[name][~mask],ref[~mask])
            counts = bs.stats(ref,pred[name],y,mask,19,3,fixed)
            raw[name].append(counts.tolist())
            records.append(dict(image=pair[0].stem,method=name,ms=ms[name],**scores(counts)))
        if (i+1)%10==0:
            print('evaluated',i+1,flush=True)
    summary = []
    for name in names:
        times = [r['ms'] for r in records if r['method']==name]
        row = dict(method=name,n=len(rows),**scores(np.sum(raw[name],axis=0)),
                   median_ms=np.median(times),p90_ms=np.percentile(times,90))
        print(row)
        summary.append(row)
    save_csv(a.out/'summary.csv',summary)
    save_csv(a.out/'per_image.csv',records)
    save_json(a.out/'counts.json',raw)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['smoke','train','eval'])
    p.add_argument('--edge',type=Path,default=Path('native_2_ep4.pt'))
    p.add_argument('--out',type=Path)
    p.add_argument('--ckpt',type=Path)
    p.add_argument('--models',nargs='+',choices=NAMES,default=list(NAMES))
    p.add_argument('--split',choices=['edge_dev','val100','val'],default='edge_dev')
    p.add_argument('--n',type=int,default=0,help='0 means all images in split')
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--alpha',type=float,default=0.5)
    p.add_argument('--lam',type=float,default=1.)
    p.add_argument('--k',type=int,default=2048)
    p.add_argument('--seed',type=int,default=42)
    a = p.parse_args()
    assert min(a.epochs,a.k,a.batch,a.lr,a.alpha)>0 and a.lam>=0
    init()
    torch.manual_seed(a.seed)
    base = pidnet().requires_grad_(False).eval()
    edge = copy.deepcopy(base)
    edge.final_layer.load_state_dict(torch.load(a.edge,map_location='cpu',weights_only=True),strict=True)
    if a.mode=='smoke':
        smoke(edge,a)
        return
    if not a.out:
        p.error('set --out to a fresh directory')
    heads = {}
    for name in a.models:
        torch.manual_seed(a.seed)
        heads[name] = make_head(name)
    split = 'edge_train' if a.mode=='train' else a.split
    rows = files(split,a.n,a.seed)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(split=split,torch=str(torch.__version__),device=DEVICE,
                  gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None,
                  pid_hash=sha(PID),edge_hash=sha(a.edge),images=[p.stem for p,_ in rows])
    if a.mode=='eval':
        if not a.ckpt:
            p.error('provide --ckpt pointing at epochN.pt with its config.json')
        prior = read_json(a.ckpt.parent/'config.json')
        for k in ('alpha','k','lam','edge_hash','pid_hash'):
            if prior[k]!=config[k]:
                raise ValueError('Mismatch with training config: '+k)
        assert not set(config['images']) & set(prior['images'])
        states = torch.load(a.ckpt,map_location='cpu',weights_only=True)
        for name,m in heads.items():
            m.load_state_dict(states[name],strict=True)
        config['ckpt_hash'] = sha(a.ckpt)
    a.out.mkdir(parents=True,exist_ok=False)
    save_json(a.out/'config.json',config)
    if a.mode=='train':
        train(edge,heads,rows,a)
    else:
        evaluate(base,edge,heads,rows,a)

if __name__=='__main__':
    main()
