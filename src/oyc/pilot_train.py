"""First-round matched heads. Fixed training budget, no validation-based selection."""
import random, sys
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
from common import init,pidnet,read,tensor,save_json,read_json,save_csv,up
from pilot_route import splits
from pilot_models import PointHead,Fusion,extract,points,targets,global_pass,cut,xy_grid,lattice

def prepare(pid,files):
    rows=[]
    for pair in files:
        img,gt=read(pair)
        _,mask,coords,g=global_pass(img,pid)
        rows.append((img,gt,mask,coords,g))
    return rows

def batch(pid,rows,ids,rng):
    cropped,labels=[],[]
    patches,core,selected,loc,owner,gl=[],[],[],[],[],[]
    for i,index in enumerate(ids):
        img,gt,mask,coords,g=rows[index]
        y,x=rng.randint(0,512),rng.randint(0,1024)
        cropped.append(img[y:y+512,x:x+1024])
        labels.append(gt[y:y+512,x:x+1024])
        chosen=rng.sample(coords,min(4,len(coords)))
        gl.append(g)
        if chosen:
            patches.extend(cut(img,chosen))
        for y,x in chosen:
            sl=np.s_[y:y+256,x:x+256]
            core.append(gt[sl])
            selected.append(mask[sl])
            loc.append([y,x])
            owner.append(i)
    fine,z=extract(pid,tensor(np.stack(cropped)))
    def to(arr):
        return torch.as_tensor(np.asarray(arr),device=z.device)
    return ((fine,z,to(labels).long()), (tensor(np.stack(patches)),torch.cat(gl),
            to(owner),to(loc),to(core).long(),to(selected)) if loc else None)

def heads():
    all_heads={}
    for name in ['P1','P2','C1','C2','C3']:
        torch.manual_seed(42)
        all_heads[name]=(PointHead(name=='P2') if name.startswith('P') else Fusion(int(name[1]))).cuda()
    return all_heads

def step(models,optim,data,debug):
    (fine,z,gt),blocks=data
    losses={}
    for name,head in models.items():
        optim[name].zero_grad(set_to_none=True)
        if name.startswith('P'):
            _,trace=points(head,fine,z,gt.shape[-2:],debug)
            loss=[]
            for grid,_,a,_ in trace:
                y=targets(gt,grid)
                if (y!=255).any():
                    loss.append(F.cross_entropy(a.transpose(1,2),y,ignore_index=255))
            if not loss:
                continue
            obj=torch.stack(loss).mean()
        else:
            if blocks is None:
                continue
            x,g,owner,loc,y,mask=blocks
            ce=F.cross_entropy(head(x,g,owner,loc),y,ignore_index=255,reduction='none')
            valid=y!=255
            if not valid.any():
                continue
            obj=ce.sum()/valid.sum()+(ce*mask).sum()/(valid&mask).sum().clamp_min(1)
        obj.backward()
        if debug:
            assert any(v.grad is not None and v.grad.abs().max()>0 for v in head.parameters())
        optim[name].step()
        losses[name]=obj.item()
        assert np.isfinite(losses[name]),name
    return losses

@torch.no_grad()
def check(models,data):
    (fine,z,gt),blocks=data
    print('fine / coarse',list(fine.shape),list(z.shape))
    base,_=points(None,fine,z,gt.shape[-2:])
    identity=lambda tokens,xy,hw:(tokens[...,32:51],None)
    replay,_=points(identity,fine,z,gt.shape[-2:],True)
    assert torch.equal(base,replay)
    a=torch.arange(25,device=z.device).reshape(1,5,5)
    ids=torch.tensor([[0,4,12,20,24]],device=z.device)
    assert torch.equal(targets(a,xy_grid(ids,5,5)),ids)
    assert lattice(z.device)[4,4].tolist()==[0,0]
    x,g,owner,loc,_,_=blocks
    for name in ['C1','C2','C3']:
        head=models[name].eval()
        one=head(x[:1],g,owner[:1],loc[:1])
        combined=head(x,g,owner,loc)
        torch.testing.assert_close(one,combined[:1],atol=1e-4,rtol=1e-4)
        head.train()
    m=models['P2'].eval()
    t=torch.randn(2,130,53,device=z.device)
    coords=torch.zeros(2,130,2,device=z.device)
    full,length=m(t,coords,(512,1024))
    assert length.tolist()==[64,64,2,64,64,2]
    torch.testing.assert_close(full[:1],m(t[:1],coords[:1],(512,1024))[0],atol=1e-4,rtol=1e-4)
    m.train()
    print('PASS: identity, grids, group isolation, fusion batches')

def train(root):
    init()
    files=splits()['edge_train']
    assert [x.stem for x,_ in files]==read_json(root/'split.json')['edge_train']
    pid=pidnet().requires_grad_(False)
    rng=random.Random(42)
    rows=prepare(pid,files[:2])
    small=batch(pid,rows,[0,1],rng)
    history=[]
    for stage in ['overfit','train']:
        models=heads()
        opt={k:torch.optim.AdamW(v.parameters(),lr=.0003) for k,v in models.items()}
        if stage=='overfit':
            check(models,small)
            for i in range(50):
                loss=step(models,opt,small,i==0)
                history.append(dict(stage=stage,epoch=0,step=i+1,**loss))
                if i in [0,49]:
                    print(stage,i,loss)
            assert all(history[-1][k]<history[0][k] for k in models)
            assert not any(p.grad is not None for p in pid.parameters())
            save_csv(root/'history.csv',history)
            continue
        rows.extend(prepare(pid,files[2:]))
        rng=random.Random(42)
        save_json(root/'train_config.json',dict(epochs=4,seed=42,batch=2,lr=.0003,optimizer='AdamW',
            train_images=len(rows),crop=[512,1024],train_points=[128,256,512],eval_points=[512,1024,2048],
            window=64,max_group=64,max_tiles_per_image=4,global_grid=[8,16],frozen=True,
            params={k:sum(p.numel() for p in m.parameters()) for k,m in models.items()}))
        for epoch in range(1,5):
            indices=list(range(len(rows)))
            rng.shuffle(indices)
            for i in range(0,len(indices),2):
                data=batch(pid,rows,indices[i:i+2],rng)
                loss=step(models,opt,data,False)
                history.append(dict(stage=stage,epoch=epoch,step=i//2+1,**loss))
            print(epoch,{k:np.mean([r[k] for r in history[-50:]]) for k in models})
            save_csv(root/'history.csv',history)
            torch.save({k:m.state_dict() for k,m in models.items()},root/f'heads{epoch}.pt')
    print('DONE')

if __name__=='__main__':
    train(Path(sys.argv[1]))
