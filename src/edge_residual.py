"""Sample sparse points, predict logit residuals and update only selected pixels."""
import random
import torch
from torch import nn
import torch.nn.functional as F
import common
from common import DEVICE, pairs, up


def xy_grid(ids,h,w):
    return torch.stack([ids%w*2/(w-1)-1, (ids//w)*2/(h-1)-1],-1)


class PointHead(nn.Module):
    def __init__(self,attention):
        super().__init__()
        self.attention=attention
        if not attention:
            self.mlp=nn.Sequential(nn.Linear(53,128),nn.ReLU(),nn.Linear(128,128),
                                   nn.ReLU(),nn.Linear(128,19))
        else:
            self.project=nn.Linear(53,64)
            self.block=nn.TransformerEncoderLayer(64,4,128,.1,batch_first=True)
            self.fc=nn.Linear(64,19)

    def forward(self,tokens,xy,hw):
        if not self.attention:
            return self.mlp(tokens),None
        B,K,_=tokens.shape
        H,W=hw
        pixel=((xy+1)*xy.new_tensor([W-1,H-1])*.5).round().long()
        # Sort by image, window and spatial order. Each sequence is at most 64 points.
        window=((torch.arange(B,device=xy.device)[:,None]*(H//64)
                 +pixel[...,1]//64)*(W//64)+pixel[...,0]//64).flatten()
        order=(window*(H*W)+(pixel[...,1]*W+pixel[...,0]).flatten()).argsort()
        key=window[order]
        idx=torch.arange(B*K,device=xy.device)
        start=torch.cat([idx[:1]==0,key[1:]!=key[:-1]])
        offset=idx-torch.where(start,idx,0).cummax(0).values
        group=(offset%64==0).long().cumsum(0)-1
        length=torch.bincount(group)
        width=int(length.max())
        loc=group*width+offset%64
        padded=tokens.new_zeros(len(length)*width,64)
        padded[loc]=self.project(tokens).flatten(0,1)[order]
        mask=torch.arange(width,device=xy.device)[None]>=length[:,None]
        result=self.block(padded.view(-1,width,64),src_key_padding_mask=mask)
        out=self.fc(result.flatten(0,1)[loc])[order.argsort()].view(B,K,19)
        return out,length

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
    # The full-frame budget scales to 512 training points per 512 x 1024 crop.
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
    # Concatenate 32 stride-four channels, 19 logits and 2 coordinates.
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


def files(split,n,seed):
    rows = pairs(split)
    if split in ('edge_train','edge_dev'):
        # Retain the original order before the seeded sequence split.
        saved = common.read_json(common.ROOT/'splits/training_order.json')[split]
        by_name = {p.stem:(p,g) for p,g in rows}
        rest = [r for r in rows if r[0].stem not in set(saved)]
        random.Random(seed).shuffle(rest)
        rows = [by_name[s] for s in saved]+rest
    if n<0 or n>len(rows):
        raise ValueError(f'{split} contains {len(rows)} images')
    return rows[:n or None]


def sync():
    if DEVICE=='cuda':
        torch.cuda.synchronize()
