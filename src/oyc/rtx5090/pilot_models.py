"""Matched local point and global/local heads. Inputs are normalized RGB tensors."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import cv2
from common import tensor, up
from compare import low_pass, select, tiles

def extract(pid,x):
    buf=[]
    h=pid.layer1.register_forward_hook(lambda m,i,o: buf.append(o.detach().clone()))
    try:
        with torch.no_grad():
            coarse=pid(x)[1]
    finally:
        h.remove()
    fine=buf[0]
    assert fine.shape[1]==32 and fine.shape[-1]==2*coarse.shape[-1]
    return fine,coarse

def global_pass(img,pid):
    cache=[]
    h=pid.final_layer.register_forward_pre_hook(
        lambda m,i: cache.append(F.adaptive_avg_pool2d(i[0].detach(),(8,16))))
    try:
        with torch.no_grad():
            low,u=low_pass(img,pid)
    finally:
        h.remove()
    assert cache[0].shape==(1,128,8,16)
    mask=select(low,u)
    return low,mask,tiles(mask),cache[0]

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

def points(head,fine,z,hw,debug=False):
    H,W=hw
    trace=[]
    for d,k0 in [(4,512),(2,1024),(1,2048)]:
        h,w=H//d,W//d
        z=up(z,(h,w))
        if head is None:
            continue
        k=max(1,round(k0*H*W/(1024*2048)))
        p=z.softmax(1).topk(2,dim=1).values
        ids=(p[:,0]-p[:,1]).flatten(1).topk(k,largest=False).indices
        grid=xy_grid(ids,h,w)
        sampled=F.grid_sample(fine,grid[:,None],align_corners=True)[:,:,0].transpose(1,2)
        at=ids[:,None,:].expand(-1,19,-1)
        coarse=z.flatten(2).gather(2,at).transpose(1,2)
        logits,length=head(torch.cat([sampled,coarse,grid],-1),grid,hw)
        trace.append((grid,coarse,logits,length))
        before=z.clone() if debug else None
        z.flatten(2).scatter_(2,at,logits.detach().transpose(1,2))
        if debug:
            before.flatten(2).scatter_(2,at,logits.detach().transpose(1,2))
            assert torch.equal(before,z)
    return z,trace

def targets(gt,grid):
    return F.grid_sample(gt[:,None].float(),grid[:,None],mode='nearest',
                         align_corners=True)[:,0,0].long()

def cut(img,coords):
    p=cv2.copyMakeBorder(img,32,32,32,32,cv2.BORDER_REFLECT_101)
    return np.stack([p[y:y+320,x:x+320] for y,x in coords])

def lattice(device):
    # stride-2 conv with k=3, padding=1 has receptive-field centers 0,8,...,312.
    p=torch.arange(40,device=device)*8-32
    return torch.stack(torch.meshgrid(p,p,indexing='ij')[::-1],-1).float()

class Fusion(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        layers=[]
        for a,b in [(3,16),(16,32),(32,64)]:
            layers.extend([nn.Conv2d(a,b,3,2,1),nn.GroupNorm(8,b),nn.ReLU()])
        self.local=nn.Sequential(*layers)
        self.classify=nn.Linear(64,19)
        if kind!=1:
            self.global_proj=nn.Conv2d(128,64,1)
        if kind==2:
            self.concat=nn.Linear(128,64)
        if kind==3:
            self.pos=nn.Linear(2,64)
            self.mha=nn.MultiheadAttention(64,4,batch_first=True)
            self.norm=nn.LayerNorm(64)

    def forward(self,x,global_map,owners,yx):
        local=self.local(x).flatten(2).transpose(1,2)
        if self.kind!=1:
            g=self.global_proj(global_map)[owners]
            xy=lattice(x.device)[None]+yx.flip(-1)[:,None,None,:]
            xy=2*(xy+.5)/xy.new_tensor([2048,1024])-1
            if self.kind==2:
                sampled=F.grid_sample(g,xy,padding_mode='border',align_corners=False)
                local=self.concat(torch.cat([local,sampled.flatten(2).transpose(1,2)],-1))
            else:
                v=g.flatten(2).transpose(1,2)
                centers=xy_grid_centers(x.device)
                attn=self.mha(local+self.pos(xy.flatten(1,2)),v+self.pos(centers),v,
                              need_weights=False)[0]
                local=self.norm(local+attn)
        z=self.classify(local).transpose(1,2).reshape(-1,19,40,40)
        return up(z,(320,320))[:,:,32:288,32:288]

def xy_grid_centers(device):
    r,c=torch.meshgrid(torch.arange(8,device=device),torch.arange(16,device=device),indexing='ij')
    return torch.stack([(c+.5)/8-1,(r+.5)/4-1],-1).view(1,128,2)

def fusion_predict(img,low,mask,coords,global_map,head):
    out=low.copy()
    if not coords:
        return out
    crops=cut(img,coords)
    for i in range(0,len(coords),8):
        loc=coords[i:i+8]
        x=tensor(crops[i:i+8])
        z=head(x,global_map,torch.zeros(len(loc),device=x.device,dtype=torch.long),
               torch.tensor(loc,device=x.device))
        pred=z.argmax(1).byte().cpu().numpy()
        for (y,c),tile in zip(loc,pred):
            sl=np.s_[y:y+256,c:c+256]
            out[sl][mask[sl]]=tile[mask[sl]]
    return out
