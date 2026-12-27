"""E6A (mean) and E6B (cross-attention), using oyc 1d3eccd edge_residual.py."""
import torch
from torch import nn
from torch.nn import functional as F
import edge_residual as er

_base_select = er.select

class ContextHead(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.center = nn.Linear(53,64)
        self.value = nn.Linear(53,64)
        self.merge = nn.Linear(64,64)
        self.norm = nn.LayerNorm(64)
        self.ff = nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))
        self.final_norm = nn.LayerNorm(64)
        self.output = nn.Linear(64,19)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.attention = attention
        if attention:
            self.query = nn.Linear(64,64)
            self.key = nn.Linear(53,64)

    def forward(self,tokens,grid,hw):
        raw,neighbors = tokens
        c = self.center(raw)
        v = self.value(neighbors)
        if self.attention:
            # Independent sequences per (image, selected pixel), four heads of width 16.
            B,K,N,_ = v.shape
            q = self.query(c).reshape(B,K,4,16)
            key = self.key(neighbors).reshape(B,K,N,4,16)
            weights = ((q[:,:,None]*key).sum(-1)/4.).softmax(2)
            context = (weights[...,None]*v.reshape(B,K,N,4,16)).sum(2).reshape(B,K,64)
        else:
            context = v.mean(2)
        t = self.norm(c+self.merge(context))
        return self.output(self.final_norm(t+self.ff(t))),None

@torch.no_grad()
def select_context(data,name,a):
    ids,grid,coarse,raw = _base_select(data,'E3',a)
    z,fine,_,_ = data
    h,w = fine.shape[-2:]
    steps = grid.new_tensor([-1.,0.,1.])
    off = torch.cartesian_prod(steps,steps)
    off = off[off.abs().sum(-1)>0]*grid.new_tensor([2/(w-1),2/(h-1)])
    xy = (grid[:,:,None,:]+off).clamp(-1,1)
    def sample(t):
        return F.grid_sample(t,xy,align_corners=True,padding_mode='border').permute(0,2,3,1)
    neighbors = torch.cat([sample(fine),sample(z),xy],dim=-1)
    return ids,grid,coarse,(raw,neighbors)

def main():
    # Reuse the existing CLI, checks, paired crop training and evaluation in this process only.
    original = er.select,er.make_head,er.NAMES
    er.NAMES = ('E6A','E6B')
    er.make_head = lambda name: ContextHead(name=='E6B').to(er.DEVICE)
    # select_context uses the original selector to match E3 exactly.
    er.select = select_context
    try:
        er.main()
    finally:
        er.select,er.make_head,er.NAMES = original

if __name__=='__main__':
    main()
