"""Train two matched native-scale heads on exactly the same features and crops."""
import argparse, copy, random, time
from torch.utils.data import DataLoader, Dataset
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from common import (DEVICE, MEAN, STD, PID, bs, init, pairs, pidnet, read,
                    save_csv, save_json, scores, sha, tensor, up)

# One OHEM weight per Cityscapes training ID, in common.CLASSES order.
CLASS_W=[.8373,.918,.866,1.0345,1.0166,.9969,.9754,1.0489,.8786,
         1.0023,.9539,.9843,1.1116,.9037,1.0865,1.0955,1.0865,1.1529,1.0507]

class Crops(Dataset):
    def __init__(self,files):
        self.files=files
    def __len__(self):
        return len(self.files)
    def __getitem__(self,i):
        bgr,gt=read(self.files[i])
        # The image already has the target height. Crop only along the horizontal axis
        # and apply the same flip to the image and label map to preserve alignment.
        x=random.randint(0,1024)
        bgr,gt=bgr[:,x:x+1024],gt[:,x:x+1024]
        if random.random()<.5:
            bgr,gt=bgr[:,::-1],gt[:,::-1]
        return np.ascontiguousarray(bgr),np.ascontiguousarray(gt)

# Section 3.1 uses a 9 x 9 training window. Evaluation uses a separate 7 x 7 band.
def gt_band(y,r=4):
    # Ignore 255 in min AND max so one valid class + void does not make a boundary.
    high=F.max_pool2d(y.masked_fill(y==255,-1).float(),2*r+1,1,r)
    low=-F.max_pool2d(-y.float(),2*r+1,1,r)
    return (high>low)&(y!=255)

def objective(logits,y,cw,band,w):
    # Keep the OHEM term identical for the control and adapted heads.
    logp=up(logits,y.shape[-2:]).log_softmax(1)
    nll=F.nll_loss(logp,y,ignore_index=255,reduction='none')
    with torch.no_grad():
        # Recover the probability assigned to the true class. Low values mark hard pixels.
        # Choose the cutoff from the batch, with 0.9 as its lower bound.
        prob=(-nll.detach()).exp()
        cutoff=prob.flatten().kthvalue(min(131072,prob.numel())).values.clamp_min(.9)
        hard=(y!=255)&(prob<cutoff)
    # Clamp for safe indexing only. The hard mask excludes every void pixel.
    loss=(nll*cw[y.clamp_max(18)]*hard).sum()/hard.sum().clamp_min(1)
    if w:
        # Average over the band itself so a crop with few contours still contributes.
        # The control skips this term. E1 uses w=2 and no class weights in this term.
        loss=loss+w*(nll*band).sum()/band.sum().clamp_min(1)
    return loss

@torch.inference_mode()
def evaluate(net,heads,files):
    # Pool intersections and unions over images before computing each class IoU.
    acc=[0,0,0]
    for pair in files:
        img,gt=read(pair)
        feat=net(tensor(img[None]))[1]
        fixed=bs.fixed_masks(gt,3,19)
        for i,head in enumerate(heads):
            pred=up(head(feat),gt.shape)[0].argmax(0).byte().cpu().numpy()
            acc[i]+=bs.stats(pred,pred,gt,np.zeros_like(gt,bool),19,3,fixed)
    return [dict(model=k,**{n:v for n,v in scores(counts).items() if 'IoU' in n})
            for k,counts in zip(['official','native_0','native_2'],acc)]

def train(a):
    init()
    if DEVICE!='cuda' and not a.smoke:
        raise RuntimeError('Training requires CUDA. For CPU test use --smoke.')
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    tr=pairs('edge_train',4 if a.smoke else None)
    dev=pairs('edge_dev',1 if a.smoke else None)
    assert not set(tr)&set(dev)
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/'config.json',dict(**vars(a),seed=42,train=len(tr),dev=len(dev),
        batch=4,lr=.001,band_r=4,weights=[0,2],epochs=1 if a.smoke else 4,
        void_excluded=True,device=DEVICE,torch=torch.__version__,pid=sha(PID)))
    loader=DataLoader(Crops(tr),batch_size=4,shuffle=True,drop_last=True,num_workers=a.workers,
                      pin_memory=DEVICE=='cuda',persistent_workers=a.workers>0)
    net=pidnet()
    ref=net.final_layer
    # Both copies start from the same official weights. eval() freezes batch norm
    # statistics while the optimizer can still update trainable parameters.
    heads=[copy.deepcopy(ref).eval() for _ in range(2)]
    assert all(sum(p.numel() for p in h.parameters())==150419 for h in heads)
    net.requires_grad_(False)
    # Reuse frozen features for the two losses on exactly the same crops.
    net.final_layer=torch.nn.Identity()
    opt=torch.optim.SGD([p for h in heads for p in h.parameters()],lr=.001,
                        weight_decay=.0005,momentum=.9,nesterov=True)
    cw=torch.tensor(CLASS_W,device=DEVICE)
    epochs=1 if a.smoke else 4
    history=[]
    start=time.perf_counter()
    for ep in range(epochs):
        sums=torch.zeros(2,device=DEVICE)
        for i,(images,y) in enumerate(loader):
            rgb=images.to(DEVICE,non_blocking=True).flip(-1).float()/255.
            x=((rgb-rgb.new_tensor(MEAN))/rgb.new_tensor(STD)).permute(0,3,1,2).contiguous()
            y=y.to(DEVICE,non_blocking=True).long()
            band=gt_band(y)
            with torch.no_grad():
                feat=net(x)[1]
            # Decay the learning rate per batch with the polynomial schedule from Section 4.1.
            opt.param_groups[0]['lr']=.001*(1-(ep*len(loader)+i)/(epochs*len(loader)))**.9
            opt.zero_grad(set_to_none=True)
            for j,head in enumerate(heads):
                # The two heads share the crop and frozen features. Only the band weight differs.
                loss=objective(head(feat),y,cw,band,2*j)
                sums[j]+=loss.detach()
                loss.backward()
            opt.step()
            if i%100==0:
                print(ep+1,i,len(loader),(sums/(i+1)).tolist(),round(time.perf_counter()-start,2),flush=True)
        rec=dict(epoch=ep+1,loss=(sums/len(loader)).tolist(),elapsed=time.perf_counter()-start)
        history.append(rec)
        save_json(out/'history.json',history)
        for j,h in enumerate(heads):
            torch.save(h.state_dict(),out/f'native_{2*j}_ep{ep+1}.pt')
    for split,files in [('edge_dev',dev)]+([('val',pairs('val'))] if a.val and not a.smoke else []):
        rows=evaluate(net,[ref]+heads,files)
        print(split,rows,flush=True)
        save_csv(out/f'{split}.csv',rows)
    print('DONE')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--val',action='store_true')
    train(parser.parse_args())
