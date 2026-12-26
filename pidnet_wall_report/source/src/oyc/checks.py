"""Offline tests. Requires weights but no Cityscapes files."""
from compare import select,tiles,refine
from common import *
from train_heads import gt_band,objective,CLASS_W

def check():
    init()
    bs.self_test()
    assert len(CLASS_W)==19 and len(CLASSES)==19
    void=torch.tensor([[[3,255,3],[3,3,255],[3,255,3]]])
    assert not gt_band(void,1).any()
    void[0,0,0]=5
    assert gt_band(void,1)[0,1,1] and not gt_band(void,1)[0,0,1]
    p=pidnet()
    s=segformer()
    img,_=read((SAMPLE,None))
    low=np.zeros(img.shape[:2],np.uint8)
    assert not select(low,np.zeros_like(low)).any()
    mask=np.zeros_like(low,dtype=bool)
    mask[0,0]=mask[-1,-1]=mask[270:280,270:280]=True
    loc=tiles(mask)
    assert loc==[(0,0),(256,256),(768,1792)]
    with torch.inference_mode():
        for model,is_seg in [(p,False),(s,True)]:
            q=refine(img,low,mask,loc,model,is_seg,32,2)
            assert np.array_equal(q[~mask],low[~mask])
            assert q.max()<19
        assert np.array_equal(refine(img,low,~np.ones_like(mask),[],p,False,32,2),low)
    p.requires_grad_(False)
    p.final_layer.requires_grad_(True)
    y=torch.randint(0,19,(1,128,128),device=DEVICE)
    y[:,10:20]=255
    z=p(tensor(img[None,:128,:128]))[1]
    loss=objective(z,y,torch.tensor(CLASS_W,device=DEVICE),gt_band(y),2)
    loss.backward()
    assert torch.isfinite(loss) and all((v.grad is not None)==k.startswith('final_layer.') for k,v in p.named_parameters())
    print('PASS: both pretrained models, border tiles, labels, masked writes, frozen backbone and loss gradient.')

if __name__=='__main__':
    check()
