from pathlib import Path
import numpy as np
import cv2
import multiprocessing as mp

OUT = Path('runs/contours42')
ARCHIVE = Path(__file__).resolve().parents[3]/'results/oyc/rtx5090/runs/contours42'
MODELS = ['E0','B_full','Protected42','E1','Edge42','Protected43','Edge43']
T = np.array([1,2,3,5])
cv2.setNumThreads(1)

def contour(y, valid):
    edge = np.zeros_like(valid)
    for a,b in [(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])]:
        diff = valid[a] & valid[b] & (y[a]!=y[b])
        edge[a] |= diff
        edge[b] |= diff
    return edge

def distances(src,dst):
    # Crop to the bounding box of both sets. Every candidate remains inside.
    lo = np.minimum(src.min(0),dst.min(0))
    hi = np.maximum(src.max(0),dst.max(0))
    mask = np.ones(hi-lo+1,np.uint8)
    mask[tuple((dst-lo).T)] = 0
    dist = cv2.distanceTransform(mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return dist[tuple((src-lo).T)]

def points(y,valid):
    pos = np.argwhere(contour(y,valid))
    labels = y[tuple(pos.T)]
    return [pos[labels==k] for k in range(19)]

def measure(y, predictions, overlay=False):
    valid = y!=255
    gt = points(y,valid)
    result = np.zeros((len(predictions),19,11))
    panels = []
    for i,pred in enumerate(predictions):
        assert pred.shape==y.shape and pred.max()<19
        pred_points = points(pred,valid)
        panel = np.zeros((*y.shape,3),np.uint8) if overlay else None
        for k,(p,g) in enumerate(zip(pred_points,gt)):
            row = result[i,k]
            row[:2] = len(p),len(g)
            if len(p) and len(g):
                a,b = distances(p,g),distances(g,p)
                row[2:6] = (a[:,None]<=T).sum(0)
                row[6:10] = (b[:,None]<=T).sum(0)
                row[10] = a.sum(dtype=float)+b.sum(dtype=float)
            if overlay:
                if len(g):
                    panel[tuple(g.T)] = (0,180,255)
                    if len(p):
                        panel[tuple(g[b<=3].T)] = (0,210,0)
                if len(p):
                    panel[tuple(p.T)] = (0,0,255)
                    if len(g):
                        panel[tuple(p[a<=3].T)] = (0,210,0)
        if overlay:
            panels.append(panel)
    return result,panels

def test():
    y = np.zeros((40,60),np.uint8)
    y[:,30:] = 1
    shifted = np.zeros_like(y)
    shifted[:,32:] = 1
    r,_ = measure(y,[y,shifted,1-y,np.zeros_like(y)])
    assert (r[0,:2,2:10]==40).all() and not r[0,:,10].any()
    assert (r[1,:2,2:10]==[0,40,40,40]*2).all()
    assert (r[1,:2,10]==160).all()
    assert (r[2,:2,10]==80).all()
    assert (r[3,:2,0]==0).all() and not r[:,2:].any()
    y[:,30]=255
    assert not measure(y,[np.where(y==255,2,y).astype(np.uint8)])[0].any()
    assert np.isclose(distances(np.array([[1,1]]),np.array([[2,2]]))[0],2**.5)
    print('Synthetic tests passed')

def score_one(args):
    name,gt_path,show = args
    from common import LUT
    y = LUT[cv2.imread(str(gt_path),0)]
    preds = [cv2.imread(str(OUT/m/(name+'.png')),0) for m in MODELS]
    assert y.shape==(1024,2048)
    r,panels = measure(y,preds,show)
    if show:
        gt = np.zeros_like(panels[0])
        gt[contour(y,y!=255)] = 255
        images = [gt]+panels[:3]
        for image,label in zip(images,['GT']+MODELS[:3]):
            cv2.putText(image,label,(20,50),0,1.5,(255,255,255),3)
        assert cv2.imwrite(str(OUT/'overlay'/(name+'.png')),np.vstack(images))
    np.save(OUT/'stats'/(name+'.npy'),r)

def main():
    test()
    import torch
    import common as c
    import joblib
    from full_train.train import ROOT
    from src.oyc.pid_final_check import smooth,cpu
    from e6 import gain
    import edge_residual as er
    import boundary_gain.experiment as bg
    from threadpoolctl import threadpool_limits
    c.init()
    rows = er.files('val',0,42)
    names = [p.stem for p,_ in rows]
    manifest = c.read_json(ARCHIVE/'config.json')
    assert names==manifest['images'] and len(set(names))==500
    five = {r['image']+'_leftImg8bit' for r in c.read_json('e6/frozen_five.json')['entries']}
    assert len(five)==5 and five<=set(names)
    trial = sorted(five)+sorted(set(names)-five)[:5]
    paths = [c.PID,gain.BASE,ROOT/'final/epoch4.pt',ROOT/'B/gain.joblib']
    edges = [Path(f'runs/last_semantics/{s}/edge.pt') for s in (42,43)]
    hashes = {str(p):c.sha(p) for p in paths+edges}
    expected = manifest['hashes'].copy()
    expected[str(c.PID)] = expected.pop('weights/PIDNet_S_Cityscapes_val.pt')
    assert hashes==expected and sorted(five)==manifest['five']
    OUT.mkdir(parents=True,exist_ok=True)
    c.save_json(OUT/'config.json',dict(images=names,five=sorted(five),trial=trial,
        hashes=hashes,models=MODELS,tolerances=T.tolist(),
        tf32=torch.backends.cudnn.allow_tf32,torch=str(torch.__version__),opencv=cv2.__version__,seed=42,bootstrap=2000))
    for folder in MODELS+['overlay','stats']:
        (OUT/folder).mkdir(exist_ok=True)
    official = c.pidnet()
    net = c.pidnet()
    net.final_layer.load_state_dict(torch.load(gain.BASE,map_location='cpu',weights_only=True))
    point = er.make_head('E2')
    point.load_state_dict(torch.load(paths[2],map_location='cpu',weights_only=True)['E2'])
    point.eval()
    tree = joblib.load(paths[3])
    models = [c.pidnet(p) for p in edges]
    work = {p.stem:(p,g) for p,g in rows}
    def run(name):
        p,g = work[name]
        raw = cv2.imread(str(p))
        x = c.tensor(raw[None])
        pred = {'E0':cpu(c.up(official(x)[1],raw.shape[:2]).argmax(1))}
        data = er.extract(net,x,False)
        pred['E1'] = cpu(data[0].argmax(1))
        pack,features = bg.candidates(data)
        ids = gain.positive_indices(tree.predict(features))
        idx = torch.as_tensor(ids,device=c.DEVICE)
        pack = tuple(t.index_select(1,idx) for t in pack)
        values = er.correct(point,pack,raw.shape[:2],.5)
        z,mask = er.writeback(data[0],pack[0],values)
        pred['B_full'] = cpu(z.argmax(1))
        assert np.array_equal(pred['E1'][~mask[0].cpu().numpy()],pred['B_full'][~mask[0].cpu().numpy()])
        for seed,model in zip((42,43),models):
            _,z,b = model(x)
            z = c.up(z,raw.shape[:2])
            _,guarded,guard = smooth(z,c.up(b,raw.shape[:2]))
            base = cpu(z.argmax(1))
            output = cpu(guarded)
            keep = cpu(guard).astype(bool)
            assert np.array_equal(base[keep],output[keep])
            pred[f'Edge{seed}'],pred[f'Protected{seed}'] = base,output
        for m,a in pred.items():
            assert cv2.imwrite(str(OUT/m/(name+'.png')),a,[cv2.IMWRITE_PNG_COMPRESSION,1])
        return name,g,name in trial
    with torch.no_grad(),threadpool_limits(1),mp.get_context('spawn').Pool(8) as pool:
        jobs = []
        for i,name in enumerate(trial+[n for n in names if n not in trial],1):
            if (OUT/'stats'/(name+'.npy')).exists():
                continue
            jobs.append(pool.apply_async(score_one,(run(name),)))
            if i==10:
                for task in jobs:
                    task.get()
                print('Trial passed')
            if i%25==0:
                print(i,'inference completed')
        for task in jobs:
            task.get()
    print('Done')
if __name__=='__main__':
    main()
