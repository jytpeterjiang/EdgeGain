"""Render selected examples and check image-level predictions against the full run."""
import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import common as c
import edge_residual as er
from e6.gain import ROOT, BASE, STUDENT, load_models, candidates, positive_indices, refine
from e6.evaluate import predictor
from e6.report_full import read


def tile(image, title):
    view = cv2.resize(image, (720, 360), interpolation=cv2.INTER_NEAREST)
    view = cv2.copyMakeBorder(view, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24,24,24))
    cv2.putText(view, title, (12,24), cv2.FONT_HERSHEY_SIMPLEX, .60, (255,255,255), 1,cv2.LINE_AA)
    return view


def palette():
    colors = np.zeros((256, 3), dtype=np.uint8)
    colors[:19] = [[128,64,128],[244,35,232],[70,70,70],[102,102,156],[190,153,153],
        [153,153,153],[250,170,30],[220,220,0],[107,142,35],[152,251,152],[70,130,180],
        [220,20,60],[255,0,0],[0,0,142],[0,0,70],[0,60,100],[0,80,100],[0,0,230],[119,11,32]]
    return colors[:,::-1]


@torch.no_grad()
def render(pair, models, point, trees, records, folder):
    name = pair[0].stem
    img, y = c.read(pair)
    colors = palette()
    panels = [tile(img,name),tile(colors[y],'Ground truth')]
    extras = []
    uncertainty = None
    for idx, net in enumerate(models):
        data = er.extract(net, c.tensor(img[None]), False)
        logits = data[0]
        raw = logits.argmax(1)[0].byte().cpu().numpy()
        if idx == 0:
            panels.append(tile(colors[raw],'G1  E1'))
            top = logits.softmax(1).topk(2,dim=1).values
            u = (1-top[0,0]+top[0,1]).cpu().numpy()
            uncertainty = tile(cv2.applyColorMap((255*u).astype('uint8'),cv2.COLORMAP_VIRIDIS),'G1 uncertainty')
        for method in (('G2','G3') if not idx else ('G4','G5')):
            z,mask = refine(data, point, trees.get(method))
            pred = z.argmax(1)[0].byte().cpu().numpy()
            panels.append(tile(colors[pred], method))
            fixed = (raw!=y)&(pred==y)
            damaged = (raw==y)&(pred!=y)
            row=records[method,name]
            assert fixed.sum()==int(row['fixed']) and damaged.sum()==int(row['damaged'])
            changes=np.full_like(img,100)
            changes[y==255]=0
            changes[(raw!=pred)&(y!=255)]=(0,210,255)
            changes[fixed]=(0,255,0)
            changes[damaged]=(0,0,255)
            changes=cv2.dilate(changes,np.ones((3,3),np.uint8))
            extras.append(tile(changes,f'{method} fixes {fixed.sum()}  harms {damaged.sum()}'))
            if method in trees:
                pack, x = candidates(data)
                scores=trees[method].predict(x)
                chosen=positive_indices(scores)
                ids=pack[0][0].cpu().numpy()
                assert np.array_equal(np.sort(ids[chosen]),np.flatnonzero(mask[0].cpu().numpy()))
                heat=np.zeros_like(img)
                heat.reshape(-1,3)[ids]=cv2.applyColorMap(np.uint8(np.clip(128+scores*1024,0,255)),cv2.COLORMAP_JET)[:,0]
                extras.append(tile(cv2.dilate(heat,np.ones((3,3),np.uint8)),method+' estimated gain (red positive)'))
                chosen_map=img.copy()
                chosen_map[cv2.dilate(mask[0].byte().cpu().numpy(),np.ones((3,3),np.uint8))>0]=(0,255,255)
                extras.append(tile(chosen_map,method+' selected pixels'))
    tiles = panels+[uncertainty]+extras
    assert len(tiles)==16
    grid = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,16,4)])
    assert cv2.imwrite(str(folder/(name+'.png')),grid)


if __name__=='__main__':
    c.init()
    folder=ROOT/'val500'
    output=folder/'figures'
    output.mkdir(exist_ok=True)
    rows=read(folder/'per_image.csv')
    records={(r['method'],r['image']):r for r in rows}
    images=[r['image'] for r in rows if r['five']=='True' and r['method']=='G1']
    for m,ref in [('G3','G2'),('G5','G4')]:
        ordered=sorted((r['image'] for r in rows if r['method']==m),
                       key=lambda name: int(records[m,name]['net'])-int(records[ref,name]['net']))
        images.extend([ordered[0],ordered[-1]])
    base,point=load_models(BASE)
    kl,_=load_models(STUDENT)
    trees={'G3':predictor('G3',BASE),'G5':predictor('G5',STUDENT)}
    lookup={p.stem:(p,g) for p,g in c.pairs('val')}
    with threadpool_limits(limits=4):
        for name in dict.fromkeys(images):
            render(lookup[name],[base,kl],point,trees,records,output)
            print(name,flush=True)
