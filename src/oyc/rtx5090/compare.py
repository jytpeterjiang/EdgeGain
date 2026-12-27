"""Paired, matched-mask comparison. All IoUs in [0,1], all times in ms."""
import argparse, time
from collections import defaultdict
from common import *

def sync():
    if DEVICE=='cuda':
        torch.cuda.synchronize()

def select(low, entropy):
    idx = np.flatnonzero(bs.band(low,5))
    take = np.zeros(low.shape,bool)
    if len(idx):
        k = max(1,round(.25*len(idx)))
        take.flat[idx[np.argsort(-entropy.ravel()[idx],kind='stable')[:k]]] = True
    return take

def tiles(sel):
    h,w=sel.shape
    assert h%256==w%256==0
    return [(r,c) for r in range(0,h,256) for c in range(0,w,256)
            if sel[r:r+256,c:c+256].any()]

def low_pass(img,model):
    x=tensor(img[None])
    logits=model(F.interpolate(x,scale_factor=.5,mode='bilinear',align_corners=False,antialias=True))[1]
    z=up(logits,img.shape[:2])[0]
    p=z.softmax(0)
    return z.argmax(0).byte().cpu().numpy(),(-torch.special.xlogy(p,p).sum(0)/np.log(19)).cpu().numpy()

def refine(img,low,sel,coords,model,seg,margin,batch):
    out=low.copy()
    if not coords:
        return out
    padded=cv2.copyMakeBorder(img,margin,margin,margin,margin,cv2.BORDER_REFLECT_101)
    size=256+2*margin
    for i in range(0,len(coords),batch):
        loc=coords[i:i+batch]
        x=tensor(np.stack([padded[r:r+size,c:c+size] for r,c in loc]))
        z=model(x).logits if seg else model(x)[1]
        pred=up(z,(size,size),not seg).argmax(1).byte().cpu().numpy()
        for (r,c),tile in zip(loc,pred):
            j=np.s_[r:r+256,c:c+256]
            out[j][sel[j]]=tile[margin:margin+256,margin:margin+256][sel[j]]
    return out

def preview(path,bgr,gt,preds,mask):
    colors=np.array([[128,64,128],[244,35,232],[70,70,70],[102,102,156],[190,153,153],
        [153,153,153],[250,170,30],[220,220,0],[107,142,35],[152,251,152],[70,130,180],
        [220,20,60],[255,0,0],[0,0,142],[0,0,70],[0,60,100],[0,80,100],[0,0,230],[119,11,32],[0,0,0]],np.uint8)
    boxes=bgr.copy()
    for r,c in tiles(mask):
        cv2.rectangle(boxes,(c,r),(c+255,r+255),(0,255,255),3)
    boxes[mask]=[0,0,255]
    items=[('Image',bgr),('Selected pixels & tiles',boxes)]
    if gt is not None:
        items.append(('Ground truth',colors[gt.clip(max=19)][:,:,::-1]))
    for name in ['low','full','pid32','seg32','pid64']:
        items.append((name,colors[preds[name]][:,:,::-1]))
    panels=[]
    for label,panel in items:
        im=cv2.resize(panel,(768,384),interpolation=cv2.INTER_NEAREST)
        panels.append(cv2.putText(cv2.copyMakeBorder(im,40,0,0,0,cv2.BORDER_CONSTANT),label,(12,28),
                                  cv2.FONT_HERSHEY_SIMPLEX,.8,(240,240,240),2))
    if len(panels)%2:
        panels.append(np.zeros_like(panels[0]))
    cv2.imencode('.png',np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))[1].tofile(path)

@torch.inference_mode()
def run(a):
    files = [(ROOT/'sample.png',None)] if a.split=='sample' else pairs(a.split,a.n)
    init()
    p,s=pidnet(),segformer()
    methods=['low','full','pid32','seg32','pid64']
    totals=defaultdict(int)
    rows,blocks=[],[]
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/'config.json',dict(**vars(a),device=torch.cuda.get_device_name() if DEVICE=='cuda' else 'cpu',
              torch=torch.__version__,pid_sha256=sha(PID),seg_sha256=sha(next(x for x in [SEG/'model.safetensors',SEG/'pytorch_model.bin'] if x.exists())),
              images=[f.name for f,_ in files],budget=.25,core=256,selector='entropy',align_pid=True,align_seg=False))
    for ix in range(-a.warmup,len(files)):
        img,gt=read(files[max(ix,0)])
        sync()
        start=time.perf_counter()
        low,entropy=low_pass(img,p)
        sync()
        low_ms=1000*(time.perf_counter()-start)
        mask=select(low,entropy)
        coords=tiles(mask)
        common_ms=1000*(time.perf_counter()-start)
        preds={'low':low}
        times={'low':low_ms}
        # Rotate execution order, never time GT, metrics, image decoding or file writes.
        order=methods[1:]
        k=ix%len(order)
        for name in order[k:]+order[:k]:
            sync()
            t=time.perf_counter()
            if name=='full':
                preds[name]=up(p(tensor(img[None]))[1],low.shape)[0].argmax(0).byte().cpu().numpy()
            else:
                seg=name=='seg32'
                preds[name]=refine(img,low,mask,coords,s if seg else p,seg,64 if name=='pid64' else 32,a.batch)
            sync()
            times[name]=1000*(time.perf_counter()-t)+(0 if name=='full' else common_ms)
        if ix<0:
            continue
        stem=files[ix][0].stem
        if gt is not None:
            fixed=bs.fixed_masks(gt,3,19)
        for name in methods:
            local=name not in ('low','full')
            if local:
                assert np.array_equal(preds[name][~mask],low[~mask])
            row=dict(image=stem,method=name,tiles=len(coords) if local else 0,ms=times[name],
                     shared_ms=common_ms if local else 0,refine_ms=times[name]-common_ms if local else 0)
            if gt is not None:
                selection=mask if local else np.full_like(mask,name=='full')
                counts=bs.stats(low,preds[name],gt,selection,19,3,fixed)
                totals[name]+=counts
                row.update(scores(counts))
                if local:
                    valid=mask & (gt!=255)
                    row['full_right_tile_wrong']=int((valid & (preds['full']==gt) & (preds[name]!=gt)).sum())
                    row['tile_right_full_wrong']=int((valid & (preds['full']!=gt) & (preds[name]==gt)).sum())
                else:
                    row.update(full_right_tile_wrong='',tile_right_full_wrong='')
            rows.append(row)
        if gt is not None:
            for r,c in coords:
                j=np.s_[r:r+256,c:c+256]
                valid=mask[j] & (gt[j]!=255)
                correct={n:int(((preds[n][j]==gt[j]) & valid).sum()) for n in methods}
                blocks.append(dict(image=stem,y=r,x=c,valid=int(valid.sum()),
                                   pid=correct['pid32']-correct['low'],seg=correct['seg32']-correct['low']))
        if ix<a.examples:
            preview(out/f'{stem}.png',img,gt,preds,mask)
            np.savez_compressed(out/f'{stem}.npz',mask=mask,**preds)
        print(f'{ix+1}/{len(files)} {stem}: {len(coords)} tiles, {mask.sum()} pixels',flush=True)
    summary=[]
    for name in methods:
        group=[r for r in rows if r['method']==name]
        entry=dict(method=name,n=len(group),mean_tiles=float(np.mean([r['tiles'] for r in group])),
                   median_ms=float(np.median([r['ms'] for r in group])))
        if name in totals:
            entry.update(scores(totals[name]))
        print(entry)
        summary.append(entry)
    save_csv(out/'summary.csv',summary)
    save_csv(out/'per_image.csv',rows)
    save_csv(out/'tiles.csv',blocks)
    if blocks:
        pid=sum(b['pid'] for b in blocks)
        seg=sum(b['seg'] for b in blocks)
        forced=sum(max(b['pid'],b['seg']) for b in blocks)
        assert [pid,seg]==[int(totals[m][3]-totals[m][4]) for m in ['pid32','seg32']]
        save_json(out/'oracle.json',dict(pid=pid,seg=seg,forced_choice=forced,
                routing_headroom=forced-max(pid,seg),with_skip=sum(max(0,b['pid'],b['seg']) for b in blocks),
                pid_wins=sum(b['pid']>b['seg'] for b in blocks),seg_wins=sum(b['pid']<b['seg'] for b in blocks),
                ties=sum(b['pid']==b['seg'] for b in blocks)))
    print('DONE',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=['dev','val100','val','edge_dev','sample'],default='dev')
    parser.add_argument('--n',type=int)
    parser.add_argument('--out',required=True)
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--examples',type=int,default=2)
    args=parser.parse_args()
    assert args.batch>0 and args.warmup>=0
    run(args)
