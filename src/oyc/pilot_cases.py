"""Private Cityscapes previews. Only the numeric case index is intended for Git."""
from pathlib import Path
import sys,csv
import numpy as np
import cv2
import torch
from common import pidnet,segformer,init,read,save_csv
from pilot_route import splits,fit
from pilot_train import heads
from pilot_eval import predict
from threadpoolctl import threadpool_limits

def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def render(path,img,gt,base,out,a,b,sign):
    valid=gt!=255
    diff=((out==gt).astype(int)-(base==gt).astype(int))*valid*sign
    # Select the 256x256 region with the largest signed net change.
    scores=diff.reshape(4,256,8,256).sum((1,3))
    y,x=map(lambda p:int(p*256),np.unravel_index(scores.argmax(),scores.shape))
    colors=np.uint8([[128,64,128],[244,35,232],[70,70,70],[102,102,156],[190,153,153],
        [153,153,153],[250,170,30],[220,220,0],[107,142,35],[152,251,152],[70,130,180],
        [220,20,60],[255,0,0],[0,0,142],[0,0,70],[0,60,100],[0,80,100],[0,0,230],[119,11,32],[0,0,0]])
    panels=[]
    for label,image in zip(['RGB','GT',a,b],[img]+[colors[t.clip(max=19)][:,:,::-1] for t in (gt,base,out)]):
        small=cv2.resize(image,(512,256),interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(small,(x//4,y//4),(x//4+64,y//4+64),(255,255,255),1)
        zoom=cv2.resize(image[y:y+256,x:x+256],(512,512),interpolation=cv2.INTER_NEAREST)
        panel=cv2.copyMakeBorder(np.vstack([small,zoom]),36,0,0,0,cv2.BORDER_CONSTANT)
        panels.append(cv2.putText(panel,label,(12,26),0,.8,(255,255,255),2))
    assert cv2.imwrite(str(path),np.hstack(panels))
    return y,x

@torch.inference_mode()
def main(root):
    init()
    files={p.stem:(p,g) for p,g in splits()['val100']}
    data={(r['image'],r['method']):float(r['boundary_mIoU']) for r in table(root/'val100/per_image.csv')}
    target=root/'private_cases'
    target.mkdir(exist_ok=True)
    models=heads()
    states=torch.load(root/'heads4.pt',map_location='cpu',weights_only=True)
    for k,m in models.items():
        m.load_state_dict(states[k])
        m.eval()
    nets=(pidnet(),None,segformer(),models,fit(table(root/'route_train.csv')))
    records=[]
    for a,b in [('R1','R2'),('P1','P2'),('C2','C3')]:
        for sign in [1,-1]:
            subset=[k for k in files if (data[k,b]-data[k,a])*sign>0][:2]
            for k in subset:
                img,gt=read(files[k])
                base,out=[predict(name,img,*nets)[0] for name in (a,b)]
                filename=f'{a}_{b}_{k}.png'
                y,x=render(target/filename,img,gt,base,out,a,b,sign)
                records.append(dict(image=k,baseline=a,method=b,delta_boundary_pp=100*(data[k,b]-data[k,a]),
                                    y=y,x=x,private_preview=filename))
    save_csv(root/'val100/cases.csv',records)
    print('DONE',len(records))

if __name__=='__main__':
    with threadpool_limits(limits=4):
        main(Path(sys.argv[1]))
