"""Replay frozen selection on saved training lists, only to count skipped batches."""
from collections import Counter
from pathlib import Path
import random
from types import SimpleNamespace
import numpy as np
import torch
import common as c
import edge_residual as er

@torch.no_grad()
def check(config, net, lookup):
    rng = random.Random(config['seed'])
    rows = [lookup[key] for key in config['images']]
    counts=Counter()
    for epoch in range(config['epochs']):
        order = list(rows)
        rng.shuffle(order)
        for i in range(0,len(order),2):
            images, labels = [],[]
            for pair in order[i:i+2]:
                image,y=c.read(pair)
                r,col=rng.randint(0,512),rng.randint(0,1024)
                images.append(image[r:r+512,col:col+1024])
                labels.append(y[r:r+512,col:col+1024])
            data=er.extract(net,c.tensor(np.stack(images)),False)
            ids=er.select(data,'E2',SimpleNamespace(k=2048))[0]
            target=torch.as_tensor(np.stack(labels),device=c.DEVICE).flatten(1).gather(1,ids)
            counts['updates' if (target!=255).any() else 'skips']+=1
        if (epoch+1)%4==0:
            print(epoch+1,counts,flush=True)
    return dict(updates=counts['updates'],skips=counts['skips'])

if __name__=='__main__':
    c.init()
    root=Path('runs/priority42')
    lookup={p.stem:(p,g) for p,g in c.pairs('edge_train')}
    net=c.pidnet().requires_grad_(False)
    edge=Path('runs/heads/native_2_ep4.pt')
    net.final_layer.load_state_dict(torch.load(edge,map_location='cpu',weights_only=True))
    result={}
    for tag in ('repeat100','expand500'):
        cfg=c.read_json(root/tag/'config.json')
        assert cfg['edge_hash']==c.sha(edge) and cfg['pid_hash']==c.sha(c.PID)
        assert cfg['batch']==2 and cfg['k']==2048
        result[tag]=check(cfg,net,lookup)
        c.save_json(root/'steps.json',result)
    print('STEPS_COMPLETE',result)
