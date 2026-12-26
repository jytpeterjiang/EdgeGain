import sys, json, collections, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, '/root/autodl-tmp/pidnet_wall/repo/src/oyc')
from common import pairs, read
tr=pairs('edge_train'); dev=pairs('edge_dev')
used_seqs=collections.defaultdict(set)
for split,ps in [('edge_dev',dev)]: 
    for img,_ in ps: used_seqs[split].add('_'.join(Path(img).name.split('_')[:2]))
seqs=collections.defaultdict(list)
for p in tr: seqs['_'.join(Path(p[0]).name.split('_')[:2])].append(p)
# Variant A: exclude current dev seqs and dev2 seqs, then greedy in sorted sequence order up to 150
used = set(used_seqs['edge_dev']) | set(used_seqs['edge_dev'])
avail={k:v for k,v in seqs.items() if k not in used}
chosen=[]; names=[]
for name in sorted(avail):
    s=avail[name]
    if len(chosen)+len(s)<=150:
        chosen+=s; names.append(name)
print('A n',len(chosen),'seq',len(names),'city',collections.Counter(Path(p[0]).parent.name for p in chosen))
print('seqs top',[(n,len(avail[n])) for n in names[:20]])
areas=[]; c=collections.Counter()
for img,lbl in chosen:
    raw,gt=read((img,lbl)); a=int((gt==3).sum()); areas.append(a)
    if a: c[Path(img).parent.name]+=1
print('A wallimgs',sum(a>0 for a in areas),'area',sum(areas),'wallcity',c)
print('A names', names)
