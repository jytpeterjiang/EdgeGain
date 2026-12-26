import sys, random, collections, hashlib, json
from pathlib import Path
sys.path.insert(0, '/root/autodl-tmp/pidnet_wall/repo/src/oyc')
from common import pairs, read
import numpy as np
tr=pairs('edge_train')
# Consider only singleton-image sequences: removes sequence leakage and avoids huge-video dominance.
seq={}
for p in tr:
    s='_'.join(Path(p[0]).name.split('_')[:2])
    seq.setdefault(s,[]).append(p)
single=[s for s,v in seq.items() if len(v)==1]
print('train',len(tr),'seq',len(seq),'singleton',len(single))
bycity=collections.defaultdict(list)
for s in single: bycity[Path(seq[s][0][0]).parent.name].append(s)
ns={c:len(v) for c,v in bycity.items()}
print(ns,sum(ns.values()))
# reproducible proportional quota with largest remainder
quota={}; rems=[]; total=150
for c,n in ns.items():
    q,rem=divmod(total*n,sum(ns.values())); quota[c]=q; rems.append((rem,c))
for rem,c in sorted(rems,reverse=True)[:total-sum(quota.values())]: quota[c]+=1
rng=random.Random(20261226)
chosen=[]
for c in sorted(bycity):
    seqs=sorted(bycity[c]); rng.shuffle(seqs)
    picks=seqs[:quota[c]]; chosen+=picks
print('quota',quota,'n',len(chosen),'imgs',sum(len(seq[s]) for s in chosen))
sel=[seq[s][0] for s in sorted(chosen)]
areas=[]; c_with=collections.Counter()
for img,lbl in sel:
    raw,gt=read((img,lbl)); a=int((gt==3).sum()); areas.append(a)
    if a: c_with[Path(img).parent.name]+=1
print('wallimgs',sum(a>0 for a in areas),'area',sum(areas),'wallcity',dict(c_with))
print('wallarea top',sorted(areas)[-20:])
out={'seed':20261226,'selection':'city-stratified random from singleton-sequence images of edge_train (exclude old edge_dev by construction)',
     'dev':[str(Path(x[0]).relative_to(Path("/root/autodl-tmp/pidnet_wall/data"))) for x in sel] if False else None,
     'n':len(sel),'n_wall':int(sum(a>0 for a in areas)),'wall_pixels':int(sum(areas)), 'seq': sorted(chosen)}
print(json.dumps(out)[:500])
open('/root/autodl-tmp/pidnet_wall/repo/r2_split_proposal.json','w').write(json.dumps({'selection':out['selection'],'seed':20261226,'dev':[str(x[0]) for x in sel],'quota':quota,'n_wall':out['n_wall'],'wall_pixels':out['wall_pixels'],'n':out['n']},indent=2))
from collections import Counter
print('cities', Counter(Path(x[0]).parent.name for x in sel))
