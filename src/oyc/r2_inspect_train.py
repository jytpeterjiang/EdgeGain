import sys, random, collections, itertools, numpy as np
from pathlib import Path
sys.path.insert(0, '/root/autodl-tmp/pidnet_wall/repo/src/oyc')
from common import pairs, read
tr = pairs('edge_train')
seq = collections.Counter(Path(p[0]).name.split('_')[0] + '_' + Path(p[0]).name.split('_')[1] for p in tr)
print('images', len(tr), 'seqs', len(seq), 'seq_sizes', sorted(collections.Counter(seq.values()).items()))
city = collections.Counter(Path(p[0]).parent.name for p in tr)
print('city', dict(sorted(city.items())))
print('seq city examples', [(s, next(Path(p[0]).parent.name for p in tr if s in p[0].name)) for s in list(seq)[:5]])
# Sample 55 sequences deterministically, balanced by city, record wall stats.
by_city = collections.defaultdict(list)
for s in seq:
    c = next(Path(p[0]).parent.name for p in tr if s in p[0].name)
    by_city[c].append(s)
print({c: len(v) for c, v in by_city.items()})
# choose quotas proportional to city image counts: 25/25? just sample at least.
rng = random.Random(20261226)
chosen=[]
for c in sorted(by_city):
    ss = sorted(by_city[c]); rng.shuffle(ss)
    n = round(55 * len(ss) / len(seq))
    chosen += ss[:n]
# fill/trim
allss=[s for c in sorted(by_city) for s in by_city[c]]
rng.shuffle(allss)
for s in allss:
    if len(chosen)<55 and s not in chosen: chosen.append(s)
    if len(chosen)>=55: break
chosen=sorted(chosen[:55])
sel=[p for p in tr if any(s in p[0].name for s in chosen)]
print('chosen seq',len(chosen),'images',len(sel),'city',dict(collections.Counter(Path(p[0]).parent.name for p in sel)))
areas=[]; grays=[]; c=collections.Counter()
for img,lbl in sel:
    raw, gt = read((img,lbl)); a=int((gt==3).sum()); areas.append(a)
    if a: c[Path(img).parent.name]+=1
print('wallimgs',sum(a>0 for a in areas),'wallarea',sum(areas),'wall city',dict(c))
print('area quartiles',np.quantile([a for a in areas if a],[.25,.5,.75,.9]).tolist())
