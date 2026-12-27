"""Recompute the main table from the published counts using only Python."""
import csv
import json
import math
from pathlib import Path
import sys

OUT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[3]/'results/oyc/rtx5090/runs/contours42'
config = json.loads((OUT/'config.json').read_text())
names = config['images']
MODELS = config['models']
def read(path):
    with open(path,encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
rows=read(OUT/'per_image_class.csv')
assert len(rows)==500*19*7
assert len({(r['image'],r['model'],r['category']) for r in rows})==len(rows)
summary = read(OUT/'summary.csv')
for group in ('500','495'):
    selected=set(names)
    if group=='495':
        selected-=set(config['five'])
    for m in MODELS[:3]:
        stats=[r for r in rows if r['image'] in selected and r['model']==m]
        assert len(stats)==len(selected)*19
        values=[]
        for k in sorted({r['category'] for r in stats}):
            data=[r for r in stats if r['category']==k]
            def total(field):
                return sum(int(r[field]) for r in data)
            p=total('p3')/total('p')
            g=total('g3')/total('g')
            shared=[r for r in data if r['shared']=='1']
            dist=sum(float(r['distance_sum']) for r in shared)
            points=sum(int(r['p'])+int(r['g']) for r in shared)
            values.append([200*p*g/(p+g),dist/points])
        check=next(r for r in summary if r['group']==group and r['model']==m)
        assert len(values)==19
        for key,values_by_class in zip(('BF1_3','ASSD'),zip(*values)):
            assert math.isclose(sum(values_by_class)/19,float(check[key]),rel_tol=1e-10)
        print(group,m,'verified')
print('Independent aggregation passed')
