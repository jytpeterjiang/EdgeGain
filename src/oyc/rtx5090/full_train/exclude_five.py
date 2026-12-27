"""Reaggregate the frozen per-image counts after excluding the five wall cases."""
from pathlib import Path
import json,csv
import numpy as np
from priority.priority_compare import metric
import argparse
from common import CLASSES, save_csv, save_json
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--runs',type=Path,default=Path('runs'))
parser.add_argument('--out',type=Path)
args = parser.parse_args()
base = args.runs/'full2825/val500'
out = args.out or base.parent/'val495'
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def load(path):
    return json.loads(path.read_text())
ids=load(base/'manifest.json')['images']
excluded={r['image']+'_leftImg8bit' for r in load(Path(__file__).resolve().parents[1]/'e6/frozen_five.json')['entries']}
assert len(excluded)==5 and excluded.issubset(ids)
keep=np.array([name not in excluded for name in ids])
assert keep.sum()==495 and len(set(ids))==500
counts=load(base/'counts.json')
archived=[('context42/expand500_val','config.json',{'E2':'E2_500','E3':'E3_500'}),
          ('context42/context500_val','config.json',{'E6A':'E6A','E6B':'E6B'}),
          ('e6_gain_kl/val500','manifest.json',{'G4':'G4','G5':'G5'}),
          ('post_gate42/val500','images.json',{'E2_post':'E2_post','Gain_post':'G3_post'}),
          ('boundary_gain42/val500','manifest.json',{'D':'D','A':'A','C0':'C0','C':'C'})]
for folder,manifest,keys in archived:
    path=args.runs/folder
    meta=load(path/manifest)
    assert ids==(meta if isinstance(meta,list) else meta['images'])
    original=load(path/'counts.json')
    assert original['G1' if 'G1' in original else 'E1']==counts['E1']
    for src,dst in keys.items():
        counts[dst]=original[src]
assert len(counts)==20
records=read(base/'per_image.csv')
assert {r['image'] for r in records if r['five']=='True'}==excluded
old={r['method']:r for r in read(base/'all_models.csv')}
metrics=['mIoU','boundary_mIoU','thin_boundary_mIoU']
summary,classes,paired,wall=[],[],[],[]
scores,boot,filtered={},{},{}
w=np.random.default_rng(42).multinomial(495,np.full(495,1/495),size=2000)
for name,raw in counts.items():
    data=np.array(raw)
    assert data.shape==(500,81)
    assert np.allclose(metric(data.sum(0)),[float(old[name][k])*100 for k in metrics],atol=1e-10,rtol=0)
    data=data[keep]
    filtered[name]=data.tolist()
    total=data.sum(0)
    scores[name]=metric(total)
    boot[name]=metric(w@data)
    entry=dict(method=name,n=495)
    for key,val in zip(metrics,scores[name]):
        entry[key]=val/100
        entry[key+'_500']=float(old[name][key])
        entry[key+'_change_pp']=val-float(old[name][key])*100
    summary.append(entry)
    i,u,bi,bu=np.split(total[5:],4)
    for j,cls in enumerate(CLASSES):
        classes.append(dict(method=name,category=cls,iou=i[j]/u[j],boundary_iou=bi[j]/bu[j]))
    if old[name]['source']=='rerun':
        rows=[r for r in records if r['method']==name and r['image'] not in excluded]
        assert [r['image'] for r in rows]==list(np.array(ids)[keep])
        area=sum(int(r['inner']) for r in rows)
        errors=sum(int(r['inner_error']) for r in rows)
        wall.append(dict(method=name,n=495,area=area,errors=errors,error_rate=errors/area,wall_iou=i[3]/u[3]))
for name in counts:
    for ref in counts:
        if name==ref:continue
        for key,delta,dist in zip(metrics,np.subtract(scores[name],scores[ref]),np.subtract(boot[name],boot[ref])):
            lo,hi=np.percentile(dist,[2.5,97.5])
            paired.append(dict(model=name,reference=ref,metric=key,delta_pp=delta,lo_pp=lo,hi_pp=hi))
out.mkdir(exist_ok=False)
save_json(out/'manifest.json',dict(images=list(np.array(ids)[keep]),excluded=sorted(excluded),source=str(Path("runs")/base.relative_to(args.runs))))
save_json(out/'counts.json',filtered)
for name,rows in [('all_models',summary),('paired',paired),('wall',wall),('per_class',classes)]:
    save_csv(out/(name+'.csv'),rows)
for r in summary:
    print(r['method'],*[round(100*r[k],5) for k in metrics])
for r in paired:
    if r['model']=='B_full' and r['reference'] in ('E0','E1','B','G3_full') and r['metric'] in metrics[:2]:
        print(r['reference'],r['metric'],*[round(r[k],5) for k in ('delta_pp','lo_pp','hi_pp')])
for r in wall: print(r['method'],r['errors'],round(100*r['error_rate'],4))
