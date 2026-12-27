"""Audit point coverage and paired differences on the shared diagnostic set."""
import csv
from pathlib import Path
import numpy as np
from priority.priority_compare import metric, load

root = Path('runs/priority42')
folder = root/'diag'
data = load(folder/'counts.json')
names = data['methods']
counts = np.asarray([r[1] for r in data['images']])
assert counts.shape == (150, len(names), 81)
with (folder/'per_image.csv').open(encoding='utf-8-sig') as f:
    records = list(csv.DictReader(f))
assert len(records)==len(names)*150
comparisons = [('GainMLP','E2'), ('GainMLP','E4'), ('E4','E3'),
               ('Gain_GT_fill','U_GT_fill'),('UB_GT_fill','U_GT_fill'),
               ('GainMLP_GT_keep_fixes','E2_GT_keep_fixes')]
for name in ['E2','E3','E4','E5','GainMLP']:
    comparisons.append((name+'_GT_keep_fixes',name))
for name,mask in [('E2','U'),('E4','UB'),('GainMLP','Gain')]:
    comparisons.append((mask+'_GT_fill',name+'_GT_keep_fixes'))
coverage, pairs = [], []
for subset, start in [('all',0),('remaining120',30)]:
    c = counts[start:]
    n = len(c)
    w = np.random.default_rng(42).multinomial(n, np.full(n,1/n),size=2000)
    for method in ['E2','E3','E4','E5','GainMLP']:
        rows = [r for r in records if r['method']==method][start:]
        assert len(rows)==n
        vals = {k: sum(int(r[k]) for r in rows) for k in
                ('selected','selected_valid','valid_window_points','true_boundary_points','fixed','damaged')}
        assert vals['true_boundary_points']<=vals['valid_window_points']<=vals['selected_valid']<=vals['selected']
        coverage.append(dict(subset=subset, method=method, **vals,
            boundary_pct=100*vals['true_boundary_points']/vals['selected'],
            net=vals['fixed']-vals['damaged']))
    keys = set(k for pair in comparisons for k in pair)
    means = {k:metric(c[:,names.index(k)].sum(0)) for k in keys}
    draws = {k:metric(w@c[:,names.index(k)])[1] for k in keys}
    for a,b in comparisons:
        lo,hi=np.percentile(draws[a]-draws[b],[2.5,97.5])
        f,edge,t=np.subtract(means[a],means[b])
        pairs.append(dict(subset=subset,method=a,reference=b,delta_boundary_pp=edge,
                          lo_pp=lo,hi_pp=hi,delta_full_pp=f,delta_thin_pp=t))
for fname, rows in [('coverage.csv',coverage),('paired_diagnostics.csv',pairs)]:
    with (root/fname).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
print('Diagnostic comparisons saved')
