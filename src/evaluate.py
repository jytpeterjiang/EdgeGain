"""Run the five Table 1 methods with the shared full-data point classifier."""
import os
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import common as c
import edge_residual as er
import edgegain as bg
import gain

METHODS = ['E0', 'E1', 'E2_full', 'G3_full', 'B_full']


def models():
    root = Path(os.getenv('POINT_WEIGHTS', c.WEIGHTS))
    official = c.pidnet().eval().requires_grad_(False)
    adapted = gain.load_head()
    # Load a single final MLP for all three selectors. The five temporary heads
    # were used only to construct regression targets during training.
    point = er.make_head('E2')
    state = torch.load(root / 'final/epoch4.pt', map_location='cpu', weights_only=True)
    point.load_state_dict(state['E2'])
    point.eval().requires_grad_(False)
    trees = {name + '_full': joblib.load(root / name / 'gain.joblib') for name in ('G3', 'B')}
    return official, adapted, point, trees


def totals(counts):
    values = c.scores(counts)
    inter, union, _, _ = np.split(counts[5:], 4)
    values['wall_iou'] = float(inter[3]/union[3]) if union[3] else None
    values['net'] = values['fixed'] - values['damaged']
    # A wrong-to-wrong label change counts as a change but earns no correction.
    changed = values['changed_valid']
    values['correction_precision'] = values['fixed'] / changed if changed else None
    return values


def metrics(raw, pred, y, selected, fixed):
    counts = c.bs.stats(raw,pred,y,selected,19,3,fixed)
    assert counts[3]-counts[4]==int((pred==y).sum())-int((raw==y).sum())
    # Figure 1 counts fixes and regressions inside the fixed ground-truth band.
    # Boundary IoU additionally depends on the predicted contour after each edit.
    edge=fixed[2]
    good=(pred==y)
    old=(raw==y)
    return counts,dict(edge_fixed=int((edge & good & ~old).sum()),
                       edge_damaged=int((edge & ~good & old).sum()),
                       selected_edge=int((edge & selected).sum()))


@torch.no_grad()
def evaluate():
    official,net,point,trees = models()
    rows = er.files('val',0,42)
    names = [p.stem for p,_ in rows]
    assert len(set(names))==500
    out = c.OUTPUT / 'val500'
    out.mkdir(parents=True, exist_ok=False)
    records,counts = [],{m:[] for m in METHODS}
    # Tag the five historical wall cases for later analysis. All 500 images still
    # contribute to the primary comparison.
    five = set(c.read_json(c.ROOT / 'splits/wall_cases.json'))
    # Three warm-up passes precede timed inference in rotating method order.
    for i in range(-3,len(rows)):
        img,y = c.read(rows[max(i,0)])
        outputs = {}
        j = i%len(METHODS)
        for name in METHODS[j:]+METHODS[:j]:
            er.sync()
            # Include preprocessing, selection, prediction and transfers in the timer.
            # Disk reads and the metric calculations sit outside the timed section.
            start = time.perf_counter()
            model = official if name=='E0' else net
            pred,mask = bg.infer(img,model,point,trees.get(name),name.split('_')[0].replace('E0','E1'))
            er.sync()
            outputs[name] = (pred,mask,(time.perf_counter()-start)*1000)
        if i<0:
            continue
        fixed = c.bs.fixed_masks(y,3,19)
        raw = outputs['E1'][0]
        # Wall is training ID 3. Erode its annotation by four pixels on every side
        # to separate interior errors from small changes along the contour.
        inner = cv2.erode((y==3).astype(np.uint8),np.ones((9,9),np.uint8),
                          borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        for name in METHODS:
            pred,mask,ms = outputs[name]
            # Measure every point selector against E1. The official baseline makes no edits.
            base = pred if name=='E0' else raw
            assert np.array_equal(pred[~mask],base[~mask])
            assert mask.sum()<=2048
            arr,edge = metrics(base,pred,y,mask,fixed)
            counts[name].append(arr.tolist())
            records.append(dict(image=names[i],method=name,ms=ms,**totals(arr),**edge,
                edge_wrong=int((fixed[2] & (base!=y)).sum()),
                edge_wrong_selected=int((fixed[2] & (base!=y) & mask).sum()),
                inner=int(inner.sum()),inner_error=int((inner & (pred!=3)).sum()),
                five=names[i].removesuffix('_leftImg8bit') in five))
        if (i+1)%25==0:
            print('val500',i+1,flush=True)
        if (i+1)%100==0:
            c.save_json(out/'partial.json',dict(counts=counts,records=records))
    summary = []
    for name in METHODS:
        subset = [r for r in records if r['method']==name]
        # Accumulate integer counts before taking ratios. Crowded scenes contribute
        # their actual number of selected points and errors to the dataset totals.
        row = dict(method=name,n=len(rows),**totals(np.sum(counts[name],axis=0)))
        for key in ('selected_edge','edge_fixed','edge_damaged','edge_wrong','edge_wrong_selected','inner','inner_error'):
            row[key] = sum(r[key] for r in subset)
        f,d = row['edge_fixed'],row['edge_damaged']
        times = [r['ms'] for r in subset]
        # Hit rate uses all selected points. Repair rate uses selected boundary errors,
        # while recall uses every boundary error in the starting prediction.
        row.update(edge_net=f-d,edge_precision=f/(f+d) if f+d else None,
            edge_hit=row['selected_edge']/row['selected'] if row['selected'] else None,
            edge_repair=f/row['edge_wrong_selected'] if row['edge_wrong_selected'] else None,
            edge_recall=f/row['edge_wrong'],avg_k=row['selected']/len(rows),
            inner_error_rate=row['inner_error']/row['inner'],
            median_ms=float(np.median(times)),p90_ms=float(np.percentile(times,90)))
        summary.append(row)
        print(name,row['mIoU'],row['boundary_mIoU'],row['edge_net'],flush=True)
    c.save_csv(out/'summary.csv',summary)
    c.save_csv(out/'per_image.csv',records)
    c.save_json(out/'counts.json',counts)
    c.save_json(out/'manifest.json',dict(images=names,split='val'))
    (out/'partial.json').unlink()
    print('EVAL_COMPLETE',flush=True)


if __name__=='__main__':
    c.init()
    with threadpool_limits(limits=4):
        evaluate()
