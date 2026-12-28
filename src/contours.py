"""Compute class-aware contour metrics for Table 2 using the reported ASSD support."""
import csv
import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import common as c
from evaluate import models
from edgegain import infer

T = np.array([1, 2, 3, 5])
KEYS = ['precision3', 'recall3', 'BF1_1', 'BF1_2', 'BF1_3', 'BF1_5', 'ASSD']


def contour(y, valid):
    edge = np.zeros_like(valid)
    # Visit horizontal and vertical neighbors once. Mark both sides of a class
    # transition only when both labels are valid.
    for a,b in [(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])]:
        diff = valid[a] & valid[b] & (y[a]!=y[b])
        edge[a] |= diff
        edge[b] |= diff
    return edge


def distances(src,dst):
    # Crop to the bounding box of both sets. Every candidate remains inside.
    lo = np.minimum(src.min(0),dst.min(0))
    hi = np.maximum(src.max(0),dst.max(0))
    mask = np.ones(hi-lo+1,np.uint8)
    # OpenCV measures distance to the nearest zero. Set the destination points
    # to zero and read the resulting distance field only at source locations.
    mask[tuple((dst-lo).T)] = 0
    dist = cv2.distanceTransform(mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return dist[tuple((src-lo).T)]


def points(y,valid):
    pos = np.argwhere(contour(y,valid))
    labels = y[tuple(pos.T)]
    # Keep the class of each contour pixel so a nearby edge of another class
    # cannot satisfy the matching tolerance.
    return [pos[labels==k] for k in range(19)]


def measure(y, predictions, overlay=False):
    valid = y!=255
    gt = points(y,valid)
    # Each row stores two contour sizes, four match counts in each direction
    # and one sum of distances. T lists the matching tolerances in pixels.
    result = np.zeros((len(predictions),19,11))
    panels = []
    for i,pred in enumerate(predictions):
        assert pred.shape==y.shape and pred.max()<19
        pred_points = points(pred,valid)
        panel = np.zeros((*y.shape,3),np.uint8) if overlay else None
        for k,(p,g) in enumerate(zip(pred_points,gt)):
            row = result[i,k]
            row[:2] = len(p),len(g)
            if len(p) and len(g):
                # Predicted-to-true matches determine precision. Reverse the direction for recall.
                # Each point finds its own nearest neighbor, so many-to-one matches are allowed.
                a,b = distances(p,g),distances(g,p)
                row[2:6] = (a[:,None]<=T).sum(0)
                row[6:10] = (b[:,None]<=T).sum(0)
                row[10] = a.sum(dtype=float)+b.sum(dtype=float)
            if overlay:
                if len(g):
                    panel[tuple(g.T)] = (0,180,255)
                    if len(p):
                        panel[tuple(g[b<=3].T)] = (0,210,0)
                if len(p):
                    panel[tuple(p.T)] = (0,0,255)
                    if len(g):
                        panel[tuple(p[a<=3].T)] = (0,210,0)
        if overlay:
            panels.append(panel)
    return result,panels


def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)


def scores(x):
    # Inputs are sums across images, with class as the penultimate axis.
    p,g = x[...,0:1],x[...,1:2]
    precision = ratio(x[...,2:6],p)
    recall = ratio(x[...,6:10],g)
    f = ratio(2*precision*recall,precision+recall)
    # A class present on only one side gets zero F1. A class absent from both sides
    # stays undefined and drops out of the macro average.
    f = np.where((p+g>0)&~np.isfinite(f),0,f)
    # Pool distances in both directions and divide by the combined number of points.
    # ASSD stays in pixels while precision, recall and F1 are reported as percentages.
    assd = ratio(x[...,10:11],x[...,11:12])
    return np.concatenate([100*precision[...,2:3],100*recall[...,2:3],100*f,assd],axis=-1)


def macro(x):
    # Average class F1 scores after matching each class separately.
    return np.nanmean(scores(x),axis=-2)


@torch.no_grad()
def main():
    c.init()
    official, adapted, point, trees = models()
    # The paper restricts ASSD to shared pairs including the seed-42 smoothing control.
    # Reuse its recorded support so the auxiliary control need not be run again.
    with (c.ROOT.parent / 'output/contours/per_image_class.csv').open(encoding='utf-8-sig') as f:
        support = {(r['image'], r['category']) for r in csv.DictReader(f) if r['shared'] == '1'}
    names = ['E0', 'E1', 'B_full']
    pooled = np.zeros((3, 19, 12), dtype=np.float64)
    for pair in c.pairs('val'):
        image, y = c.read(pair)
        preds = [infer(image, net, point, tree, rule)[0] for net, tree, rule in (
            (official, None, 'E1'), (adapted, None, 'E1'), (adapted, trees['B_full'], 'B'))]
        raw, _ = measure(y, preds)
        valid = (raw[..., :2] > 0).all(-1)
        shared = np.array([(pair[0].stem, cls) in support for cls in c.CLASSES])
        # Restrict E0 and EdgeGain to the paper's shared pairs for ASSD. E1 uses its
        # own available pairs. F1 always retains all counts, including missing contours.
        valid[0] &= shared
        valid[2] &= shared
        pooled[..., :10] += raw[..., :10]
        pooled[..., 10] += raw[..., 10] * valid
        pooled[..., 11] += raw[..., :2].sum(-1) * valid
    rows = [dict(model=name, **dict(zip(KEYS, values))) for name, values in zip(names, macro(pooled))]
    c.OUTPUT.mkdir(parents=True, exist_ok=True)
    c.save_csv(c.OUTPUT / 'contours.csv', rows)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
