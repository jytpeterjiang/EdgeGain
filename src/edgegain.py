"""Boundary-guided candidate selection and sparse residual inference."""
from types import SimpleNamespace

import numpy as np
import torch

import common as c
import edge_residual as er
import gain


def guided(data, k=8192):
    # Rank by U * (1 + b) while keeping the same 53 MLP inputs as uncertainty sampling.
    return er.select(data, 'E4', SimpleNamespace(k=k, lam=1.))


def candidates(data):
    pack = guided(data)
    z, _, boundary, _ = data
    ids = pack[0][0].cpu().numpy()
    probs = pack[2][0].softmax(-1)
    top, classes = probs.topk(2, dim=1)
    h, w = z.shape[-2:]
    uncertainty = np.zeros((h,w), np.float32)
    uncertainty.flat[ids] = (1 - (top[:,0] - top[:,1])).cpu().numpy()
    b = c.up(boundary, (h,w))[0,0].sigmoid().cpu().numpy()
    pred = z[0].argmax(0).byte().cpu().numpy()
    basic = c.bs.features(pred, uncertainty, b, ids)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(1)
    x = np.column_stack((basic, entropy.cpu().numpy(), top.cpu().numpy(),
                         classes.cpu().numpy())).astype(np.float32)
    return pack, x


@torch.no_grad()
def infer(image, net, point, tree, name):
    x = c.tensor(image[None])
    if name == 'E1':
        z = c.up(net(x)[1], image.shape[:2])
        mask = torch.zeros_like(z[:,0],dtype=torch.bool)
    else:
        data = er.extract(net, x, False)
        if name in ('E2','G3'):
            z, mask = gain.refine(data, point, tree)
        else:
            if tree is None:
                pack = guided(data,2048)
            else:
                pack, features = candidates(data)
                ids = gain.positive_indices(tree.predict(features))
                if not len(ids):
                    pred = data[0].argmax(1)[0].byte().cpu().numpy()
                    return pred, np.zeros_like(pred, dtype=bool)
                idx = torch.as_tensor(ids,device=c.DEVICE)
                pack = tuple(t.index_select(1,idx) for t in pack)
            values = er.correct(point,pack,image.shape[:2],.5)
            z, mask = er.writeback(data[0],pack[0],values)
    return z.argmax(1)[0].byte().cpu().numpy(), mask[0].cpu().numpy()
