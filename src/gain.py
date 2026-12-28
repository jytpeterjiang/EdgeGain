"""Uncertainty baseline and positive-gain ranking shared by both regressors."""
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

import common as c
import edge_residual as er

BASE = c.WEIGHTS / 'native_2_ep4.pt'
FEATURES = ['uncertainty', 'boundary', 'distance', 'disagreement', 'entropy',
            'p1', 'p2', 'class1', 'class2']


def load_head():
    """Restore only the adapted classifier on the official frozen network."""
    net = c.pidnet()
    net.final_layer.load_state_dict(torch.load(BASE, map_location='cpu', weights_only=True))
    return net.eval().requires_grad_(False)


def candidates(data):
    # The same original E2 sampler is used at fit and test time.
    pack = er.select(data, 'E2', SimpleNamespace(k=8192))
    z, _, boundary, _ = data
    assert z.shape[0] == 1 and pack[0].numel() == 8192
    ids = pack[0][0].cpu().numpy()
    probs = pack[2][0].softmax(-1)
    top, classes = probs.topk(2, dim=1)
    h, w = z.shape[-2:]
    uncertainty = np.zeros((h, w), dtype=np.float32)
    uncertainty.flat[ids] = (1 - (top[:, 0] - top[:, 1])).cpu().numpy()
    b = c.up(boundary, (h,w))[0,0].sigmoid().cpu().numpy()
    pred = z[0].argmax(0).byte().cpu().numpy()
    basic = c.bs.features(pred, uncertainty, b, ids)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(1)
    x = np.column_stack((basic, entropy.cpu().numpy(), top.cpu().numpy(),
                         classes.cpu().numpy())).astype(np.float32)
    return pack, x


def positive_indices(gain):
    positive = np.flatnonzero(gain > 0)
    return positive[np.argsort(-gain[positive], kind='stable')[:2048]]


@torch.no_grad()
def refine(data, point, predictor=None):
    if predictor is None:
        pack = er.select(data, 'E2', SimpleNamespace(k=2048))
    else:
        pack, x = candidates(data)
        chosen = positive_indices(predictor.predict(x))
        if not len(chosen):
            return data[0], torch.zeros_like(data[0][:,0], dtype=torch.bool)
        idx = torch.as_tensor(chosen, device=c.DEVICE)
        pack = tuple(t.index_select(1, idx) for t in pack)
    values = er.correct(point, pack, data[0].shape[-2:], 0.5)
    return er.writeback(data[0], pack[0], values)
