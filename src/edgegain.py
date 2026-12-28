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
    # The boundary branch affects which 8,192 points reach the regressor.
    # Its proposal score and the predicted gain play different roles in Section 3.3.
    pack = guided(data)
    z, _, boundary, _ = data
    ids = pack[0][0].cpu().numpy()
    probs = pack[2][0].softmax(-1)
    top, classes = probs.topk(2, dim=1)
    h, w = z.shape[-2:]
    # Only selected locations need uncertainty values. The full predicted mask below
    # provides neighborhood context even where no candidate was selected.
    uncertainty = np.zeros((h,w), np.float32)
    uncertainty.flat[ids] = (1 - (top[:,0] - top[:,1])).cpu().numpy()
    b = c.up(boundary, (h,w))[0,0].sigmoid().cpu().numpy()
    pred = z[0].argmax(0).byte().cpu().numpy()
    # Compute the four spatial and confidence features from predictions alone.
    basic = c.bs.features(pred, uncertainty, b, ids)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(1)
    # Append entropy, two probabilities and their class IDs in gain.FEATURES order.
    x = np.column_stack((basic, entropy.cpu().numpy(), top.cpu().numpy(),
                         classes.cpu().numpy())).astype(np.float32)
    return pack, x


@torch.no_grad()
def infer(image, net, point, tree, name):
    # Return both the predicted labels and the selection mask. Some selected pixels
    # retain their original class after the residual update.
    x = c.tensor(image[None])
    # E0 and E1 both bypass refinement. The caller supplies the corresponding network.
    if name == 'E1':
        z = c.up(net(x)[1], image.shape[:2])
        mask = torch.zeros_like(z[:,0],dtype=torch.bool)
    else:
        data = er.extract(net, x, False)
        # E2 and G3 start from uncertainty alone. EdgeGain adds the D-branch evidence.
        if name in ('E2','G3'):
            z, mask = gain.refine(data, point, tree)
        else:
            if tree is None:
                pack = guided(data,2048)
            else:
                pack, features = candidates(data)
                # These indices address rows in the candidate pool. pack[0] holds the full-image IDs.
                ids = gain.positive_indices(tree.predict(features))
                # If every proposed edit has nonpositive gain, return E1 unchanged.
                if not len(ids):
                    pred = data[0].argmax(1)[0].byte().cpu().numpy()
                    return pred, np.zeros_like(pred, dtype=bool)
                idx = torch.as_tensor(ids,device=c.DEVICE)
                pack = tuple(t.index_select(1,idx) for t in pack)
            # Run the shared MLP only after pruning, so rejected candidates incur no MLP cost.
            values = er.correct(point,pack,image.shape[:2],.5)
            z, mask = er.writeback(data[0],pack[0],values)
    return z.argmax(1)[0].byte().cpu().numpy(), mask[0].cpu().numpy()
