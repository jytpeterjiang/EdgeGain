"""Regression checks for pre-MLP selection, KD masking and held-out fit lists."""
import numpy as np
import torch

import common as c
import edge_residual as er
from e6.gain import load_models, BASE, fit_rows, refine, positive_indices
from e6.distill import interior_kl
from train_heads import gt_band


class Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        assert features.shape == (8192, 9)
        return np.full(len(features), self.value)


def check():
    c.init()
    assert len(fit_rows()) == 500
    assert positive_indices(np.array([0, -1, 0.3, 0.8])).tolist() == [3, 2]
    assert len(positive_indices(np.ones(8192))) == 2048
    y = torch.zeros((1, 16, 16), dtype=torch.long)
    scores = torch.zeros(1, 19, 4, 4, requires_grad=True)
    loss, n = interior_kl(scores, scores.detach(), y, gt_band(y))
    assert n == 256 and abs(loss.item()) < 1e-5
    y.fill_(255)
    loss, n = interior_kl(scores, scores.detach(), y, gt_band(y))
    assert n == 0 and loss.item() == 0
    loss.backward()
    assert not scores.grad.any()
    net, mlp = load_models(BASE)
    img, _ = c.read(c.pairs('edge_dev', 1)[0])
    data = er.extract(net, c.tensor(img[None]), False)
    calls = []
    hook = mlp.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[1]))
    out, mask = refine(data, mlp, Constant(0))
    assert not calls and not mask.any() and torch.equal(out, data[0])
    out, mask = refine(data, mlp, Constant(1))
    assert calls == [2048] and mask.sum() == 2048
    assert torch.equal(out[0,:,~mask[0]], data[0][0,:,~mask[0]])
    hook.remove()
    print('OK: gain thresholds, training split, KL masks, MLP calls and untouched scores')


if __name__ == '__main__':
    check()
