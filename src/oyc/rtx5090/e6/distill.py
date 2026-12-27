"""Train only the PIDNet-S head using the real frozen PIDNet-L teacher."""
import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import common as c
from train_heads import Crops, CLASS_W, gt_band, objective

L_PATH = c.WEIGHTS / 'PIDNet_L_Cityscapes_val.pt'
L_SHA = '276679c2976642d7982fc40ea85df083c69825f43420a6ff0e69ee319075a806'
BASE = Path('runs/heads/native_2_ep4.pt')
RES = Path('runs/res42/train100/epoch4.pt')


def teacher():
    if c.sha(L_PATH) != L_SHA:
        raise ValueError('Unexpected PIDNet-L checkpoint')
    net = c.PIDNet(m=3, n=4, num_classes=19, planes=64, ppm_planes=112,
                   head_planes=256, augment=True)
    checkpoint = torch.load(L_PATH, map_location='cpu', weights_only=True)
    state = {key.removeprefix('module.').removeprefix('model.'): value
             for key, value in checkpoint.get('state_dict', checkpoint).items()}
    net.load_state_dict({k: state[k] for k in net.state_dict()}, strict=True)
    return net.to(c.DEVICE).eval().requires_grad_(False)


def interior_kl(student, target, y, band, temperature=2.0):
    with torch.no_grad():
        logits = c.up(target, y.shape[-2:])
        valid = F.max_pool2d((y == 255).float().unsqueeze(1), 9, 1, 4)[:, 0] == 0
        mask = valid & ~band & (logits.argmax(1) == y)
        teacher_p = (logits.permute(0, 2, 3, 1)[mask] / temperature).softmax(1)
    if not teacher_p.numel():
        return student.sum() * 0, mask.sum()
    student_z = c.up(student, y.shape[-2:]).permute(0, 2, 3, 1)[mask]
    kl = F.kl_div((student_z / temperature).log_softmax(1), teacher_p,
                  reduction='batchmean')
    return temperature ** 2 * kl, mask.sum()


def train(out, smoke=False):
    c.init()
    assert c.DEVICE == 'cuda'
    reference = c.read_json('runs/heads/config.json')
    assert reference['pid'] == c.sha(c.PID) and reference['seed'] == 42
    source = teacher()
    # Match the original train_heads.py random state before constructing S and its loader.
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    rows = c.pairs('edge_train', 8 if smoke else None)
    assert not set(rows).intersection(c.pairs('edge_dev'))
    loader = DataLoader(Crops(rows), batch_size=4, shuffle=True, drop_last=True,
                        num_workers=8, persistent_workers=True, pin_memory=True)
    net = c.pidnet()
    head = copy.deepcopy(net.final_layer).eval()
    net.requires_grad_(False)
    net.final_layer = torch.nn.Identity()
    optimizer = torch.optim.SGD(head.parameters(), lr=0.001, momentum=0.9,
                                weight_decay=0.0005, nesterov=True)
    cw = torch.tensor(CLASS_W, device=c.DEVICE)
    epochs = 1 if smoke else 4
    out.mkdir(parents=True, exist_ok=False)
    c.save_json(out/'config.json', dict(teacher='PIDNet-L', teacher_sha=L_SHA,
        student='PIDNet-S', student_sha=c.sha(c.PID), smoke=smoke, seed=42,
        epochs=epochs, train=len(rows), batch=4, workers=8, lr=0.001, beta=2,
        temperature=2, band_weight=2, band_radius=4, split_sha=c.sha('edge_splits.json'),
        torch=torch.__version__, gpu=torch.cuda.get_device_name()))
    start = time.perf_counter()
    history = []
    for epoch in range(epochs):
        sums = torch.zeros(4, device=c.DEVICE)
        for step, (images, labels) in enumerate(loader):
            rgb = images.to(c.DEVICE).flip(-1).float() / 255
            x = ((rgb-rgb.new_tensor(c.MEAN))/rgb.new_tensor(c.STD)).permute(0,3,1,2).contiguous()
            y = labels.to(c.DEVICE).long()
            band = gt_band(y)
            with torch.no_grad():
                target = source(x)[1]
                features = net(x)[1]
            student = head(features)
            base = objective(student, y, cw, band, 2)
            extra, count = interior_kl(student, target, y, band)
            loss = base + 2 * extra
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss')
            progress = (epoch * len(loader) + step) / (epochs * len(loader))
            optimizer.param_groups[0]['lr'] = 0.001 * (1 - progress) ** 0.9
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            sums += torch.stack([loss.detach(), base.detach(), extra.detach(), count])
            if step % 100 == 0:
                print(epoch+1, step, len(loader), (sums/(step+1)).tolist(), flush=True)
        values = (sums/len(loader)).tolist()
        assert values[3] > 0
        history.append(dict(epoch=epoch+1, total=values[0], base=values[1],
                            kl=values[2], eligible=values[3], elapsed=time.perf_counter()-start))
        c.save_json(out/'history.json', history)
        checkpoint = out/f'epoch{epoch+1}.pt'
        torch.save(head.state_dict(), checkpoint.with_suffix('.part'))
        checkpoint.with_suffix('.part').rename(checkpoint)
        print(history[-1], flush=True)
    print('DONE', checkpoint)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    train(args.out, args.smoke)
