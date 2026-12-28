"""Train five out-of-fold predictors, the gain regressors and the final point head."""
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import random
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import common as c
import edge_residual as er
import gain


ROOT = c.OUTPUT / 'training'
ARGS = SimpleNamespace(k=2048,lam=1.,alpha=.5,lr=.0003,batch=2,epochs=4,seed=42)


def split():
    rows = er.files('edge_train',0,42)
    # Never put frames from one city-sequence pair on both sides of a fold.
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[0].stem.split('_')[:2])].append(row)
    assert len(rows)==2825 and len(groups)==1830
    folds = [[] for _ in range(5)]
    sequences = list(groups)
    # Shuffle first to break ties reproducibly. Assign the longest sequences first
    # to the fold with the fewest images, keeping each sequence intact.
    random.Random(42).shuffle(sequences)
    for key in sorted(sequences,key=lambda s:-len(groups[s])):
        min(folds,key=len).extend(groups[key])
    assert [len(f) for f in folds]==[565]*5
    assert len({p.stem for p,_ in rows})==len(rows)
    assert not set(rows)&set(c.pairs('val')+c.pairs('edge_dev'))
    return rows,folds


def read_crop(item):
    pair,r,col = item
    im,y = c.read(pair)
    return im[r:r+512,col:col+1024],y[r:r+512,col:col+1024]


def prefetch(pool, fn, rows, depth=16):
    # Bound memory while decoding future images in parallel, preserving order.
    pending = {}
    for i,item in enumerate(rows):
        pending[i] = pool.submit(fn,item)
        if i>=depth:
            yield pending.pop(i-depth).result()
    for future in pending.values():
        yield future.result()


def train(net, rows, folder, pool):
    folder.mkdir(exist_ok=True)
    cfg = dict(vars(ARGS),images=[p.stem for p,_ in rows],pid_hash=c.sha(c.PID),
               edge_hash=c.sha(gain.BASE),selection='U',torch=str(torch.__version__))
    # A completed fold can be reused only with its original image list and base weights.
    checkpoint = folder/'epoch4.pt'
    torch.manual_seed(42)
    # Start each fold from a fresh residual MLP so it cannot inherit held-out examples.
    head = er.make_head('E2')
    if checkpoint.exists():
        assert cfg==c.read_json(folder/'config.json')
        head.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['E2'])
        return head.eval().requires_grad_(False)
    c.save_json(folder/'config.json',cfg)
    opt = torch.optim.AdamW(head.parameters(),lr=ARGS.lr)
    rng = random.Random(42)
    history = []
    for epoch in range(1,5):
        start = time.perf_counter()
        order = list(rows)
        rng.shuffle(order)
        # Draw crop coordinates before submitting work. Worker timing cannot change the RNG order.
        crops = [(p,rng.randint(0,512),rng.randint(0,1024)) for p in order]
        stream = iter(prefetch(pool,read_crop,crops))
        losses = []
        for i in range(0,len(rows),2):
            ims,ys = zip(*(next(stream) for _ in range(min(2,len(rows)-i))))
            data = er.extract(net,c.tensor(np.stack(ims)),False)
            y = torch.as_tensor(np.stack(ys),device=c.DEVICE,dtype=torch.long)
            # Every selector uses an MLP trained on uncertainty alone. Holding that training
            # rule fixed isolates the effect of changing which points are revisited.
            loss = er.step(head,opt,er.select(data,'E2',ARGS),y,ARGS)
            if loss is not None:
                losses.append(loss)
            if i%500==498:
                print(folder.name,epoch,i+2,round(time.perf_counter()-start,1),flush=True)
        record = dict(epoch=epoch,loss=float(np.mean(losses)),updates=len(losses),
                      seconds=round(time.perf_counter()-start,2))
        history.append(record)
        print(folder.name,record,flush=True)
        c.save_csv(folder/'history.csv',history)
        tmp = folder/'epoch.tmp'
        torch.save({'E2':head.state_dict()},tmp)
        tmp.replace(folder/f'epoch{epoch}.pt')
    return head.eval().requires_grad_(False)


def main():
    from labels import collect, fit
    c.init()
    assert c.DEVICE=='cuda'
    ROOT.mkdir(parents=True, exist_ok=True)
    rows,folds = split()
    # The adapted E1 network has seen all 2,825 images. Only the point MLP is
    # trained out of fold, so the targets measure how that MLP generalizes.
    net = gain.load_head()
    c.save_json(ROOT/'folds.json',dict(seed=42,folds=[[p.stem for p,_ in f] for f in folds]))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,holdout in enumerate(folds,1):
            folder = ROOT/f'fold{i}'
            held = set(holdout)
            training = [r for r in rows if r not in held]
            assert len(training)==2260
            seq = lambda rows: {tuple(p.stem.split('_')[:2]) for p,_ in rows}
            assert not seq(training)&seq(holdout)
            head = train(net,training,folder,pool)
            # Score the 565 unseen frames with this fold's MLP before moving to the next fold.
            collect(net,head,holdout,folder,pool)
        # Combine held-out edits from all five folds to train one regressor per selection rule.
        fit(rows)
        # Only this final MLP is deployed. Fold heads supply training targets.
        train(net,rows,ROOT/'final',pool)
    print('TRAIN_COMPLETE',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
