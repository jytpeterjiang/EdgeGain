import sys, json, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, '/root/autodl-tmp/pidnet_wall/repo/src/oyc')
from common import pairs, read
D = {'edge_dev': pairs('edge_dev'), 'edge_dev2': pairs('edge_dev2')}
sets = {k: {Path(p[0]).name.replace('_leftImg8bit.png', '') for p in v} for k, v in D.items()}
print('overlap', len(sets['edge_dev'] & sets['edge_dev2']))
tr = pairs('edge_train')
trs = {Path(p[0]).name.replace('_leftImg8bit.png', '') for p in tr}
for k in D:
    print(k, len(D[k]), 'in_train', len(sets[k] & trs), 'nseq', len({x.split('_')[0] + '_' + x.split('_')[1] for x in sets[k]}))
for k, ps in D.items():
    areas = []
    grays = []
    cities = {}
    wallimgs = 0
    for img, lbl in ps:
        raw, gt = read((img, lbl))
        a = int((gt == 3).sum())
        areas.append(a)
        if a:
            wallimgs += 1
            gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            grays.append(float(gray[gt == 3].mean()))
        city = Path(img).parent.name
        cities[city] = cities.get(city, 0) + 1
    print(k, 'n', len(ps), 'wallimgs', wallimgs, 'wallarea', sum(areas), 'cities', cities)
    if grays:
        print(' graymean min/median/max', min(grays), float(np.median(grays)), max(grays))
print('edge_train', len(tr), 'minus dev2', len(tr) - len(sets['edge_dev2']))
