from pathlib import Path
import numpy as np
import common as c
from e6.gain import ROOT
out=Path('runs/priority42/diag')
diag=c.read_json(out/'counts.json')
previous=c.read_json(ROOT/'dev150/counts.json')
assert [x[0] for x in diag['images']]==c.read_json(ROOT/'dev150/manifest.json')['images']
assert len(diag['images'])==150
for old,new in [('G1','E1'),('G2','E2'),('G3','GainMLP')]:
    j=diag['methods'].index(new)
    assert np.array_equal([x[1][j] for x in diag['images']],previous[old]),new
print('Verified all E1, E2 and positive-gain counts against prior dev150')
