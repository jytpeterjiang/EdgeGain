from pathlib import Path
import csv, json, os, hashlib
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
REFERENCE = REPO / 'reference' / 'PIDNet' / 'PIDNet-main'
SAMPLE = REFERENCE / 'samples' / 'frankfurt_000000_002196_leftImg8bit.png'
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(REFERENCE))
from models.pidnet import PIDNet
import boundary_selector as bs

WEIGHTS = Path(os.getenv('WEIGHTS', ROOT / 'weights')).resolve()
DATA = Path(os.getenv('CITYSCAPES', ROOT / 'data')).resolve()
PID = Path(os.getenv('PID_WEIGHTS', WEIGHTS / 'PIDNet_S_Cityscapes_val.pt'))
L_PID = Path(os.getenv('PIDNET_L_WEIGHT', REPO.parent / 'inputs' / 'PIDNet_L_Cityscapes_val.pt')).resolve()
SEG = Path(os.getenv('SEG_WEIGHTS', WEIGHTS / 'segformer-b0'))
CLASSES = "road,sidewalk,building,wall,fence,pole,traffic light,traffic sign,vegetation,terrain,sky,person,rider,car,truck,bus,train,motorcycle,bicycle".split(',')
LUT = np.full(256,255,np.uint8)
LUT[[7,8,11,12,13,17,19,20,21,22,23,24,25,26,27,28,31,32,33]] = np.arange(19)
MEAN, STD = np.array([.485,.456,.406],np.float32), np.array([.229,.224,.225],np.float32)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

def save_csv(path, rows):
    if rows:
        with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def init():
    cv2.setNumThreads(1)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    if DEVICE == 'cuda':
        print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
        torch.backends.cudnn.allow_tf32 = False
        torch.nn.Conv2d(3,16,3).cuda()(torch.ones(1,3,32,32,device='cuda'))
        torch.cuda.synchronize()
    else:
        print('CPU mode')

def pidnet(path=PID):
    model = PIDNet(m=2,n=3,num_classes=19,planes=32,ppm_planes=96,head_planes=128,augment=True)
    sd = torch.load(path,map_location='cpu',weights_only=True)
    sd = {k.removeprefix('module.').removeprefix('model.'):v for k,v in sd.get('state_dict',sd).items()}
    wanted = model.state_dict()
    model.load_state_dict({k:v for k,v in sd.items() if k in wanted},strict=True)
    return model.eval().to(DEVICE)

def pidnet_large(path=L_PID):
    """Official PIDNet-L (Val checkpoint); used only as a training-time teacher."""
    model = PIDNet(m=3,n=4,num_classes=19,planes=64,ppm_planes=112,head_planes=256,augment=True)
    sd = torch.load(path,map_location='cpu',weights_only=True)
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    sd = {k.removeprefix('module.').removeprefix('model.'):v for k,v in sd.items()}
    wanted = model.state_dict()
    model.load_state_dict({k:v for k,v in sd.items() if k in wanted},strict=True)
    return model.eval().to(DEVICE)

def segformer():
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    cfg = SegformerConfig.from_json_file(str(SEG/'config.json'))
    assert [cfg.id2label[i] for i in range(cfg.num_labels)] == CLASSES
    assert cfg.hidden_sizes == [32,64,160,256]
    pp = read_json(SEG/'preprocessor_config.json')
    assert np.allclose(pp['image_mean'],MEAN) and np.allclose(pp['image_std'],STD)
    # Both weights expect normalized RGB. Never resize tiles with the default processor.
    model = SegformerForSemanticSegmentation(cfg)
    if (SEG/'model.safetensors').is_file():
        from safetensors.torch import load_file
        state = load_file(str(SEG/'model.safetensors'))
    else:
        state = torch.load(SEG/'pytorch_model.bin',map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.eval().to(DEVICE)

def pairs(split,n=None):
    edge = split.startswith('edge_')
    key = 'val' if split=='val100' else split
    part = 'val' if key=='val' else 'train'
    if split in ('edge_train_r2', 'edge_dev3'):
        paths = read_json(REPO/'results/edge/splits_r2.json')[split]
    else:
        paths = read_json(REPO/'results'/('edge/splits.json' if edge else 'splits.json'))[key]
    if split=='val100':
        paths = paths[::5]
    if n is not None and not 1 <= n <= len(paths):
        raise ValueError(f'{split} has {len(paths)} images')
    gt = DATA/'gtFine'
    if not gt.is_dir():
        gt = DATA/'gtFine_trainvaltest'/'gtFine'
    out = []
    for rel in paths[:n]:
        name = rel.replace('\\','/').split('/')[-1]
        city = name.split('_')[0]
        img = DATA/'leftImg8bit'/part/city/name
        label = gt/part/city/name.replace('_leftImg8bit','_gtFine_labelIds')
        for p in (img,label):
            if not p.is_file():
                raise FileNotFoundError(f'Missing {p}. Check CITYSCAPES and README.md')
        out.append((img,label))
    return out

def read(pair):
    img, label = pair
    raw = cv2.imdecode(np.fromfile(img,np.uint8),cv2.IMREAD_COLOR)
    assert raw is not None and raw.shape==(1024,2048,3), img
    if label is None:
        return raw,None
    gt = cv2.imdecode(np.fromfile(label,np.uint8),cv2.IMREAD_GRAYSCALE)
    assert gt is not None and gt.shape==raw.shape[:2],label
    gt = LUT[gt]
    assert (gt!=255).any()
    return raw,gt

def tensor(raw):
    rgb = (raw[...,::-1].astype(np.float32)/255.-MEAN)/STD
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(0,3,1,2))).to(DEVICE)

def up(logits,hw,align=True):
    return F.interpolate(logits.float(), size=hw, mode='bilinear', align_corners=align)

def scores(counts):
    m = bs.metrics(counts)
    if not np.isfinite(m['net_per_100']):
        m['net_per_100'] = None
    i,u,bi,bu = np.split(counts[5:],4)
    for k,x,z in [('thin_mIoU',i,u),('thin_boundary_mIoU',bi,bu)]:
        x,z = x[5:8],z[5:8]
        m[k] = float(np.mean(x[z>0]/z[z>0])) if (z>0).any() else None
    return m
