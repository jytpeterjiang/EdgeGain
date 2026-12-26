"""Cross-check logged counts and compute paired comparisons after run.sh."""
import csv,json,sys,statistics
from pathlib import Path

def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def verify(path,n):
    raw=read(path/'per_image.csv')
    total=read(path/'summary.csv')
    assert len(raw)==n*len(total)
    groups={}
    for t in total:
        name=t['method']
        data={r['image']:r for r in raw if r['method']==name}
        assert len(data)==n
        groups[name]=data
        for field in ('selected','selected_valid','changed_valid','fixed','damaged'):
            assert sum(int(r[field]) for r in data.values())==int(t[field])
        if int(t['selected_valid']):
            net=100*(int(t['fixed'])-int(t['damaged']))/int(t['selected_valid'])
            assert abs(net-float(t['net_per_100']))<1e-8
    return groups

def paired(groups,name,ref):
    a,b=groups[name],groups[ref]
    assert a.keys()==b.keys()
    out={}
    for k in ['mIoU','boundary_mIoU','thin_boundary_mIoU','net_per_100']:
        d=[float(a[x][k])-float(b[x][k]) for x in a if a[x][k] and b[x][k]]
        if d:
            out[k]=dict(wins=sum(v>0 for v in d),losses=sum(v<0 for v in d),
                        ties=d.count(0),mean_diff=statistics.mean(d))
    return out

def main(root):
    report={}
    for split,n in [('dev10',10),('dev30',30),('val100',100)]:
        path=root/split
        g=verify(path,n)
        blocks=read(path/'tiles.csv')
        oracle=json.loads((path/'oracle.json').read_text())
        for img,r in g['pid32'].items():
            for key in ['selected','selected_valid','tiles','shared_ms']:
                assert g['seg32'][img][key]==g['pid64'][img][key]==r[key]
            assert sum(b['image']==img for b in blocks)==int(r['tiles'])
        gains = [(int(b['pid']), int(b['seg'])) for b in blocks]
        pid, seg = (sum(t) for t in zip(*gains))
        for name, expected in [('pid32',pid), ('seg32',seg)]:
            assert sum(int(r['fixed'])-int(r['damaged']) for r in g[name].values()) == expected
        forced = sum(max(pair) for pair in gains)
        assert oracle == dict(pid=pid, seg=seg, forced_choice=forced,
                              routing_headroom=forced-max(pid,seg),
                              with_skip=sum(max(0,p,s) for p,s in gains),
                              pid_wins=sum(p>s for p,s in gains),
                              seg_wins=sum(s>p for p,s in gains),
                              ties=sum(p==s for p,s in gains))
        report[split]={name:paired(g,name,'pid32') for name in ('seg32','pid64')}
        print(split,report[split],flush=True)
    for run in ['trees','trees_oldalign']:
        for split,n in [('dev',30),('val100',100)]:
            g=verify(root/run/split,n)
            report[run+'_'+split]=paired(g,'structure_gain_tree','gain_tree')
    for group in ['edge_dev','val']:
        h=read(root/'heads'/(group+'.csv'))
        assert [r['model'] for r in h]==['official','native_0','native_2']
        assert all(0<float(r['mIoU'])<1 for r in h)
    assert len(json.loads((root/'heads/history.json').read_text()))==4
    paired_file = root/'paired.json'
    if paired_file.exists():
        assert json.loads(paired_file.read_text(encoding='utf-8')) == report
    else:
        paired_file.write_text(json.dumps(report,indent=2), encoding='utf-8')
    print('Validation passed.')

if __name__=='__main__':
    main(Path(sys.argv[1] if len(sys.argv)>1 else 'runs'))
