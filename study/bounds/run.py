"""Fixed-partition reproduction. Invoke python run.py [--out new]."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import sys,time,hashlib,json,platform,subprocess,argparse
from pathlib import Path
H=Path(__file__).resolve().parent
M=H.parent/'Matrix/Paper'
sys.path.insert(0,str(M))
from threadpoolctl import threadpool_info
import pandas as pd
import numpy as np
import panel,cert_bound,first
from methods import fastbox,peel,flats
from experiments.design import seed
clock=time.process_time_ns
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def build(a,axis):
    t=clock()
    root=fastbox.FastBox(*a,2047)
    if axis=='none':
        model=root;lo,hi=root.lower,root.upper
    else:
        clip=(first if axis=='first' else peel).Strips(root,a[1])
        model,lo,hi=clip.model,clip.lower,clip.upper
    start=clock()
    f=flats.Flats(model,False)
    stop=clock()
    v=cert_bound.bound(model,a[1],lo,hi,f)
    end=clock()
    v.update(tree_digest=hashlib.sha256(root.z.tobytes()).hexdigest(),nodes=root._nodes,
        geom_ms=(start-t)/1e6,encode_ms=(stop-start)/1e6,bound_ms=(end-stop)/1e6,build_ms=(end-t)/1e6,
        width_pp=100*v['W'],bytes=f.nbytes)
    return f,v
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='results')
    o=H/ap.parse_args().out
    if (o/'runs.csv').exists(): raise SystemExit('Use --out fresh_directory for a new run.')
    o.mkdir(exist_ok=True)
    tasks=json.loads((H.parent/'tasks.json').read_text())
    assert len(tasks)==64
    src=[H.parent/'tasks.json',H/'protocol.md',H/'run.py',H/'first.py',H/'first.cpp',M/'cert_bound.py',M/'panel.py',
        *sorted((M/'methods').glob('*.py')),*sorted((M/'methods').glob('*.cpp')),*sorted((M/'data/real').glob('*.npz'))]
    (o/'lock.json').write_text(json.dumps(dict(files={str(p.relative_to(H.parent)):sha(p) for p in src},compiler=subprocess.check_output([os.environ.get('CXX','g++'),'--version'],text=True).splitlines()[0],
        python=platform.python_version(),cpu=next(a.split(':')[1].strip() for a in open('/proc/cpuinfo') if 'model name' in a),threads=threadpool_info()),indent=1))
    assert all(t['num_threads']==1 for t in threadpool_info())
    cert_bound.tests()
    a=tasks[0]
    for m in ('none','first','all'): build((*panel.load(a),a['k'],a['rho']),m)
    masks={}; rows=[]; metrics=[]
    for i,d in enumerate(tasks):
        x,dom=panel.load(d)
        a=x,dom,d['k'],d['rho']
        name=d['name']; cohort=d['cohort']
        qseed=seed('P3-blind' if cohort=='main' else 'Final-blind',d['block'])
        q=dom.sample(131072,qseed)
        truth=dom.dk(x,q,d['k'])>d['rho']
        masks[name+'__truth']=np.packbits(truth)
        for rep in range(3):
            rs=seed('rev2-bounds',name,rep)
            for pos,m in enumerate(np.random.default_rng(rs).permutation(['none','first','all'])):
                f,z=build(a,m)
                row=dict(dataset=d['dataset'],name=name,cohort=cohort,block=d['block'],layout=d['layout'],k=d['k'],rho=d['rho'],
                    d=d['d'],axes=m,rep=rep,order=pos,order_seed=rs,qseed=qseed,**z)
                row['set']='natural' if d['layout']=='natural' else 'controlled'
                rows.append(row)
                if rep==0:
                    pred=f.predict(q)
                    assert pred.dtype==bool
                    masks[name+'__'+m]=np.packbits(pred)
                    chk=f.certify(q)
                    assert not ((chk>=0)&(chk!=truth)).any()
                    tp=int((truth&pred).sum());fn=int(truth.sum())-tp;fp=int(pred.sum())-tp;tn=len(q)-tp-fn-fp
                    metrics.append(dict(name=name,axes=m,tp=tp,fp=fp,tn=tn,fn=fn,n_test=len(q),
                        iou=tp/(tp+fn+fp),probe_errors=fp+fn,abstain=int((chk<0).sum())))
        if i%8==7:print(i+1,'inputs',flush=True)
    z=pd.DataFrame(rows)
    assert z.groupby('name').tree_digest.nunique().max()==1
    z.to_csv(o/'runs.csv',index=False)
    pd.DataFrame(metrics).to_csv(o/'probe_counts.csv',index=False)
    np.savez_compressed(o/'masks.npz',**masks)
if __name__=='__main__':main()
