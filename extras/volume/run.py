"""Additional volume competitors. Measurement never opens references.csv."""
from pathlib import Path
import os, sys, argparse, csv, json, time, platform, subprocess, hashlib, ctypes as ct
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import scipy
from scipy.stats._qmvnt import _cbc_lattice
from scipy.stats import qmc
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_info
from functools import lru_cache
HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--study',required=True,type=Path)
parser.add_argument('--out',type=Path,default=HERE/'rerun')
parser.add_argument('--workers',type=int,default=2)
parser.add_argument('--smoke',action='store_true')
args=parser.parse_args()
study=args.study.resolve()
P=study/'Matrix/Paper'
sys.path.insert(0,str(P))
import panel, direct, verify2d
from methods import strong,integrator,fastbox,peel
from als_odd import Diagnostic
from experiments.design import seed
M=['Darts','Lattice','MISER','Grid sections','Global Sobol','ALS']
EX=['Ordered Voronoi','Boundary arcs']
stages=[2**j for j in range(10,20)]
clock=time.process_time_ns
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@lru_cache(None)
def adaptive():
    src=HERE/'adaptive.cpp'
    lib=HERE/('_a'+sha(src)[:10]+sha(P/'methods/strong.cpp')[:10]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix('.%d.so'%os.getpid())
        subprocess.run(['g++','-I',str(P/'methods'),'-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        tmp.replace(lib)
    f=ct.CDLL(str(lib)).stratified
    i,p=ct.c_int,ct.c_void_p
    f.argtypes=[p,i,i,i,ct.c_double,p,i,p,p,p,ct.c_uint,p,p]
    f.restype=i
    return f
def design():
    global vec
    info=[];vec={}
    for m in stages:
        for d in [2,4]:
            t=clock()
            z,p=_cbc_lattice(d-1,m//4)
            z=np.rint(z*p).astype('int64')
            ns=clock()-t
            assert np.all((z>0)&(z<p))
            if d==4:assert vec[m,2][1]==p
            vec[m,d]=(z,int(p))
            info.append([m,d,int(p),z.tolist(),ns])
    return info
def sweep(x,D,k,r,m,s,mode):
    x,period,b=strong._init(x,D,k,r)
    d=D.d
    z,p=vec[m,d]
    rng=np.random.default_rng(s)
    weights=D.mass/D.volume
    n=4*p
    if mode=='MISER':
        axes=np.argmax(b[:,1]-b[:,0],axis=1).astype('i')
        exact=n*weights
        sizes=np.floor(exact).astype('i')
        sizes[np.argsort(sizes-exact)[:int(n-sizes.sum())]]+=1
        assert sizes.min()>=1
        out=np.empty(len(b))
        stats=np.zeros(3,'i')
        assert adaptive()(x.ctypes.data,len(x),d,k,r,b.ctypes.data,len(b),period.ctypes.data,
          axes.ctypes.data,sizes.ctypes.data,s,out.ctypes.data,stats.ctypes.data)==0
        assert stats[0]==n
        return out@weights,int(stats[1]),int(stats[2])
    entry=np.r_[0.,np.cumsum(weights)];entry[-1]=1.
    total=0.
    if mode=='Lattice':
        a=(np.arange(p)[:,None]*z)%p /p
    for j in range(d):
        if mode=='Lattice':
            u=(np.tile(a,(4//d,1)).reshape(4//d,p,d-1)+rng.random((4//d,1,d-1))).reshape(-1,d-1)
            u-=np.floor(u)
        else:
            u=rng.random((n//d,d-1))
        ids=np.searchsorted(entry[1:],u[:,0],side='right').astype('i')
        u[:,0]=(u[:,0]-entry[ids])/(entry[ids+1]-entry[ids])
        axes=np.full(len(b),j,'i')
        keep=np.arange(d)!=j
        q=np.zeros((len(u),d))
        q[:,keep]=b[:,0,keep][ids]+u*((b[:,1,keep]-b[:,0,keep])[ids])
        out=np.empty(len(u))
        rc=strong.native().integrate(x.ctypes.data,len(x),d,k,r,b.ctypes.data,len(b),period.ctypes.data,
                            q.ctypes.data,len(q),ids.ctypes.data,axes.ctypes.data,out.ctypes.data)
        assert rc==0
        total+=out.sum()
    return total/n,len(b),0
def grid(x,D,k,r,n,s):
    x,period,b=strong._init(x,D,k,r)
    sizes=strong._shapes(D,n//16)
    boxes=[]
    for (lo,hi),shape in zip(b,sizes):
        ids=np.indices(shape).reshape(D.d,-1).T
        boxes.append(np.column_stack([lo+(hi-lo)*ids/shape,lo+(hi-lo)*(ids+1)/shape]))
    z=np.ascontiguousarray(np.vstack(boxes),dtype='d')
    u=qmc.Sobol(D.d-1,scramble=True,seed=s).random_base2((n-1).bit_length())[:n]
    a=np.zeros(4)
    value=integrator.native().integrate_cells(z.ctypes.data,1,len(z),x.ctypes.data,len(x),D.d,
            period.ctypes.data,k,r,u.ctypes.data,n,s^0x5482aced,0,a.ctypes.data)
    assert value>=0 and a[2]==n and abs(a[0]-D.volume)<1e-9
    return value/D.volume,len(z),0
def run(a,mode,m,s):
    x,D,k,r=a
    n=4*vec[m,D.d][1]
    if mode=='ALS':return Diagnostic(*a,n//8-1).integrate(n,s),n//8-1,0
    if mode=='Global Sobol':return strong.lines(*a,n,s).mean(),len(D.boxes),0
    if mode=='Grid sections':return grid(*a,n,s)
    if mode=='Boundary arcs':
        g,st=verify2d.integrate(*a)
        return g,int(st[2]),0
    if mode=='Ordered Voronoi':
        model=direct.Voronoi(*a)
        g,c=model.g,model.cells
        model.close()
        return g,c,0
    return sweep(*a,m,s,mode)
def prepare():
    assert all(k['num_threads']==1 for k in threadpool_info())
    if 'vec' not in globals():design()
    adaptive()
    for d in [2,4]:
        D=panel.Domain.unit(d)
        x=D.sample(96,873)
        a=(x,D,4,.18 if d==2 else .55)
        for method in M+(EX if d==2 else []):
            g,_,_=run(a,method,1024,22)
            assert 0<=g<=1
def trial(item):
    task,rep=item
    x,D=panel.load(task)
    a=(x,D,task['k'],task['rho'])
    assert D.contains(x).all() and len(x)==96 and a[2]==4
    s=seed('vol5',task['block'],rep)
    order=seed('order-vol5',task['name'],rep)
    rows=[]
    for j,mode in enumerate(np.random.default_rng(order).permutation(M+(EX if D.d==2 else []))):
        elapsed=0
        for m in stages:
            t=clock()
            g,units,pilot=run(a,mode,m,s)
            dt=clock()-t
            assert 0<=g<=1 and dt>0
            elapsed+=dt
            rows.append(dict(name=task['name'],dataset=task['dataset'],block=task['block'],layout=task['layout'],
                rep=rep,seed=s,order_seed=order,method=mode,order=j,stage=0 if mode in EX else m,
                lines=0 if mode in EX else 4*vec[m,D.d][1],estimate=g,cpu_ns=dt,cumulative_ns=elapsed,
                units=units,pilot=pilot))
            if mode in EX or (m>=16384 and elapsed>100_000_000) or args.smoke:break
    return rows
def main():
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    assert not (out/'stages.csv').exists()
    constants=design()
    prepare()
    tasks=json.loads((study/'tasks.json').read_text())
    assert len(tasks)==64
    if args.smoke:tasks=[next(t for t in tasks if t['dataset']==d) for d in ['lard','causal','shift','tless']]
    jobs=[(t,j) for t in tasks for j in range(1 if args.smoke else 3)]
    np.random.default_rng(5047).shuffle(jobs)
    sources=[P/'direct.py',P/'direct_voronoi.cpp',P/'verify2d.py',P/'panel.py',P/'als_odd.py',P/'experiments/design.py',
        *list((P/'methods').glob('*.cpp')),*list((P/'methods').glob('*.py')),study/'tasks.json',*list((P/'data/real').glob('*.npz'))]
    stamp=dict(versions=[platform.python_version(),np.__version__,scipy.__version__,subprocess.check_output(['g++','--version'],text=True).splitlines()[0]],
       workers=args.workers,cpus=sorted(os.sched_getaffinity(0)),threads=threadpool_info(),constants=constants,smoke=args.smoke,
       study_sha={str(f.relative_to(study)):sha(f) for f in sources},
       local_sha={s:sha(HERE/s) for s in ['protocol.md','run.py','adaptive.cpp']})
    (out/'manifest.json').write_text(json.dumps(stamp,indent=2))
    t=time.perf_counter()
    with ProcessPoolExecutor(args.workers,initializer=prepare) as pool,open(out/'stages.tmp','w',newline='') as f:
        for i,rows in enumerate(pool.map(trial,jobs)):
            if i==0:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
            w.writerows(rows)
            if i%8==0:
                f.flush();print(i+1,len(jobs),round(time.perf_counter()-t,1),flush=True)
    (out/'stages.tmp').replace(out/'stages.csv')
    print(sha(out/'stages.csv'),flush=True)
if __name__=='__main__':main()
