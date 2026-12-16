"""Direct continuous-coverage and categorical-coverage adaptations.

Run python direct.py, or python direct.py --selftest for small geometry/MUP checks.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import ctypes as ct
import hashlib
import itertools
from functools import lru_cache
from pathlib import Path
import subprocess,sys,time
import numpy as np
import pandas as pd
from experiments.design import seed
from methods.baselines import fit_m2_exp,_iid
from methods.domain import Domain
from methods import fastbox,peel,flats
from referee import analytic2d
import panel
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
REPS=3
BLIND=131072
VALID=32768
EPS=.01
CAP=131072
BINS=(2,3,4,5,6,8,10)
VOR='Voronoi-2D'
MD='MD-double'
ALS='ALS-Q16'
MUP='MUP-grid'

@lru_cache(None)
def native():
    cpp=ROOT/'direct_voronoi.cpp'
    so=ROOT/('_direct_'+hashlib.sha256(cpp.read_bytes()).hexdigest()[:12]+'.so')
    if not so.exists():
        tmp=so.with_suffix('.%d.so'%os.getpid())
        subprocess.run([os.getenv('CXX','g++'),'-std=c++17','-O3','-shared','-fPIC',str(cpp),'-o',str(tmp)],check=True)
        os.replace(tmp,so)
    lib=ct.CDLL(str(so))
    I,P,F=ct.c_int,ct.c_void_p,ct.c_double
    lib.direct_build.argtypes=[P,I,I,F,I,P,P];lib.direct_build.restype=P
    lib.direct_predict.argtypes=[P,P,I,P];lib.direct_predict.restype=I
    lib.direct_free.argtypes=[P];lib.direct_free.restype=None
    return lib

class Voronoi:
    def __init__(self,x,dom,k,rho):
        if dom.d!=2 or len(dom.boxes)!=1 or dom.periodic not in ((),(0,)) or not 0<k<=len(x) or not dom.contains(x).all():
            raise ValueError('one 2D root, period x or nonperiodic and k in [1,n]')
        lib=native()
        self.box=np.ascontiguousarray(dom.boxes,dtype='d')
        x=np.ascontiguousarray(x,dtype='d')
        s=np.zeros(3)
        self.handle=lib.direct_build(x.ctypes.data,len(x),k,rho,int(bool(dom.periodic)),self.box.ctypes.data,s.ctypes.data)
        if not self.handle:raise MemoryError
        self.partition_error=abs(s[0]-dom.volume)
        self.g=1.-s[1]/dom.volume
        self.cells=int(s[2])
        assert self.partition_error<1.e-10 and -1.e-10<=self.g<=1+1.e-10
    def predict(self,q):
        q=np.ascontiguousarray(q,dtype='d')
        if q.ndim!=2 or q.shape[1]!=2 or len(q)>2**31-1:raise ValueError
        out=np.empty(len(q),dtype=np.uint8)
        self.fallback=native().direct_predict(self.handle,q.ctypes.data,len(q),out.ctypes.data)
        return out.view(bool)
    def close(self):
        if self.handle:native().direct_free(self.handle);self.handle=None
    def __del__(self):
        if getattr(self,'handle',None):self.close()

def cell(x,nb,periodic):
    if periodic:
        x=x.copy()
        x[:,periodic]%=1.
    return np.ravel_multi_index(np.minimum(np.floor(nb*x).astype(int),nb-1).T,(nb,)*x.shape[1])

class MupGrid:
    """Exact MUP union queried by full-cell counts. Threshold and bins
    tuned on an internal set for maximum missing-class F1 (same as IoU)."""
    def __init__(self,x,dom,k,rho,s):
        v=_iid(dom,VALID,np.random.default_rng(s))
        y=dom.dk(x,v,k)>rho
        self.periodic=dom.periodic
        self.history=[]
        for nb in BINS:
            counts=np.bincount(cell(x,nb,dom.periodic),minlength=nb**dom.d)
            c=counts[cell(v,nb,dom.periodic)]
            # tau=0..N+1 includes constant baselines. A point is uncovered if c<tau.
            tp=np.r_[0,np.cumsum(np.bincount(c[y],minlength=len(x)+1))]
            fp=np.r_[0,np.cumsum(np.bincount(c[~y],minlength=len(x)+1))]
            den=int(y.sum())+tp+fp
            f=np.divide(2*tp,den,out=np.ones_like(tp,dtype=float),where=den>0)
            best=int(np.argmax(f))
            self.history.append(dict(bins=nb,tau=best,internal_f1=float(f[best]),
                                     internal_error=float((fp[best]+y.sum()-tp[best])/len(y))))
            if len(self.history)==1 or f[best]>self.internal:
                self.internal=float(f[best]);self.nb=nb;self.tau=best;self.lookup=counts<best
    def predict(self,q):
        return self.lookup[cell(q,self.nb,self.periodic)]

def metrics(y,z):
    tp=int((z&y).sum()); fn=int(y.sum())-tp; fp=int(z.sum())-tp
    return dict(tp=tp,fn=fn,fp=fp,tn=len(y)-tp-fn-fp,
                precision=tp/(tp+fp) if tp+fp else np.nan,
                recall=tp/(tp+fn) if tp+fn else np.nan,
                iou=tp/(tp+fp+fn) if tp+fp+fn else 1,
                f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else 1,
                error=(fp+fn)/len(y))

def selftest():
    from itertools import product,combinations
    rng=np.random.default_rng(709)
    # Check equivalence with explicitly enumerating all maximal patterns.
    for dd in [2,4]:
        for nb in (2,3):
            x=rng.random((50,dd))
            p=np.array(list(product(range(nb),repeat=dd)))
            complete=np.bincount(cell(x,nb,()),minlength=nb**dd)
            patterns=np.array(list(product(range(-1,nb),repeat=dd)))
            match=((patterns[:,None,:]==-1)|(patterns[:,None,:]==p[None,:,:])).all(axis=2)
            c=match@complete
            for tau in (0,1,2,5,51):
                mup=[]
                for m in np.flatnonzero(c<tau):
                    a=patterns[m]
                    parents=(patterns==a)|((patterns==-1)&(a!=-1))
                    direct=parents.all(axis=1)&((patterns!=a).sum(axis=1)==1)
                    if (c[direct]>=tau).all():mup.append(m)
                assert np.array_equal(match[mup].any(axis=0),complete<tau)
    cases=0
    for period in [(),(0,)]:
        dom=Domain.unit(2,period)
        for n in [5,12,24]:
            for k in [1,2,4]:
                for x in [rng.random((n,2)),rng.integers(0,5,(n,2))*.25]:
                    q=rng.random((4096,2));r=.218
                    w=Voronoi(x,dom,k,r)
                    assert np.array_equal(w.predict(q),dom.dk(x,q,k)>r)
                    if not period or (x[:,0]<1.).all():
                        assert abs(w.g-analytic2d(x,dom,k,r))<2.e-10
                    w.close();cases+=1
    print('Passed 20 discrete MUP cases and',cases,'ordered Voronoi cases.',flush=True)

if __name__=='__main__' and '--selftest' in sys.argv:
    selftest()

def construct(method,x,dom,k,rho,s):
    if method==MD:
        return fit_m2_exp(x,dom,k,rho,s,start=1024,cap=CAP,eps=EPS,audit=VALID)
    if method==MUP:return MupGrid(x,dom,k,rho,s)
    if method==VOR:return Voronoi(x,dom,k,rho)
    if method==ALS:
        return flats.Flats(peel.Strips(fastbox.FastBox(x,dom,k,rho,2047),dom).model)
    raise KeyError(method)

def run():
    native();fastbox.native();peel.native();flats.native()
    # Preload libraries, avoid first-use dispatch in timed construction.
    xx=Domain.unit(2).sample(40,1189)
    for m in (ALS,MD,MUP,VOR):
        tmp=construct(m,xx,Domain.unit(2),1,.24,3921)
        tmp.predict(xx);del tmp
    items=panel.jobs('main')
    np.random.default_rng(4047).shuffle(items)
    rows=[];hist=[];grids=[]
    for j,d in enumerate(items):
        x,dom=panel.load(d);k=d['k'];rho=d['rho']
        qs=seed('P3-blind',d['block'])
        q=dom.sample(BLIND,qs);y=dom.dk(x,q,k)>rho
        if dom.d==2:g=analytic2d(x,dom,k,rho)
        methods=[MD,MUP,ALS]+([VOR] if dom.d==2 else [])
        for rep in range(REPS):
            s=seed('direct-coverage',d['block'],rep)
            np.random.default_rng(s).shuffle(methods)
            for m in methods:
                info=dict(dataset=d['dataset'],block=d['block'],layout=d['layout'],
                          name=d['name'],method=m,rep=rep,seed=s,qseed=qs)
                t=time.process_time_ns()
                o=construct(m,x,dom,k,rho,s)
                t1=time.process_time_ns()
                z=o.predict(q)
                t2=time.process_time_ns()
                score=metrics(y,z)
                extra={}
                if m==MD:
                    a=o.stats
                    extra=dict(internal_ok=int(a['met_eps']),internal_error=a['iterations'][-1]['err'],
                               anchors=a['anchors'],total_anchors=a['total_anchors'],cycles=len(a['iterations']),
                               leaves=a['leaves'],valid_n=VALID)
                    hist.extend(dict(**info,**b) for b in a['iterations'])
                if m==MUP:
                    extra=dict(bins=o.nb,tau=o.tau,internal_f1=o.internal,valid_n=VALID)
                    grids.extend(dict(**info,**a,chosen=int(o.nb==a['bins'])) for a in o.history)
                if m==VOR:
                    extra=dict(cells=o.cells,fallback=o.fallback,partition_error=o.partition_error,
                               voronoi_g=o.g,green_g=g,area_error=abs(g-o.g))
                    assert score['error']==0 and abs(g-o.g)<1.e-10
                    o.close()
                rows.append(dict(**info,**score,build_ms=(t1-t)*1.e-6,query_ms=(t2-t1)*1.e-6,
                                 total_ms=(t2-t)*1.e-6,blind_ok=int(score['error']<=EPS),
                                 joint_ok=int(score['error']<=EPS and score['recall']>=.95),**extra))
                del o
        print(j+1,d['name'],round(time.process_time(),1),flush=True)
    R.mkdir(exist_ok=True)
    pd.DataFrame(hist).to_csv(R/'direct_trace.csv',index=False)
    pd.DataFrame(grids).to_csv(R/'direct_grid.csv',index=False)
    pd.DataFrame(rows).to_csv(R/'direct.csv',index=False)
    summarize()

def summarize():
    z=pd.read_csv(R/'direct.csv')
    fields=['iou','recall','precision','f1','error','blind_ok','joint_ok','internal_ok','internal_error',
            'anchors','total_anchors','build_ms','query_ms','total_ms']
    block=z.groupby(['dataset','name','method'])[fields].mean().reset_index()
    a=pd.concat([block,block.assign(dataset='All')])
    # A 2D-only implementation cannot contribute a four-source aggregate.
    a.loc[(a.dataset=='All')&(a.method=='Voronoi-2D'),'dataset']='2D'
    out=a.groupby(['dataset','method'])[fields].mean()
    out['tasks']=a.groupby(['dataset','method']).size()
    out.to_csv(R/'direct_summary.csv')
    z2=z[z.dataset.isin(['shift','tless'])]
    z2.groupby('method')[fields].mean().to_csv(R/'direct_2d.csv')
    print(out.round(6).to_string())

if __name__=='__main__' and '--selftest' not in sys.argv:
    if '--summary' in sys.argv:summarize()
    else:run()
