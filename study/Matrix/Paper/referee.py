"""Independent replicated, stratified RQMC area and exact held-out point labels."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import ctypes as ct,hashlib,subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.stats import qmc,t
from experiments.design import seed
HOME=Path(__file__).resolve().parent
@lru_cache()
def native():
    src=HOME/'referee.cpp'
    obj=src.with_name('_ref_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not obj.is_file():
        tmp=obj.with_suffix('.%d.so'%os.getpid())
        subprocess.run([os.getenv('CXX','g++'),'-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,obj)
    f=ct.CDLL(str(obj)).evaluate
    P,I,F=ct.c_void_p,ct.c_int,ct.c_double
    f.argtypes=[P,I,P,I,I,F,F,F,I,I];f.restype=F
    return f

def area(d,x,dom,power,reps,stream):
    axis={'causal':3,'lard':1,'shift':0,'tless':1}[d['dataset']]
    other=[j for j in range(dom.d) if j!=axis]
    assert not dom.periodic or (dom.periodic==(0,) and other[0]==0)
    z=np.ascontiguousarray(x[:,other+[axis]],dtype='d')
    out=np.zeros(reps);f=native()
    seeds=np.zeros((reps,len(dom.boxes)),dtype=np.uint32)
    for root,(lo,hi) in enumerate(dom.boxes):
        weight=dom.mass[root]/dom.volume
        exp=power if len(dom.boxes)==1 else power-[2,2,1][root]
        for j in range(reps):
            s=seed('independent-area',stream,d['name'],root,j)
            seeds[j,root]=s
            u=qmc.Sobol(dom.d-1,scramble=True,seed=s,bits=48).random_base2(exp)
            a=np.ascontiguousarray(lo[other]+u*(hi[other]-lo[other]),dtype='d')
            out[j]+=weight*f(z.ctypes.data,len(z),a.ctypes.data,len(a),d['k'],d['rho'],lo[axis],hi[axis],dom.d,int(bool(dom.periodic)))
    assert np.all((out>=-1.e-12)&(out<=1.+1.e-12))
    return np.clip(out,0,1),seeds,axis

def interval(a):
    return float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))

def interval_test():
    """Compare the two sorted lists against direct segment counting."""
    rng=np.random.default_rng(55)
    f=native()
    for n in (1,2,3,10,192):
        for i in range(150):
            z=rng.random((n,2));q=rng.random((1,1));k=int(rng.integers(1,9))
            rho=rng.random();a,b=sorted(rng.random(2))
            circ=i%2;rad=np.abs(z[:,0]-q[0,0])
            if circ:rad=np.minimum(rad,1-rad)
            width=np.sqrt(np.clip(rho**2-rad**2,0,None))
            lo=np.maximum(a,z[:,1]-width);hi=np.minimum(b,z[:,1]+width)
            cuts=np.unique(np.r_[a,b,lo[lo<hi],hi[lo<hi]])
            mid=(cuts[1:]+cuts[:-1])/2
            y=((mid[:,None]>=lo)&(mid[:,None]<=hi)).sum(1)<k
            exact=np.diff(cuts)[y].sum()/(b-a)
            est=f(z.ctypes.data,n,q.ctypes.data,len(q),k,rho,a,b,2,circ)
            if abs(est-exact)>1.e-9:raise AssertionError((i,n,k,est,exact))

def analytic2d(x,dom,k,rho):
    """Green integral on arcs and the right edge. Only 2D, single root, first axis cyclic or linear."""
    if dom.d!=2 or len(dom.boxes)!=1 or dom.periodic not in ((),(0,)) or (dom.periodic and rho>=.5):
        raise ValueError("Unsupported 2D check")
    native()
    src=HOME/'referee.cpp'
    obj=src.with_name('_ref_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    fn=ct.CDLL(str(obj)).green
    P,I,F=ct.c_void_p,ct.c_int,ct.c_double
    fn.argtypes=[P,I,I,F,P,I];fn.restype=F
    z=np.ascontiguousarray(x,dtype='d')
    b=np.ascontiguousarray(dom.boxes,dtype='d')
    if z.ndim!=2 or z.shape[1]!=2 or not dom.contains(z).all():raise ValueError("Invalid x")
    return fn(z.ctypes.data,len(z),k,rho,b.ctypes.data,int(bool(dom.periodic)))

def check2d():
    from methods.domain import Domain
    a=.25
    for points,k,cyc,fraction in [
            ([[.5,.5]],1,0,1),([[.5,.5],[.5,.5]],2,0,1),
            ([[.5,.5],[.5,.5]],3,0,0),([[0,0]],1,0,.25),([[1,1]],1,0,.25),
            ([[0,.5]],1,1,1),([[.25,.5],[.75,.5]],2,0,0),
            ([[.25,.5],[.75,.5]],1,0,2)]:
        g=analytic2d(points,Domain.unit(2,(0,) if cyc else ()),k,a)
        assert abs(g-(1-fraction*np.pi*a*a))<1.e-12
    # Two centers distance r apart. The lens is two sectors minus two triangles.
    for k,fraction in [(2,2*np.pi/3-np.sqrt(3)/2),(1,4*np.pi/3+np.sqrt(3)/2)]:
        g=analytic2d([[.375,.5],[.625,.5]],Domain.unit(2),k,a)
        assert abs(g-(1-fraction*a*a))<1.e-12

if __name__=='__main__':
    interval_test();check2d();print('Reference checks passed')
