"""ALS residual integration. Fraction relative to the full admissible domain."""
import numpy as np, ctypes as ct,os,hashlib,subprocess
from pathlib import Path
from functools import lru_cache
from scipy.stats import qmc
from .als import ALS
from .fastbox import FastBox
@lru_cache(None)
def native():
    src=Path(__file__).with_name('residual.cpp')
    dst=src.with_name('_residual_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run([os.environ.get('CXX','g++'),'-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,dst)
    lib=ct.CDLL(str(dst));P,I,D=ct.c_void_p,ct.c_int,ct.c_double
    lib.sample.argtypes=[P,I,P,I,P];lib.sample.restype=D
    lib.integrate_cells.argtypes=[P,I,I,P,I,I,P,I,D,P,I,I,I,P];lib.integrate_cells.restype=D
    return lib

def sample(o,u):
    d=o.dom.d
    u=np.ascontiguousarray(u,dtype=float)
    if u.ndim!=2 or u.shape[1]!=d+1 or not np.all((u>=0)&(u<1)):raise ValueError('uniform coordinates required')
    if o.upper<=o.lower:return np.empty((0,d))
    q=np.empty((len(u),d))
    mass=native().sample(o.z.ctypes.data,d,u.ctypes.data,len(u),q.ctypes.data)
    assert abs(mass/o.dom.volume-(o.upper-o.lower))<1e-9 and np.isfinite(q).all()
    return q
def points(o,x,dom,k,r,m,seed):
    w=o.upper-o.lower
    if w<=1e-14:return o.lower
    u=qmc.Sobol(dom.d+1,scramble=True,seed=seed).random_base2((m-1).bit_length())[:m]
    q=sample(o,u) if isinstance(o,ALS) else o.sample(u)
    return o.lower+w*(dom.dk(x,q,k)>r).mean()
def integrate(o,x,dom,k,r,m,seed,longest=False):
    if not isinstance(o,(ALS,FastBox)):raise TypeError
    if o.k!=k or o.rho!=r or not isinstance(m,int) or m<=0:raise ValueError
    d=dom.d;xx=np.ascontiguousarray(x,dtype=float)
    if d<2 or xx.ndim!=2 or xx.shape[1]!=d or not dom.contains(xx).all():raise ValueError
    if isinstance(o,ALS):
        if not np.array_equal(o.dom.boxes,dom.boxes) or o.dom.periodic!=dom.periodic:raise ValueError
        z=o.z;kind=0;count=0
    else:
        if not np.array_equal(o.boxes,dom.boxes) or tuple(np.flatnonzero(o.period))!=dom.periodic:raise ValueError
        z=np.ascontiguousarray(o.z[o._nodes*32:o._start].view('d').reshape(-1,2*d+1)[:,1:])
        kind=1;count=len(z)
    u=qmc.Sobol(d-1,scramble=True,seed=seed).random_base2((m-1).bit_length())[:m]
    mask=np.zeros(d,'i');mask[list(dom.periodic)]=1
    a=np.zeros(4)
    extra=native().integrate_cells(z.ctypes.data,kind,count,xx.ctypes.data,len(xx),d,mask.ctypes.data,k,r,u.ctypes.data,m,seed^0x5482aced,int(longest),a.ctypes.data)
    if extra<0:raise ValueError('m must be >= number of positive unresolved cells')
    assert abs(a[0]/dom.volume-(o.upper-o.lower))<1e-9
    g=o.lower+extra/dom.volume
    assert o.lower-1e-11<=g<=o.upper+1e-11
    return g,dict(strata=int(a[1]),lines=int(a[2]),iid_var_limit=a[3]/dom.volume**2)
