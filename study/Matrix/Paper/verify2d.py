"""2D analytical area competitor. Numerical reference used only for scoring."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
from functools import lru_cache
import ctypes as ct, subprocess, hashlib
import numpy as np
from methods.domain import Domain
ROOT=Path(__file__).resolve().parent
@lru_cache()
def native():
    src=ROOT/'methods/arcs.cpp'
    obj=src.with_name('_arcs_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not obj.exists():
        tmp=obj.with_suffix('.%d.so'%os.getpid())
        subprocess.run([os.getenv('CXX','g++'),'-std=c++17','-O3','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,obj)
    f=ct.CDLL(str(obj)).arcs
    P=ct.c_void_p
    I=ct.c_int
    f.argtypes=[P,I,I,ct.c_double,P,I,I,P]
    f.restype=ct.c_double
    return f
def integrate(x,dom,k,r):
    x=np.ascontiguousarray(x,dtype=np.float64)
    boxes=np.ascontiguousarray(dom.boxes,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=2 or dom.d!=2 or not np.isfinite(x).all():
        raise ValueError('Planar finite coordinates required')
    if k<1 or not np.isfinite(r) or r<0:
        raise ValueError('Invalid threshold')
    if dom.periodic and (dom.periodic!=(0,) or r>.5 or np.any((x[:,0]<0)|(x[:,0]>1))):
        raise ValueError('Only the first coordinate may be periodic, with 0<=x<=1 and r<=.5')
    stats=np.zeros(3,dtype=np.int64)
    g=native()(x.ctypes.data,len(x),int(k),float(r),boxes.ctypes.data,len(boxes),
               int(bool(dom.periodic)),stats.ctypes.data)
    if not -1e-11<=g<=1+1e-11:raise ArithmeticError(g)
    return min(1.,max(0.,g)),stats

def checks():
    unit=Domain.unit(2)
    cyl=Domain.unit(2,(0,))
    r=.2; area=np.pi*r*r
    lens=(2*np.pi/3-np.sqrt(3)/2)*r*r
    parts=Domain([[[0.,0.],[.4,1.]],[[.4,0.],[1.,1.]]])
    checks=[([[.5,.5]],unit,1,r,area),([[.5,.5]],unit,2,r,0.),
            ([[0.,0.]],unit,1,r,area/4),([[1.,.5]],unit,1,r,area/2),
            ([[.5,.5]]*4,unit,3,r,area),([[.5,.5]],unit,1,1,1.),
            ([[.3,.5],[.7,.5]],unit,2,r,0),([[.5,.5]],parts,1,r,area),
            ([[.4,.5],[.6,.5]],unit,2,r,lens),([[.4,.5],[.6,.5]],unit,1,r,2*area-lens),
            ([[0.,.5]],cyl,1,r,area),([[.9,.5],[.1,.5]],cyl,2,r,lens),
            ([[0.,.5],[1.,.5]],cyl,2,r,area),([[.2,.5]],cyl,1,.5,np.pi/4)]
    for x,dom,k,r,a in checks:
        g,st=integrate(x,dom,k,r)
        np.testing.assert_allclose(1-g,a,rtol=0.,atol=2e-12)
    return len(checks)

if __name__=='__main__':print(checks(),'closed form checks')
