"""Terminal adaptive line sections for fast residual estimates and reduced local maps."""
from methods.fastbox import FastBox
from methods.integrator import native as int_native
from functools import lru_cache
from pathlib import Path
import os,subprocess,hashlib,ctypes as ct
import numpy as np
from scipy.stats import qmc
@lru_cache(None)
def native():
    src=Path(__file__).with_suffix('.cpp')
    dst=src.with_name('_one_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run([os.environ.get('CXX','g++'),'-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,dst)
    p=ct.CDLL(str(dst));P,I,D=ct.c_void_p,ct.c_int,ct.c_double
    p.peel.argtypes=[P,I,P,P,I,P,P,D,P,P,P];p.peel.restype=None
    return p
class Strips:
    def __init__(self,b,dom):
        import copy
        if not isinstance(b,FastBox) or not np.array_equal(b.boxes,dom.boxes) or tuple(np.flatnonzero(b.period))!=dom.periodic:raise ValueError
        self.model=b=copy.copy(b)
        self.dom=dom
        t=np.empty((b.stats['unresolved_leaves'],2*dom.d));s=np.full(t.shape,-1,'i1')
        stats=np.zeros(4)
        native().peel(b.z.ctypes.data,b._nodes,b.z.ctypes.data+b._start,b.z.ctypes.data+32*b._nodes,
            dom.d,b.period.ctypes.data,b.x.ctypes.data,b.rho,t.ctypes.data,s.ctypes.data,stats.ctypes.data)
        left=np.prod(t[:,dom.d:]-t[:,:dom.d],axis=1).sum()/dom.volume
        assert abs(left+stats[1]/dom.volume-(b.upper-b.lower))<1e-9
        self.lower=b.lower+stats[0]/dom.volume;self.upper=self.lower+left
        self.stats=dict(work=stats[2],strips=stats[3],unresolved=left)
        self.tight=b.tight=t;b.sides=s
