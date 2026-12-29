"""Lossy 16-bit per-leaf plane maps with optional certified side slabs."""
import ctypes as ct
import os, sys, subprocess, hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(None)
def native():
    src=Path(__file__).with_suffix('.cpp')
    suffix='.dll' if sys.platform=='win32' else '.so'
    lib=src.with_name('_flats_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+suffix)
    if not lib.exists():
        tmp=lib.with_suffix(f'.{os.getpid()}'+suffix)
        subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-shared','-fPIC',
                        str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,lib)
    dll=ct.CDLL(str(lib))
    P,I,D=ct.c_void_p,ct.c_int,ct.c_double
    dll.flats_fit.argtypes=[P,I,P,P,I,P,D,P,I,P,P,P,P]
    dll.flats_fit.restype=P
    dll.flats_free.argtypes=[P]
    dll.flats_free.restype=None
    dll.flats_query.argtypes=[P,P,P,P,P,P,P,I,I,P,I,I,I,P]
    dll.flats_query.restype=I
    return dll


class Flats:
    """Compile a FastBox into a local plane map, discarding the original index."""
    def __init__(self,fastbox,linear=False):
        f=fastbox
        self.d=d=f.d
        if not 1<=d<=16 or int(f.period.sum())>3:
            raise ValueError('expected 1-16 axes and at most three cyclic axes')
        self.linear=bool(linear)
        self.boxes=f.boxes.copy()
        self.k=f.k
        self.rho=f.rho
        n=f._nodes
        bounds=f.z[n*32:f._start].view('d').reshape(-1,1+2*d)[:,1:]
        nu=len(bounds)
        self.tight=None
        self.sides=None
        if getattr(f,'tight',None) is not None:
            tight=np.array(f.tight,dtype='d',order='C',copy=True)
            sides=np.array(f.sides,dtype='i1',order='C',copy=True)
            if tight.shape!=(nu,2*d) or sides.shape!=tight.shape:
                raise ValueError('tight and sides must match unresolved leaves')
            if not (np.isfinite(tight).all() and (tight[:,:d]>=bounds[:,:d]).all()
                    and (tight[:,d:]<=bounds[:,d:]).all() and (tight[:,d:]>=tight[:,:d]).all()):
                raise ValueError('tight must lie inside each leaf')
            changed=tight!=bounds
            sides[~changed]=-1
            if not ((sides[changed]==0)|(sides[changed]==1)).all():
                raise ValueError('cut sides must be decided')
            self.tight,self.sides=tight,sides
            bounds=tight
        b=np.ascontiguousarray(bounds,dtype='d')
        self.tree=np.empty((n,16),np.uint8)
        self.leaves=np.empty((nu,40),np.uint8)
        self.coords=np.empty((nu,2*d))
        out=np.empty(4)
        lib=native()
        p=lib.flats_fit(f.z.ctypes.data,n,f.z.ctypes.data+f._start,f.x.ctypes.data,d,
            f.period.ctypes.data,self.rho,b.ctypes.data,int(linear),self.tree.ctypes.data,
            self.leaves.ctypes.data,self.coords.ctypes.data,out.ctypes.data)
        if not p:
            raise RuntimeError('flats allocation or offset error')
        try:
            self.coef=np.ctypeslib.as_array((ct.c_int16*int(out[0])).from_address(p)).copy()
        finally:
            lib.flats_free(p)
        assert int(out[3])==nu
        self.nbytes=sum(a.nbytes for a in vars(self).values() if isinstance(a,np.ndarray))
        self.stats=dict(nodes=n,unresolved_leaves=nu,coeff_words=len(self.coef),multiple_images=int(out[1]),
                        worst_bound=float(out[2]),map_bytes=self.nbytes,linear=self.linear)
    def _read(self,q,cert):
        q=np.ascontiguousarray(q,dtype='d')
        if q.ndim!=2 or q.shape[1]!=self.d or not np.isfinite(q).all() or len(q)>=2**31:
            raise ValueError('invalid queries')
        y=np.empty(len(q),np.int8)
        a,b=(None,None) if self.tight is None else (self.tight.ctypes.data,self.sides.ctypes.data)
        rc=native().flats_query(self.tree.ctypes.data,self.leaves.ctypes.data,self.coords.ctypes.data,
            self.coef.ctypes.data,a,b,self.boxes.ctypes.data,len(self.boxes),self.d,q.ctypes.data,
            len(q),self.linear,cert,y.ctypes.data)
        if rc:raise ValueError('query outside domain')
        return y
    def predict(self,q):
        return self._read(q,0).view(bool)
    def certify(self,q):
        return self._read(q,1)
