"""Fast M4 with exact local verification and sampling from undecided boxes."""
import ctypes as ct
import hashlib
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np


@lru_cache(None)
def native():
    src = Path(__file__).with_suffix('.cpp')
    ext = '.dll' if sys.platform == 'win32' else '.so'
    lib = src.with_name('_fastbox_' + hashlib.sha256(src.read_bytes()).hexdigest()[:12]+ext)
    if not lib.exists():
        tmp = lib.with_suffix('.'+str(os.getpid())+ext)
        subprocess.run([os.environ.get('CXX','g++'),'-O3','-std=c++17','-shared','-fPIC',
                        str(src),'-o',str(tmp)], check=True)
        os.replace(tmp,lib)
    dll = ct.CDLL(str(lib))
    P,I,D = ct.c_void_p,ct.c_int,ct.c_double
    dll.fb_build.argtypes = [P,I,I,P,P,I,P,I,D,I,P]
    dll.fb_build.restype = P
    dll.fb_free.argtypes = [P]
    dll.fb_free.restype = None
    dll.fb_query.argtypes = [P,P,P,I,P,I,P,D,P,I,I,P]
    dll.fb_query.restype = I
    return dll


def _draw(boxes, u, d):
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or u.shape[1]!=d+1 or not ((u>=0)&(u<1)).all():
        raise ValueError('need m by d+1 points in [0,1)')
    if not len(u):
        return np.empty((0,d))
    if not len(boxes):
        raise ValueError('zero unresolved volume')
    cdf = boxes[:,0]
    j = np.minimum(len(boxes)-1, np.searchsorted(cdf,u[:,0]*cdf[-1],side='right'))
    lo,hi = boxes[j,1:d+1],boxes[j,d+1:]
    q = lo+u[:,1:]*(hi-lo)
    # Endpoints have mass zero. Keep grid points off adjacent leaf/root faces.
    a = q<=lo
    q[a] = np.nextafter(lo[a],hi[a])
    a = q>=hi
    q[a] = np.nextafter(hi[a],lo[a])
    return q


def sample_m3(model,u):
    """Adapt the original batched M3 (or M4) to conditional box sampling."""
    n,d = len(model.left), model.boxes.shape[2]
    lo,hi = np.empty((n,d)),np.empty((n,d))
    lo[:len(model.boxes)] = model.boxes[:,0]
    hi[:len(model.boxes)] = model.boxes[:,1]
    for i in np.flatnonzero(model.left>=0):
        left,j = model.left[i],model.axis[i]
        lo[left:left+2],hi[left:left+2] = lo[i],hi[i]
        hi[left,j] = lo[left+1,j] = model.cut[i]
    keep = (model.left<0)&(model.cert<0)
    lo,hi = lo[keep],hi[keep]
    cumul = (hi-lo).prod(axis=1).cumsum()
    return _draw(np.column_stack([cumul,lo,hi]),u,d)


class FastBox:
    """Tree budget counts all nodes, including roots, as in M4."""
    def __init__(self,x,dom,k,rho,budget):
        self.x = x = np.array(x, dtype='d', order='C', copy=True)
        self.boxes = b = np.array(dom.boxes,dtype='d',order='C',copy=True)
        if x.ndim!=2 or x.shape[1]!=dom.d or not dom.contains(x).all():
            raise ValueError('invalid training points')
        if not (len(b)<=budget<2**31 and int(budget)==budget and len(x)<2**31
                and 1<=k<2**31 and int(k)==k and np.isfinite(rho) and rho>=0):
            raise ValueError('invalid support rule or node budget')
        self.k,self.rho,self.d = int(k),float(rho),dom.d
        self.period = np.zeros(dom.d,dtype=np.int32)
        self.period[list(dom.periodic)] = 1
        mass = np.ascontiguousarray(dom.mass/dom.volume,dtype='d')
        out = np.empty(7)
        lib = native()
        p = lib.fb_build(x.ctypes.data,len(x),dom.d,b.ctypes.data,mass.ctypes.data,
                         len(b),self.period.ctypes.data,self.k,self.rho,int(budget),out.ctypes.data)
        if not p:
            raise RuntimeError('native M4 failed (allocation or resolution)')
        try:
            n,c,nu = map(int,out[3:6])
            self._start = n*32+8*nu
            self.z = np.ctypeslib.as_array((ct.c_ubyte*(self._start+4*c)).from_address(p)).copy()
        finally:
            lib.fb_free(p)
        self.lower,self.upper,self.ghat = map(float,np.clip(out[:3],0,1))
        self._nodes = n
        self.nbytes = self.z.nbytes+x.nbytes+b.nbytes+self.period.nbytes
        self.stats = dict(nodes=n,leaves=(n+len(b))//2,checks=int(out[6]),candidate_ids=c,
                          unresolved_leaves=nu//(1+2*dom.d),map_bytes=self.nbytes)

    def _query(self,q,mode):
        q = np.ascontiguousarray(q,dtype='d')
        if q.ndim!=2 or q.shape[1]!=self.d or not np.isfinite(q).all() or len(q)>=2**31:
            raise ValueError('invalid query matrix')
        out = np.empty(len(q),np.int8)
        b = self.boxes
        error = native().fb_query(self.z.ctypes.data,self.z.ctypes.data+self._start,
                                  self.x.ctypes.data,self.d,b.ctypes.data,len(b),self.period.ctypes.data,
                                  self.rho,q.ctypes.data,len(q),mode,out.ctypes.data)
        if error:
            raise ValueError('query outside domain')
        return out

    def predict(self,q):
        return self._query(q,0).view(bool)

    def certify(self,q):
        return self._query(q,1)

    def exact(self,q):
        return self._query(q,2).view(bool)

    def sample(self,u):
        a = self.z[self._nodes*32:self._start].view('d').reshape(-1,1+2*self.d)
        return _draw(a,u,self.d)
