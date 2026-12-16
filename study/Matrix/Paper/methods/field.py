"""Continuous signed distance on local grids, with unchanged support certificates."""
import os, sys, subprocess, hashlib, ctypes as ct
from pathlib import Path
from functools import lru_cache
import numpy as np
from .als import ALS
from .fastbox import FastBox

@lru_cache(None)
def native():
    src=Path(__file__).with_suffix('.cpp')
    suffix='.dll' if sys.platform=='win32' else '.so'
    lib=src.with_name('_field_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+suffix)
    if not lib.exists():
        temp=lib.with_suffix(f'.{os.getpid()}'+suffix)
        subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-shared','-fPIC',str(src),'-o',str(temp)],check=True)
        os.replace(temp,lib)
    obj=ct.CDLL(str(lib))
    P,I=ct.c_void_p,ct.c_int
    obj.field_query.argtypes=[P,I,I,P,I,P,P,P,P,I,I,P]
    obj.field_query.restype=I
    obj.field_bounds.argtypes=[P,I,I,P,P]
    obj.field_bounds.restype=I
    obj.field_unique.argtypes=[P,I,I,P,P]
    obj.field_unique.restype=I
    return obj

def _global_counts(dom,budget):
    """Use nearly equal physical mesh widths and integer vertex counts."""
    widths=dom.boxes[:,1]-dom.boxes[:,0]
    desired=dom.mass/dom.volume*budget
    scale=((np.maximum(desired,1)/dom.mass)**(1/dom.d))[:,None]
    counts=np.maximum(2,np.rint(widths*scale).astype(int))
    for c,w,target in zip(counts,widths,desired):
        # Choose successively closer integer products, favouring isotropy on ties.
        while True:
            cur=int(np.prod(c))
            best=(abs(cur-target),float(np.ptp(w/(c-1))))
            choice=None
            sign=1 if cur<target else -1
            for j in range(len(c)):
                first=c[j]+sign
                if first<2:continue
                nc=c.copy();nc[j]=first
                key=(abs(cur//int(c[j])*first-target),float(np.ptp(w/(nc-1))))
                if key<best:best,choice=key,j
            if choice is None:break
            c[choice]+=sign
    return counts

class Field:
    """Only numerical map arrays survive fitting, with no access to training rows."""
    def __init__(self,model,x,dom,k,rho,levels=None):
        self.d=d=dom.d
        self.roots=roots=np.array(dom.boxes,dtype='d',order='C',copy=True)
        x=np.ascontiguousarray(x,dtype='d')
        if not 1<=d<=8 or x.ndim!=2 or x.shape[1]!=d or not dom.contains(x).all():
            raise ValueError('expected 1 to 8 axes and legal training coordinates')
        if k<1 or int(k)!=k or rho<0 or not np.isfinite(rho):
            raise ValueError('invalid k or rho')
        nroot=len(roots)
        self.lower=self.upper=None
        if isinstance(model,(int,np.integer)):
            if model<0:raise ValueError('negative grid budget')
            self.kind=0
            self.z=np.empty(0)
            self.leaf=np.arange(nroot,dtype=np.int32)
            bounds=roots.reshape(nroot,2*d)
            counts=_global_counts(dom,int(model))
        else:
            if k!=model.k or rho!=model.rho:raise ValueError('support rules must agree')
            self.lower,self.upper=model.lower,model.upper
            if isinstance(model,ALS):
                self.kind=1
                if not np.array_equal(model.dom.boxes,roots) or model.dom.periodic!=dom.periodic:
                    raise ValueError('ALS domain mismatch')
                n=int(model.z[4])
                start=6+12*int(model.z[5])
                self.z=model.z[start:].copy()
                self.z[:n]-=start
                self.leaf=np.empty(n,dtype=np.int32)
                buf=np.empty((n,2*d))
                use=native().field_bounds(self.z.ctypes.data,d,n,self.leaf.ctypes.data,buf.ctypes.data)
                bounds=buf[:use]
            elif isinstance(model,FastBox):
                self.kind=2
                if not np.array_equal(model.boxes,roots) or tuple(np.flatnonzero(model.period))!=dom.periodic:
                    raise ValueError('FastBox domain mismatch')
                n=model._nodes
                self.z=model.z[:32*n].copy()
                nodes=self.z.view(np.dtype([('cut','f8'),('left','i4'),('axis','i4'),('first','i4'),
                          ('count','i4'),('need','i4'),('cert','i1'),('pred','i1'),('pad','i2')]))
                keep=(nodes['left']<0)&(nodes['cert']<0)
                self.leaf=np.full(n,-1,dtype=np.int32)
                self.leaf[keep]=np.arange(keep.sum(),dtype=np.int32)
                bounds=model.z[32*n:model._start].view('d').reshape(-1,2*d+1)[:,1:]
                if len(bounds)!=keep.sum():raise ValueError('invalid unresolved leaf count')
            else:raise TypeError('expected ALS, FastBox or an integer global vertex budget')
            if levels is None:levels=5 if d<=2 else 3
            if int(levels)!=levels or not 2<=levels<=256:raise ValueError('invalid vertex count')
            counts=np.full((len(bounds),d),int(levels),dtype=np.int64)
        sizes=np.prod(counts,axis=1,dtype=np.int64)
        self.points=int(sizes.sum())
        if self.points>100_000_000 or (sizes<1).any():raise ValueError('vertex count exceeds implementation limits')
        self.grid=np.ascontiguousarray(np.column_stack((bounds,counts,np.cumsum(sizes)-sizes)),dtype='d')
        self.vertices=self.points
        self.values=np.empty(self.vertices)
        if self.vertices:
            allq=np.empty((self.vertices,d))
            for count in np.unique(counts,axis=0):
                # Precompute the tensor unit grid once per shape. Chunk leaves.
                sel=np.flatnonzero((counts==count).all(axis=1))
                unit=np.indices(tuple(count),dtype=float).reshape(d,-1).T/(count-1)
                chunk=max(1,65536//len(unit))
                for start in range(0,len(sel),chunk):
                    ids=sel[start:start+chunk]
                    lo,hi=bounds[ids,None,:d],bounds[ids,None,d:]
                    q=np.minimum(hi,lo+(hi-lo)*unit)
                    off=self.grid[ids,-1].astype(int)
                    if np.all(np.diff(off)==len(unit)):
                        allq[off[0]:off[0]+len(ids)*len(unit)]=q.reshape(-1,d)
                    else:
                        allq[off[:,None]+np.arange(len(unit))]=q
            # Exact seam equivalence and exact vertex reuse apply to all methods.
            for j in dom.periodic:
                allq[allq[:,j]==1.,j]=0.
            first=np.empty(self.vertices,dtype=np.int32)
            inv=np.empty_like(first)
            self.points=native().field_unique(allq.ctypes.data,self.vertices,d,first.ctypes.data,inv.ctypes.data)
            if self.points<0:raise MemoryError('vertex cache failed')
            if k<=len(x):
                q=allq[first[:self.points]]
                self.values=dom.dk(x,q,k)[inv]-rho
            else:
                self.values.fill(1.)
                self.points=0
        self.nbytes=sum(a.nbytes for a in [self.z,self.roots,self.grid,self.values,self.leaf])
        self.stats=dict(points=self.points,vertices=self.vertices,grids=len(bounds),map_bytes=self.nbytes)
    def _query(self,q,cert):
        a=np.ascontiguousarray(q,dtype='d')
        if a.ndim!=2 or a.shape[1]!=self.d or not np.isfinite(a).all() or len(a)>=2**31:
            raise ValueError('invalid query matrix')
        out=np.empty(len(a),dtype=np.int8)
        e=native().field_query(self.z.ctypes.data,self.kind,self.d,self.roots.ctypes.data,
                len(self.roots),self.leaf.ctypes.data,self.grid.ctypes.data,self.values.ctypes.data,
                a.ctypes.data,len(a),cert,out.ctypes.data)
        if e==-1:raise ValueError('query outside domain')
        if e:raise RuntimeError('no grid for unresolved coordinate')
        return out
    def predict(self,q):
        return self._query(q,0).view(bool)
    def certify(self,q):
        return self._query(q,1)
