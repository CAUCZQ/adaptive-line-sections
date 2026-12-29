"""Uniform measure on disjoint boxes. Periodic dimensions have period one."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

class Domain:
    def __init__(self,boxes,periodic=()):
        self.boxes=b=np.asarray(boxes,dtype=float)
        if b.ndim!=3 or b.shape[1]!=2 or len(b)==0 or not np.all(np.isfinite(b)) or np.any(b[:,1]<=b[:,0]):
            raise ValueError("positive finite boxes with shape (b,2,d) required")
        self.d=b.shape[-1]
        self.periodic=tuple(sorted(set(periodic)))
        for a in self.periodic:
            if not 0<=a<self.d or np.min(b[:,:,a])<0 or np.max(b[:,:,a])>1: raise ValueError("invalid circular axis")
        for i,(lo,hi) in enumerate(b):
            if np.any(np.all(np.minimum(hi,b[:i,1])>np.maximum(lo,b[:i,0]),axis=1)): raise ValueError("root interiors overlap")
        self.mass=np.prod(b[:,1]-b[:,0],axis=1)
        self.volume=float(self.mass.sum())
        self._period=np.zeros(self.d)
        self._period[list(self.periodic)]=1
    @classmethod
    def unit(cls,d,periodic=()):
        return cls([[np.zeros(d),np.ones(d)]],periodic)
    def contains(self,x):
        x=np.asarray(x)
        return np.logical_or.reduce([np.all((x>=lo)&(x<=hi),axis=-1) for lo,hi in self.boxes])
    def sample(self,n,seed):
        if n<=0: return np.empty((0,self.d))
        # Transport coordinate 0 into a disjoint union, retaining its conditional residual.
        u=qmc.Sobol(self.d,scramble=True,seed=int(seed)).random_base2(int(n-1).bit_length())[:n].copy()
        edges=np.r_[0.,np.cumsum(self.mass)/self.volume]; edges[-1]=1.
        ix=np.searchsorted(edges[1:],u[:,0],side="right")
        u[:,0]=(u[:,0]-edges[ix])/(edges[ix+1]-edges[ix])
        lo,hi=self.boxes[ix,0],self.boxes[ix,1]
        return np.minimum(hi,lo+u*(hi-lo))
    def tree(self,x):
        x=np.asarray(x,float)
        if not self.periodic: return cKDTree(x,copy_data=True)
        x=x.copy(); x[:,self.periodic]%=1
        return cKDTree(x,boxsize=self._period)
    def dk(self,x,q,k):
        if k<1: raise ValueError("k must be positive")
        return self.tree(x).query(q,k=[k],workers=1)[0][:,0]
    def delta(self,u,v):
        out=np.abs(np.asarray(u)-np.asarray(v))
        if self.periodic:
            r=out[...,self.periodic]%1; out[...,self.periodic]=np.minimum(r,1-r)
        return out

def lard(d=4):
    if d not in (2,4): raise ValueError("LARD: 2 or 4")
    roots=[]
    for a,b,r in [(280,2500,10),(2500,4500,15),(4500,6000,30)]:
        t=np.array([[(a-280)/5720,0,0,(30-r)/60],[(b-280)/5720,1,1,(30+r)/60]])
        roots.append(t if d==4 else t[:,[0,3]])
    return Domain(roots)
