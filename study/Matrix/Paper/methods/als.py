"""Adaptive line sections. M8 exposes a portable numeric map and the entire decision path."""
from pathlib import Path
import ctypes as ct
import hashlib, os, subprocess, sys, tempfile
from functools import lru_cache
import numpy as np
from .domain import Domain

MODES={"full":0,"single":1,"center_bound":2,"uniform":3,"no_revisit":4,"finite":5,"legacy_center":6,"boundary":7}
TRACE=("step","lower","upper","estimate","action","parent","axis_gain","split_gain","scans","events","ball_box_checks","trial_ms")
D=ct.c_double; P=ct.POINTER(D); I=ct.c_int
def ptr(a):return a.ctypes.data_as(P)
@lru_cache(None)
def native():
    src=Path(__file__).with_name("sections.cpp")
    ext=".dll" if sys.platform=="win32" else ".so"
    lib=src.with_name("_als_"+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+ext)
    if not lib.exists():
        tmp=lib.with_suffix(f".{os.getpid()}"+ext)
        subprocess.run([os.environ.get("CXX","g++"),"-O3","-std=c++17","-shared","-fPIC",str(src),"-o",str(tmp)],check=True)
        os.replace(tmp,lib)
    dll=ct.CDLL(str(lib))
    dll.train_map.restype=P
    dll.train_map.argtypes=[P,I,I,P,I,ct.c_void_p,I,D,I,I,I,I,D,D,D,ct.POINTER(ct.c_longlong)]
    dll.free_map.argtypes=[P];dll.free_map.restype=None
    dll.query_map.argtypes=[P,I,P,I,ct.c_void_p];dll.query_map.restype=None
    return dll

class ALS:
    def __init__(self,x,dom,k,rho,budget=255,mode="full",initial=-1,points=8,eps=0.,threshold=-1.,tol=None):
        x=np.ascontiguousarray(x,dtype='d'); b=np.ascontiguousarray(dom.boxes,dtype='d')
        if x.ndim!=2 or x.shape[1]!=dom.d or not dom.contains(x).all(): raise ValueError("training point outside domain or invalid shape")
        if k<1 or k!=int(k) or not np.isfinite(rho) or rho<0 or initial not in range(-1,dom.d) or budget<0 or points<1 or eps<0: raise ValueError("invalid configuration")
        mask=np.zeros(dom.d,dtype="i");mask[list(dom.periodic)]=1
        self.dom=dom;self.mode=mode;self.k=k;self.rho=rho
        self.tol=float(tol if tol is not None else 64*np.finfo(float).eps*max(1.,rho*rho,dom.d*np.max(abs(b))**2))
        if self.tol<0:raise ValueError("negative padding")
        size=ct.c_longlong()
        dll=native()
        buf=dll.train_map(ptr(x),len(x),dom.d,ptr(b),len(b),mask.ctypes.data,k,rho,budget,MODES[mode],initial,points,eps,threshold,self.tol,ct.byref(size))
        if not buf:raise MemoryError("native map build failed")
        try:self.z=np.ctypeslib.as_array(buf,(size.value,)).copy()
        finally:dll.free_map(buf)
        self._parse()
    def _parse(self):
        self.lower,self.upper,self.ghat=map(float,np.clip(self.z[:3],0,1))
        self.trace=self.z[6:6+12*int(self.z[5])].reshape(-1,12)
        self.stats=dict(nodes=int(self.z[4]),steps=len(self.trace)-1,scans=int(self.trace[-1,8]),events=int(self.trace[-1,9]),checks=int(self.trace[-1,10]),trial_ms=self.trace[:,-1].sum(),map_bytes=self.z.nbytes)
    def codes(self,q):
        q=np.ascontiguousarray(q,dtype='d')
        if q.ndim!=2 or q.shape[1]!=self.dom.d or not np.isfinite(q).all():raise ValueError("invalid queries")
        out=np.empty(len(q),np.int8)
        native().query_map(ptr(self.z),self.dom.d,ptr(q),len(q),out.ctypes.data)
        if np.any(out<0):raise ValueError("query outside domain")
        return out
    def predict(self,q):return (self.codes(q)&1).astype(bool)
    def certify(self,q):
        a=self.codes(q);a[a>1]=-1;return a
    def save(self,path):
        np.savez_compressed(path,z=self.z,boxes=self.dom.boxes,periodic=np.array(self.dom.periodic,dtype=int),mode=self.mode,k=self.k,rho=self.rho,tol=self.tol)
    @classmethod
    def load(cls,path):
        """Only open maps you generated or verified, as the native reader trusts the offsets."""
        obj=cls.__new__(cls)
        with np.load(path,allow_pickle=False) as f:
            obj.z=f['z'];obj.dom=Domain(f['boxes'],f['periodic']);obj.mode=str(f['mode'])
            obj.k=int(f['k']);obj.rho=float(f['rho']);obj.tol=float(f['tol'])
        obj._parse();return obj
    def witnesses(self,x,limit=None):
        """Emit open, certified transverse slabs (possibly intersecting), never a disjoint sum."""
        n=0
        for v in self.z[6+12*len(self.trace):6+12*len(self.trace)+int(self.z[4])]:
            u=int(v);d=self.dom.d;lo=self.z[u:u+d];hi=self.z[u+d:u+2*d]
            l,r,j,best,c=map(int,self.z[u+2*d:u+2*d+5]);u+=2*d+5
            if l>=0:continue
            pieces=[]
            if best==-2:pieces=[(lo.copy(),hi.copy(),-1)]
            for _ in range(c):
                a,m=map(int,self.z[u:u+2]);u+=2
                cuts=self.z[u:u+3*m].reshape(-1,3);u+=3*m
                for h in np.flatnonzero(cuts[:-1,2]==1):
                    low=lo.copy();high=hi.copy()
                    low[a]=cuts[h,0];high[a]=cuts[h+1,0];pieces.append((low,high,a))
            for low,high,axis in pieces:
                pt=(low+high)*.5
                if np.any(pt<=low) or np.any(pt>=high):continue
                count=int((np.sum(self.dom.delta(x,pt)**2,axis=1)<=self.rho**2).sum())
                if count>=self.k:raise ArithmeticError("false witness")
                yield low,high,pt,count,axis
                n+=1
                if limit is not None and n>=limit:return

def line_scan(x,dom,k,rho,j,anchor):
    """Standalone transparent event sweep on every legal fibre, including singleton events.
    Returns (left,right,left_closed,right_closed,support), including sufficient portions.
    """
    from collections import defaultdict
    x=np.asarray(x,float);a=np.array(anchor,float)
    if not 0<=j<dom.d or rho<0 or k<1:raise ValueError
    other=np.arange(dom.d)!=j
    segments=sorted((lo[j],hi[j]) for lo,hi in dom.boxes if np.all((lo[other]<=a[other])&(a[other]<=hi[other])))
    merged=[]
    for l,h in segments:
        if merged and l<=merged[-1][1]:merged[-1][1]=max(h,merged[-1][1])
        else:merged.append([l,h])
    rem=rho**2-(dom.delta(x,a)[:,other]**2).sum(axis=1)
    out=[]
    for l,h in merged:
        e=defaultdict(lambda:[0,0]);e[l];e[h]
        for i in np.flatnonzero(rem>=0):
            rad=rem[i]**.5
            for shift in ((-1,0,1) if j in dom.periodic and rad<.5 else (0,)):
                low=max(l,x[i,j]+shift-rad); high=min(h,x[i,j]+shift+rad)
                if j in dom.periodic and rad>=.5:low,high=l,h
                if low<=high:e[low][0]+=1;e[high][1]+=1
        cnt=0;prev=l
        for t,(begin,end) in sorted(e.items()):
            if t>prev:out.append((prev,t,False,False,cnt))
            cnt+=begin;out.append((t,t,True,True,cnt));cnt-=end;prev=t
    return out
