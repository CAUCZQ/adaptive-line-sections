from pathlib import Path
import os,sys,time,json,hashlib,ctypes as ct,subprocess
from fractions import Fraction
import numpy as np
from functools import lru_cache
H=Path(__file__).resolve().parent
from .domain import Domain
scale=1<<58
NAMES=['Separate-box','Shared-box','Separate-line','Shared-line']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
@lru_cache(None)
def lib():
    f=H/'change.cpp';s=H/('_chg'+sha(f)[:12]+sha(H/'intmath.hpp')[:12]+'.so')
    if not s.exists():
        t=s.with_suffix('.'+str(os.getpid())+'.tmp')
        subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(f),'-o',str(t)],check=True)
        t.replace(s)
    m=ct.CDLL(str(s))
    i,p=ct.c_int,ct.c_void_p
    m.fit_change.argtypes=[i,i,i,i,p,p,ct.c_int64,i,p,i,i,i,p];m.fit_change.restype=p
    m.query_change.argtypes=[p,i,p,i,p];m.query_change.restype=None
    m.free_change.argtypes=[p];m.free_change.restype=None
    return m
def integer(a):return sum(int(v)<<(64*j) for j,v in enumerate(a))
class Change:
    def __init__(self,x,groups,D,k,r,nodes,mode,single=False):
        self.ptr=None
        assert isinstance(D,Domain) and 2<=D.d<=4 and 0<=r<=2 and 1<=k<2**28
        self.x=x=np.ascontiguousarray(x,dtype=np.float64)
        self.groups=g=np.ascontiguousarray(groups,dtype=np.int32)
        assert x.shape==(len(g),D.d) and len(g)<2**28 and g.ndim==1 and np.all((g>=0)&(g<=2))
        if single:assert (g==2).all()
        assert mode in range(5)and len(D.boxes)<=nodes<=4194303
        self.mode=mode;self.D=D;self.k=k;self.r=float(r);self.single=single
        b=np.ascontiguousarray(D.boxes)
        assert np.all((b>=0)&(b<=1)) and np.all((x>=0)&(x<=1))
        scaled=(b*scale).astype(np.int64);xx=(x*scale).astype(np.int64)
        assert np.array_equal(scaled.astype(float)/scale,b)
        self.m=lib()
        z=np.zeros(49,dtype=np.uint64)
        self.ptr=self.m.fit_change(D.d,k,sum(1<<j for j in D.periodic),len(x),xx.ctypes.data,g.ctypes.data,int(r*scale),len(b),scaled.ctypes.data,nodes,mode,int(single),z.ctypes.data)
        self.den=integer(z[:4]);self.info=dict(zip(['nodes','leaves','active','screen','events','segments','buffer_bytes'],map(int,z[36:])))
        self.predicted=integer(z[43:47])
        self.payload=int(z[47]); self.allocated=int(z[48])
        self.modes=list(range(4))if mode==4 else [mode]
        self.ints={m:(integer(z[4+m*8:8+m*8]),integer(z[8+m*8:12+m*8]))for m in self.modes}
        for a,b in self.ints.values():assert 0<=a<=b<=self.den
        if mode==4:
            assert self.predicted==self.ints[2][1]-self.ints[3][1]
            for i,j in [(0,1),(2,3),(0,2),(1,3)]:
                a,b=self.ints[i];c,d=self.ints[j]
                assert a<=c<=d<=b
                if i%2==0 and j==i+1:assert a==c
    def stats(self,m=None):
        if m is None:m=self.mode
        l,u=self.ints[m]
        return dict(method=NAMES[m],num_L=l,num_U=u,den=self.den,L=l/self.den,U=u/self.den,W=(u-l)/self.den,**self.info)
    def predict(self,q,back=False,domain_check=True):
        assert self.ptr and self.mode!=4
        q=np.ascontiguousarray(q,dtype=np.float64)
        assert q.ndim==2 and q.shape[1]==self.D.d and len(q)<2**31
        if domain_check:assert self.D.contains(q).all()
        v=np.empty(len(q),'i1');self.m.query_change(self.ptr,len(q),q.ctypes.data,int(back),v.ctypes.data)
        if back:
            for j in np.flatnonzero(v<0):v[j]=self.rational(q[j])
        return v
    def rational(self,q):
        n=[0,self.k if self.single else 0,0]
        for x,g in zip(self.x,self.groups):
            d=0
            for j,(a,b)in enumerate(zip(x,q)):
                z=abs(Fraction(float(a))-Fraction(float(b)))
                if j in self.D.periodic:z=min(z,1-z)
                d+=z*z
            n[g]+=int(d<=Fraction(self.r)**2)
        return int(n[0]+n[1]>=self.k>n[0]+n[2])
    def close(self):
        if self.ptr:self.m.free_change(self.ptr);self.ptr=None
    def __del__(self):self.close()
