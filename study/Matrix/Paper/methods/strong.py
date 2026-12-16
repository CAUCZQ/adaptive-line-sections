"""Nonadaptive coverage diagnostics. Exact event integration and a uniform grid index."""
import ctypes as ct
import hashlib,os,subprocess
import weakref
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.stats import qmc
P,I,F=ct.c_void_p,ct.c_int,ct.c_double

@lru_cache(None)
def native():
    src=Path(__file__).with_suffix('.cpp')
    lib=src.with_name('_strong_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix('.%d.so'%os.getpid())
        subprocess.run([os.environ.get('CXX','g++'),'-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,lib)
    obj=ct.CDLL(str(lib))
    for name,args,ret in [('make_grid',[P,I,I,I,F,P,I,P,P,P],P),('release_grid',[P],None),
                          ('read_grid',[P,P,I,I,P],None),('sample_grid',[P,P,I,P],None),
                          ('integrate',[P,I,I,I,F,P,I,P,P,I,P,P,P],I)]:
        f=getattr(obj,name);f.argtypes=args;f.restype=ret
    return obj

def _init(x,dom,k,rho):
    x=np.ascontiguousarray(x,dtype='d')
    if x.ndim!=2 or x.shape[1]!=dom.d or not dom.contains(x).all():raise ValueError('Invalid training records')
    if not (0<k<=2**31-1 and k==int(k) and np.isfinite(rho) and rho>=0):raise ValueError('Invalid k or rho')
    mask=np.zeros(dom.d,dtype='i');mask[list(dom.periodic)]=1
    return x,mask,np.ascontiguousarray(dom.boxes,dtype='d')

def _shapes(dom,budget):
    nr=len(dom.boxes)
    if not nr<=budget<=10**7 or int(budget)!=budget:raise ValueError('Invalid cell budget')
    target=(budget-nr)*dom.mass/dom.volume
    size=1+np.floor(target).astype(int)
    size[np.argsort(size-target,kind='stable')[:int(budget-size.sum())]]+=1
    # Start from equal physical widths, then increment the longest eligible edge.
    shapes=[]
    for (lo,hi),cap in zip(dom.boxes,size):
        width=hi-lo
        lengths=width*(cap/np.prod(width))**(1/dom.d)
        counts=np.maximum(1,np.floor(lengths+1e-10)).astype(int)
        while np.prod(counts)>cap:
            j=(counts/width*(counts>1)).argmax()
            counts[j]-=1
        while True:
            eligible=np.prod(counts)//counts*(counts+1)<=cap
            if not eligible.any():break
            counts[((width/counts)*eligible).argmax()]+=1
        shapes.append(counts)
    return np.array(shapes,dtype='i',order='C')

class Grid:
    def __init__(self,x,dom,k,rho,budget=4096):
        x,mask,b=_init(x,dom,k,rho)
        shape=_shapes(dom,budget)
        a=np.empty(8);lib=native()
        handle=lib.make_grid(x.ctypes.data,len(x),dom.d,k,rho,b.ctypes.data,len(b),mask.ctypes.data,shape.ctypes.data,a.ctypes.data)
        if not handle:raise MemoryError('grid build')
        self.dom,self.k,self.rho,self._p,self.budget,self.x=dom,k,rho,handle,budget,x.copy()
        self._release=weakref.finalize(self,lib.release_grid,handle)
        self.lower,self.upper,self.ghat=map(float,np.clip(a[:3],0,1))
        self.nbytes=int(a[3])+self.x.nbytes
        self.stats=dict(nodes=int(a[4]),unresolved=int(a[5]),postings=int(a[6]),max_list=int(a[7]),map_bytes=self.nbytes)

    def __reduce__(self):
        return (Grid,(self.x,self.dom,self.k,self.rho,self.budget))

    def _read(self,q,m):
        q=np.ascontiguousarray(q,dtype='d')
        if q.ndim!=2 or q.shape[1]!=self.dom.d:raise ValueError('Expected (n,d)')
        out=np.empty(len(q),dtype=np.int8)
        native().read_grid(self._p,q.ctypes.data,len(q),m,out.ctypes.data)
        if len(out) and out.min()<-1:raise ValueError('Outside domain')
        return out if m==1 else out.view(np.bool_)

    def predict(self,q):return self._read(q,0)
    def certify(self,q):return self._read(q,1)
    def exact(self,q):return self._read(q,2)
    def sample(self,u):
        u=np.ascontiguousarray(u,dtype='d')
        if u.ndim!=2 or u.shape[1]!=self.dom.d+1 or not np.all((u>=0)&(u<1)):
            raise ValueError('Expected uniform design of shape (n,d+1)')
        if self.stats['unresolved']==0:return np.empty((0,self.dom.d))
        out=np.empty((len(u),self.dom.d))
        native().sample_grid(self._p,u.ctypes.data,len(u),out.ctypes.data)
        return out

def lines(x,dom,k,rho,n,seed):
    """Sample length fractions exactly along one longest axis chosen per root."""
    x,mask,b=_init(x,dom,k,rho)
    if int(n)!=n or n<=0:raise ValueError('Invalid line count')
    n=int(n)
    u=qmc.Sobol(max(1,dom.d-1),scramble=True,seed=int(seed)).random_base2((n-1).bit_length())[:n].copy()
    bounds=np.r_[0.,np.cumsum(dom.mass)/dom.volume];bounds[-1]=1.
    ix=np.searchsorted(bounds[1:],u[:,0],side='right').astype('i')
    u[:,0]=(u[:,0]-bounds[ix])/(bounds[ix+1]-bounds[ix])
    axes=np.argmax(b[:,1]-b[:,0],axis=1).astype('i')
    q=np.zeros((n,dom.d))
    for t,(lo,hi) in enumerate(b):
        keep=np.flatnonzero(ix==t);j=np.arange(dom.d)!=axes[t]
        q[np.ix_(keep,j)]=lo[j]+u[keep,:dom.d-1]*(hi[j]-lo[j])
    out=np.empty(n)
    if native().integrate(x.ctypes.data,len(x),dom.d,k,rho,b.ctypes.data,len(b),mask.ctypes.data,
                          q.ctypes.data,n,ix.ctypes.data,axes.ctypes.data,out.ctypes.data):raise MemoryError
    return out

def check():
    """Regression checks for point counts, conservative certificates and fibre lengths."""
    from .domain import Domain,lard
    from .als import line_scan
    import pickle
    native()
    total=0
    for dom in (Domain.unit(2),Domain.unit(2,(0,)),Domain.unit(4),lard(),Domain([[[0,.5],[1,1]]],(0,)),Domain.unit(1)):
        x=dom.sample(192,100);q=dom.sample(65536,987)
        dk=dom.dk(x,q,4);r=float(np.quantile(dk,.9))
        g=Grid(x,dom,4,r,4096)
        y=dk>r;c=g.certify(q);z=g.exact(q)
        assert np.array_equal(y,z)
        assert not np.any((c>=0)&(c!=y))
        assert not np.any((c>=0)&(c!=g.predict(q)))
        assert g.lower-1e-12<=g.ghat<=g.upper+1e-12
        u=np.random.default_rng(1).random((8192,dom.d+1));u[:100,1:]=0.
        s=g.sample(u)
        assert (g.certify(s)==-1).all()
        assert np.array_equal(z,pickle.loads(pickle.dumps(g)).exact(q))
        p=lines(x,dom,4,r,4096,89)
        assert abs(p.mean()-z.mean())<.01
        total+=len(q)
    # A crossing of the circular seam, coincident points, a full-period interval.
    dom=Domain.unit(1,(0,));x=np.array([[.05],[.05],[.88]])
    for k in [1,2,3,4]:
        for r in [0.,.175,.5,.8]:
            spans=line_scan(x,dom,k,r,0,[0.])
            expected=sum(h-l for l,h,_,_,c in spans if c<k)
            assert np.allclose(lines(x,dom,k,r,4,27),expected,atol=1e-12,rtol=0)
    dom=Domain.unit(2);x=np.array([[.25,.5],[.75,.5]])
    q=np.array([[.5,.5],[.5,0.],[1.,1.],[0.,.5]])
    assert np.array_equal(Grid(x,dom,2,.25,16).exact(q),[False,True,True,True])
    print('Grid and line checks passed. Points checked:',total)

if __name__=='__main__':check()
