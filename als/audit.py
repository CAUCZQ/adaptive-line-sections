"""Independent audit of the fixed representation under the floating-point assumptions."""
import os, hashlib, subprocess, ctypes as ct
from functools import lru_cache
from pathlib import Path
from math import nextafter, inf
import numpy as np
H=Path(__file__).resolve().parent

@lru_cache(None)
def load_checker():
 so=H/('check_'+str(os.getpid())+'.so')
 subprocess.run([os.getenv('CXX','g++'),'-std=c++17','-fPIC','-shared','-fno-fast-math','-ffp-contract=off','-O3',str(H/'check.cpp'),'-o',str(so)],check=True)
 lib=ct.CDLL(str(so));so.unlink()
 lib.audit.argtypes=[ct.c_int]*8+[ct.c_double]+[ct.c_void_p]*12
 lib.audit.restype=ct.c_int
 return lib
fields='L_lo U_hi W_hi global_hi local_hi delta_hi margin_lo iou_lo Emax_hi eval_eta_hi min_slack_lo boxes slabs checks extra_bisections active copies multi_image_groups omitted_copies widened_cores record_tests V_lo V_hi'.split()

def audit(lib,t,x,m,p,geometry=False):
 d=t['d']
 b=np.ascontiguousarray(t['boxes'],dtype='d'); assert b.shape==(len(b),2,d)
 assert np.all(np.isfinite(b)) and b.min()>=0 and b.max()<=1 and np.all(b[:,0]<b[:,1])
 assert x.ndim==2 and x.shape[1]==d and x.dtype==np.float64 and x.flags.c_contiguous and np.all(np.isfinite(x)) and x.min()>=0 and x.max()<=1
 for i,(l,u) in enumerate(b): assert not np.any(np.all(np.maximum(l,b[:i,0])<np.minimum(u,b[:i,1]),axis=1))
 period=np.zeros(d,'i4');period[t['periodic']]=1
 nodes=m['nodes'];ids=m['ids'];tree=m['tree'];leaves=m[p+'leaves'];coords=m[p+'coords'];coef=m[p+'coef']
 clip=p=='als';slabs=m['slabs'] if clip else None;labels=m['labels'] if clip else None
 nn,nl=len(tree),len(leaves)
 assert coef.dtype in (np.dtype('i2'),np.dtype('i4'))
 req=[(nodes,'u1',(nn*32,)),(ids,'i4',(len(ids),)),(tree,'u1',(nn,16)),(leaves,'u1',(nl,40)),(coords,'d',(nl,2*d)),(coef,coef.dtype,(len(coef),))]
 if clip:req+=[(slabs,'d',(nl,2*d)),(labels,'i1',(nl,2*d))]
 for a,dtype,shape in req: assert a.dtype==np.dtype(dtype) and a.shape==shape and a.flags.c_contiguous
 out=np.empty(len(fields),'d')
 ar=[x,b,period,nodes,ids,tree,leaves,coords,coef.astype('i4',copy=False),slabs,labels,out]
 rc=lib.audit(len(x),d,t['k'],len(b),nn,nl,len(ids),-1 if geometry else len(coef),t['rho'],*(None if a is None else a.ctypes.data for a in ar))
 if rc: raise ArithmeticError('The numerical audit rejected this representation')
 row={f:(int(z) if 11<=i<21 else float(z)) for i,(f,z) in enumerate(zip(fields,out))}
 row['pass99']=int(row['margin_lo']>=0 and row['L_lo']>0)
 row['active_term']=min(('local_hi','global_hi','W_hi'),key=row.get)
 row['bytes']=sum(a.nbytes for a in [b,tree,leaves,coords,coef,slabs,labels] if a is not None)+64
 row['map_hash']=hashlib.sha256(b''.join(a.tobytes() for a in [b,tree,leaves,coords,coef,slabs,labels] if a is not None)).hexdigest()
 if not geometry:
   up=lambda a: nextafter(a,inf)
   down=lambda a:nextafter(a,-inf)
   branch=(nn-len(b))//2+2*d*len(b)+row['slabs']
   routing=up(up(branch*up(2*up(2**-53)))/row['V_lo'])
   row['routing_hi']=routing
   dio=row['delta_io_hi']=up(row['delta_hi']+routing)
   low=max(0.,down(row['L_lo']-routing))
   row['iou_io_lo']=max(0.,down(low/up(low+dio)))
 return row

def inspect_map(diag):
    """Pass the tree and encoded coefficients directly to the independent C++ verifier."""
    f = diag.base
    if len(f.x) == 0:
        return dict(L_lo=1., U_hi=1., delta_hi=0., iou_lo=1.)
    if f.rho >= 1:
        raise ValueError("The independent verifier requires 0 < rho < 1.")
    a = diag.compiled if diag.compiled is not None else diag.compile()
    t = dict(d=f.d, k=f.k, rho=f.rho, boxes=f.boxes, periodic=list(diag.domain.periodic))
    m = dict(nodes=f.z[:32*f._nodes], ids=f.z[f._start:].view('i4'), tree=a.tree,
             slabs=a.tight, labels=a.sides, alsleaves=a.leaves, alscoords=a.coords, alscoef=a.coef)
    return audit(load_checker(), t, f.x, m, 'als')
