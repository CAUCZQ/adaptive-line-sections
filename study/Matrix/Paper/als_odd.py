"""Adaptive line sections for k-coverage of a union of boxes in normalized coordinates."""
import numpy as np
from methods.domain import Domain
from methods.fastbox import FastBox
from methods.peel import Strips
from methods.flats import Flats

class Diagnostic:
    """Fit in the given metric. Re-use the same geometric partition for both outputs."""
    def __init__(self, x, domain, k, rho, nodes=2047):
        self.domain=domain
        self.base=FastBox(x,domain,k,rho,nodes)
        self.strips=Strips(self.base,domain)
        self.lower,self.upper=self.strips.lower,self.strips.upper
        self.width=self.upper-self.lower
        self.compiled=None

    def integrate(self, lines=16384, seed=42):
        """Estimate volume; each unresolved leaf must receive at least one line."""
        return self.strips.integrate(lines,seed)

    def compile(self):
        self.compiled=Flats(self.strips.model,linear=False)
        return self.compiled

    def predict(self, q, verify=False):
        """With verify=True the local exact index resolves ambiguous Q16 queries."""
        obj=self.compiled if self.compiled is not None else self.compile()
        if not verify:return obj.predict(q)
        q=np.asarray(q,dtype=float)
        c=obj.certify(q)
        undecided=c<0
        if undecided.any():c[undecided]=self.base.exact(q[undecided])
        return c.astype(bool)

    def gap_boxes(self):
        """Disjoint interiors of certified gaps (no Q16 or point inference)."""
        b=self.base
        dtype=[('cut','f8'),('left','i4'),('axis','i4'),('first','i4'),('count','i4'),
               ('need','i4'),('cert','i1'),('pred','i1'),('pad','i2')]
        nodes=b.z[:b._nodes*32].view(np.dtype(dtype))
        bounds={i:r.copy() for i,r in enumerate(b.boxes)}
        core=0
        for i,node in enumerate(nodes):
            v=bounds.pop(i);j=node['axis'];u=node['left']
            if u>=0:
                bounds[u]=v.copy();bounds[u][1,j]=node['cut']
                bounds[u+1]=v.copy();bounds[u+1][0,j]=node['cut']
            elif node['cert']==1:yield v
            elif node['cert']<0:
                tight=self.strips.tight[core].reshape(2,-1)
                sides=self.strips.model.sides[core].reshape(2,-1)
                for j in range(b.d):
                    for side in (0,1):
                        if sides[side,j]==1:
                            slab=v.copy();slab[1-side,j]=tight[side,j];yield slab
                        v[side,j]=tight[side,j]
                core+=1
        assert core==len(self.strips.tight) and not bounds

    def witnesses(self):
        """Strictly interior examples ranked by normalized box mass."""
        b=self.base;boxes=list(self.gap_boxes())
        if not boxes:return []
        z=np.array(boxes);mass=(z[:,1]-z[:,0]).prod(axis=1)/self.domain.volume
        assert abs(mass.sum()-self.lower)<1e-9
        centers=z.mean(axis=1)
        support=self.domain.tree(b.x).query_ball_point(centers,b.rho,return_length=True,workers=1)
        assert (support<b.k).all()
        return [dict(lower=z[i,0].tolist(),upper=z[i,1].tolist(),point=centers[i].tolist(),
                     mass=float(mass[i]),support=int(support[i])) for i in np.argsort(-mass) if mass[i]>0]

if __name__=='__main__':
    import panel,sys,json
    job=next(j for j in panel.jobs('main') if j['name']==(sys.argv[1] if len(sys.argv)>1 else 'lard_runway_00_natural'))
    x,D=panel.load(job)
    audit=Diagnostic(x,D,job['k'],job['rho'])
    q=D.sample(8,123)
    print(json.dumps(dict(task=job['name'],fraction=audit.integrate(),interval=[audit.lower,audit.upper],
        witness=audit.witnesses()[:1],queries=q.tolist(),gap=audit.predict(q,True).tolist()),indent=2))
