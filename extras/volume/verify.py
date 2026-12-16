"""Independent midpoint checks and a deterministic replay of selected saved stages.
Use --study ORIGINAL/study --out results. Launch with one numerical thread.
"""
import run as r
import numpy as np, pandas as pd, json
r.prepare()
r.verify2d.checks()
tasks={t['name']:t for t in json.loads((r.study/'tasks.json').read_text())}
trials=pd.read_csv(r.args.out/'stages.csv',float_precision='round_trip')
rng=np.random.default_rng(575119)
tested=0
repeated=0
worst=0
for name,t in tasks.items():
    x,D=r.panel.load(t)
    k,rho=t['k'],t['rho']
    orig=x
    x,per,b=r.strong._init(x,D,k,rho)
    # For each admissible box and every axis, compare the event scan
    # with direct counts at the midpoints of consecutive endpoints.
    for j in range(D.d):
        for i,(lo,hi) in enumerate(b):
            q=lo+(hi-lo)*rng.random((5,D.d))
            ids=np.full(len(q),i,'i')
            axes=np.full(len(b),j,'i')
            out=np.empty(len(q))
            assert r.strong.native().integrate(x.ctypes.data,len(x),D.d,k,rho,b.ctypes.data,len(b),
                       per.ctypes.data,q.ctypes.data,len(q),ids.ctypes.data,axes.ctypes.data,out.ctypes.data)==0
            for z,v in zip(q,out):
                delta=D.delta(z,x)
                delta[:,j]=0.
                rem=rho**2-(delta**2).sum(1)
                cut=[lo[j],hi[j]]
                for h in range(-int(per[j]),int(per[j])+1):
                    for sign in (1.,-1.):
                        cut.extend(x[rem>0,j]+h+sign*np.sqrt(rem[rem>0]))
                edges=np.unique(np.clip(cut,lo[j],hi[j]))
                pts=np.tile(z,(len(edges)-1,1))
                pts[:,j]=(edges[1:]+edges[:-1])*.5
                diff=D.delta(pts[:,None,:],x[None,:,:])
                gap=((diff**2).sum(2)<=rho*rho).sum(1)<k
                ref=np.diff(edges)[gap].sum()/(hi[j]-lo[j])
                assert abs(v-ref)<1e-10
                tested+=1
                worst=max(worst,abs(v-ref))
    f=trials[(trials.name==name)&(trials.rep==0)&trials.stage.isin([0,1024,16384])]
    for row in f.itertuples():
        g,units,pilot=r.run((orig,D,k,rho),row.method,row.stage or 1024,row.seed)
        assert abs(g-row.estimate)<1e-13 and units==row.units and pilot==row.pilot
        repeated+=1
assert repeated==832
print('Direct segment midpoint checks, worst absolute difference:',tested,worst)
print('Replayed estimates, all within 1e-13 of archived values:',repeated)
print('Analytic test cases for planar arc integration passed:',r.verify2d.checks())
