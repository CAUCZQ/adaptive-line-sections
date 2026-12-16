"""Score saved, untampered line-integration trials against numerical references."""
from pathlib import Path
import argparse, os, json, hashlib
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
parse=argparse.ArgumentParser(description=__doc__)
parse.add_argument('--study',required=True,type=Path)
parse.add_argument('--out',default=P/'results',type=Path)
a=parse.parse_args()
S=a.study
O=a.out
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
meta=json.loads((O/'manifest.json').read_text())
for k,h in meta['study_sha'].items():assert sha(S/k)==h,k
for k,h in meta['local_sha'].items():assert sha(P/k)==h,k
assert not meta['smoke']
read=lambda f:pd.read_csv(f,float_precision='round_trip')
st=read(O/'stages.csv')
ref=read(S/'references.csv')
z=st.merge(ref,on='name',how='left',validate='many_to_one')
assert z.name.nunique()==64 and not z.ref_g.isna().any()
z['panel']=np.where(z.layout=='natural','original','modified')
z['error_pp']=100*(z.estimate-z.ref_g)
z['abs_pp']=z.error_pp.abs()
z['low_pp']=np.maximum(0,z.abs_pp-z.ref_half_pp)
z['high_pp']=z.abs_pp+z.ref_half_pp
z['ms']=z.cpu_ns/1e6
z['cum_ms']=z.cumulative_ns/1e6
gr=['name','rep','method']
grp=z.groupby(gr)
assert not z.duplicated(gr+['stage']).any() and grp.ngroups==64*3*6+32*3*2
assert (grp.cpu_ns.cumsum()==z.cumulative_ns).all()
z0=z[z.stage==0]
assert len(z0)==2*32*3
u=z0.pivot(index=['name','rep'],columns='method',values='estimate')
assert np.max(np.abs(u['Ordered Voronoi']-u['Boundary arcs']))<1e-10
assert z0.abs_pp.max()<1.e-8
z0.to_csv(O/'planar_trials.csv',index=False)
f=z[z.stage>0]
const=dict((k,4*p) for k,d,p,v,t in meta['constants'])
assert (f.stage.map(const)==f.lines).all()
assert set(f.method)=={'Darts','Lattice','MISER','Grid sections','Global Sobol','ALS'}
assert f.groupby(gr).stage.min().eq(1024).all() and f.groupby(gr).stage.max().ge(16384).all()
assert (f.groupby(gr).stage.diff().fillna(f.stage/2)==f.stage/2).all()
assert (f.groupby(['name','rep']).seed.nunique()==1).all()
assert (f.groupby(['name','rep','stage']).order.nunique()==f.groupby(['name','rep','stage']).size()).all()
assert (f[(f.stage>16384)].eval('cumulative_ns - cpu_ns')<=100000000).all()
keys=['name','dataset','panel','block','rep','method']
base=f[keys].drop_duplicates()
def subset(mode,b):
    if mode=='cpu_ms':
        t=f[f.cum_ms<=b].groupby(gr).tail(1)
        val=t.cum_ms
    else:
        t=f[f.lines==b]
        val=t.ms
    q=base.merge(t.assign(cost_ms=val),how='left',on=keys,validate='one_to_one')
    q['returned']=q.estimate.notna()
    q['mode']=mode
    q['budget']=b
    assert len(q)==1152
    return q
rows=[subset('cpu_ms',b) for b in (10,25,50,100)]
rows+=[subset('lines',const[n]) for n in (1024,2048,4096,8192,16384)]
z=pd.concat(rows,ignore_index=True)
z.to_csv(O/'trials.csv',index=False)
def calc(x):
    return dict(n=len(x),returns=x.returned.sum(),mae_pp=x.abs_pp.mean(),rmse_pp=np.sqrt((x.error_pp**2).mean()),
        bias_pp=x.error_pp.mean(),mean_cpu_ms=x.cost_ms.mean(),median_cpu_ms=x.cost_ms.median(),
        median_lines=x.lines.median(),ref_half_max_pp=x.ref_half_pp.max(),mae_low_pp=x.low_pp.mean(),
        mae_high_pp=x.high_pp.mean(),hit_01pp=(x.abs_pp<=.01).sum(),sure_hit_01pp=(x.high_pp<=.01).sum(),
        possible_hit_01pp=(x.low_pp<=.01).sum(),hit_001pp=(x.abs_pp<=.001).sum())
def bydomain(t):
    return pd.concat([t,t.assign(dataset='ALL'),t.assign(dataset=np.where(t.dataset.isin(['shift','tless']),'2D','4D'))],ignore_index=True)
out=[]
for (m,b,p,d,method),xx in bydomain(z).groupby(['mode','budget','panel','dataset','method']):
    out.append(dict(mode=m,budget=b,panel=p,dataset=d,method=method,**calc(xx)))
summary=pd.DataFrame(out)
summary.to_csv(O/'summary.csv',index=False)
exact=[]
for (p,d,m),x in bydomain(z0).groupby(['panel','dataset','method']):
    if d=='ALL':continue
    exact.append(dict(panel=p,dataset=d,method=m,mean_ms=x.ms.mean(),median_ms=x.ms.median(),
        max_abs_pp=x.abs_pp.max(),returns_100ms=(x.ms<=100).sum(),trials=len(x)))
pd.DataFrame(exact).to_csv(O/'planar_summary.csv',index=False)
def signtest(x,rng):
    a=np.abs(x.mean())
    n=len(x)
    if n<=16:
        signs=2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)-1
        return np.mean(np.abs(signs@x/n)>=a-1e-13)
    total=0
    for _ in range(20):
        signs=2*rng.integers(0,2,(10000,n),dtype='i1')-1
        total+=int((np.abs(signs@x/n)>=a-1.e-13).sum())
    return (total+1)/200001
def compare(zsub):
    records=[]
    rng=np.random.default_rng(7612911)
    for (mode,b,p),x in zsub.groupby(['mode','budget','panel']):
        k=['block','dataset','rep','name']
        u=x[x.method=='ALS']
        for method,t in x[x.method!='ALS'].groupby('method'):
            j=u.merge(t,on=k,validate='one_to_one',suffixes=('_a','_b')).query('returned_a and returned_b')
            rec=dict(mode=mode,budget=b,panel=p,baseline=method,pairs=len(j),blocks=j.block.nunique())
            j['diff']=j.abs_pp_b-j.abs_pp_a
            # Per-pair bounds with reference moved jointly. Each difference
            # is monotone or constant on the reference interval.
            sides=[]
            for sign in [-1,1]:
                sides.append((j.error_pp_b+sign*j.ref_half_pp_a).abs()-(j.error_pp_a+sign*j.ref_half_pp_a).abs())
            j['lo']=np.minimum(*sides)
            j['hi']=np.maximum(*sides)
            means=j.groupby(['dataset','block'])[['diff','lo','hi']].mean()
            vv=means['diff'].to_numpy()
            assert len(vv)==(16 if p=='modified' else 32)
            bts=[]
            for _,u2 in means.groupby(level=0):
                v=u2['diff'].values
                bts.append(v[rng.integers(0,len(v),(20000,len(v)))].sum(1))
            low,hi=np.quantile(np.sum(bts,0)/len(vv),[.025,.975])
            rec.update(delta_pp=np.mean(vv),lower95_pp=low,upper95_pp=hi,
                ref_low_pp=means.lo.mean(),ref_high_pp=means.hi.mean(),
                p=signtest(vv,rng),als_wins=int((vv>0).sum()),ties=int((vv==0).sum()))
            records.append(rec)
    r=pd.DataFrame(records).sort_values('p')
    assert len(r)==20
    r['holm_p']=np.minimum(1.,np.maximum.accumulate(r.p.to_numpy()*np.arange(len(r),0,-1)))
    return r.sort_values(['mode','panel','baseline'])
cmp=compare(z[z.budget.isin([100,16372])])
cmp.to_csv(O/'paired.csv',index=False)
assert len(summary)==9*2*7*6
print(summary.query("budget in [100,16372] and dataset=='ALL'")[['mode','panel','method','returns','mae_pp','median_cpu_ms','hit_01pp']].to_string(index=False))
print('max planar discrepancy',np.max(np.abs(u['Ordered Voronoi']-u['Boundary arcs'])))
print('planar max error',z0.abs_pp.max())
print('max reference half-width, pp',ref.ref_half_pp.max())
print('paired',cmp.to_string(index=False))
