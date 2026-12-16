"""Panel for target-recognition metadata. No models or blind outcomes are read."""
import csv, hashlib, json
from pathlib import Path
from functools import lru_cache
from itertools import chain
import numpy as np
from experiments.design import coords, dataset, seed, domain, split, dump
from methods.domain import Domain
ROOT = Path(__file__).resolve().parent
OUT = ROOT/'panel'
SOURCES = ('causal','lard','shift','tless')
N,K=96,4
def rng(*args):
    return np.random.default_rng(seed('third_panel',*args))

def extract_prior(sibling):
    # Optional one-off extraction from previous two packages. This release contains
    # frozen row masks, so reproduction does not need either previous package.
    files=sorted([*(sibling/'ALS/manifests').glob('*/*.json'),
                  *(sibling/'Vision/manifests').glob('main/*.json'),
                  *(sibling/'Vision/manifests').glob('sens/*.json')])
    extra=sibling/'Vision/extra/plan.json'
    js=[json.loads(p.read_text()) for p in files]+json.loads(extra.read_text())
    assert files and extra.exists()
    masks={}
    for ds in SOURCES:
        tasks=[j for j in js if j.get('dataset','').startswith(ds) and 'rows' in j]
        assert tasks
        masks[ds]=np.unique(list(chain.from_iterable(j['rows'] for j in tasks)))
    np.savez_compressed(OUT/'prior.npz',**masks)
    (OUT/'origin.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(sibling).as_posix()+'\n' for p in files+[extra]))

@lru_cache(None)
def vectors(ds,d):
    if ds=='causal':
        x=coords(ds)
        return x[:,:d] if d<=4 else np.c_[x,dataset(ds)['rotation'][:,:d-4]]
    assert d==coords(ds).shape[1]
    return coords(ds)

def load(d):
    dom=Domain(d['boxes'],d['periodic'])
    return vectors(d['dataset'],dom.d)[d['rows']],dom

def jobs(profile=None):
    return [j for j in json.loads((OUT/'jobs.json').read_text()) if profile is None or j['profile']==profile]

def partition(ds,prior):
    dat=dataset(ds)
    if ds=='lard':
        c='runway'
        p=split(ds,c)[0] # former calibration, never a prior diagnosis input
        names,inv,cnt=np.unique(dat['group'][p],return_inverse=True,return_counts=True)
        assigns=np.zeros(len(cnt),int)
        loads=np.zeros(5,int)
        for a in np.argsort(-cnt,kind='stable'):
            k=np.argmin(loads);loads[k]+=cnt[a];assigns[a]=k
        strat=[p[assigns[inv]==k] for k in range(5)]
        return [(c,strat[4],v) for v in strat[:4]]
    classes={'tless':['15','17','21','22'],'causal':['0','1','2','3'],'shift':['car','pedestrian']*2}[ds]
    out=[]
    if ds=='shift':
        # One group per video, all remaining tracks from that group belong
        # to at most one block irrespective of object class.
        keys=np.unique(dat['group'])
        perm=rng(ds,'video').permutation(keys)
    for i,c in enumerate(classes):
        cal,a,b=split(ds,c)
        rows=np.setdiff1d(np.r_[a,b],prior)
        if ds=='shift':
            rows=rows[np.isin(dat['group'][rows],perm[i::4])]
        out.append((c,cal,rows))
    return out

def calibrate(ds,c,cal,d):
    x=vectors(ds,d)
    dom=Domain.unit(d) if ds=='causal' else domain(ds,c)
    samples=[];ids=[];qs=[]
    for h in range(5):
        idx=rng(ds,c,'cal',h).choice(cal,N,replace=False)
        s=seed('third_panel','radius',ds,c,d,h)
        samples.append(dom.dk(x[idx],dom.sample(8192,s),K))
        qs.append(s);ids.append(idx)
    return dom,float(np.quantile(samples,.90)),np.quantile(x[cal],[1/3,2/3],axis=0),ids,qs

def coding(x,cuts):
    return (x>cuts[0]).astype(int)+(x>cuts[1]).astype(int)

def margins(bins):
    return np.array([np.bincount(a,minlength=3) for a in bins.T])

def joint(ds,x,rows,cuts,i):
    """A 2x2 switch with the same three-bin margins on every coordinate.

    Integer capacities are the counts of available tuples. Only tuple counts
    enter the optimizer. Keep a fixed, target-independent, within-cell order.
    """
    from scipy.optimize import milp, LinearConstraint, Bounds
    b=coding(x[rows],cuts)
    j=3 if ds=='causal' else 1
    t=(1,1) if ds=='causal' else (2,2 if i%2==0 else 0)
    flags=(b[:,0]==t[0]).astype(int)+(b[:,j]==t[1]).astype(int)
    can_drop=(np.arange(len(b))<N)&(flags!=1)
    can_add=(np.arange(len(b))>=N)&(flags==1)
    ok=np.flatnonzero(can_drop|can_add)
    groups,inv,cap=np.unique(b[ok],axis=0,return_inverse=True,return_counts=True)
    which=(groups[:,0]==t[0]).astype(int)+(groups[:,j]==t[1]).astype(int)
    sg=np.where(which==1,1,-1)
    A=np.column_stack([groups[:,a]==v for a in range(groups.shape[1]) for v in range(3)]).T*sg
    # Target deletions and compensating deletions are forced to be equal
    # by the marginal constraints. Cap at 7+7 replacement records.
    target=(which==2).astype(float)
    obj=-target + (np.arange(len(cap))+1)*1e-6
    sol=milp(obj,integrality=np.ones(len(cap)),bounds=Bounds(0,cap),
             constraints=[LinearConstraint(A,0,0),LinearConstraint(target,0,7)],
             options={'mip_rel_gap':0})
    if not sol.success:
        raise RuntimeError(sol.message)
    used=np.rint(sol.x).astype(int)
    chosen=np.concatenate([ok[inv==a][:v] for a,v in enumerate(used) if v])
    rem=chosen[chosen<N]; add=chosen[chosen>=N]
    selected=np.r_[np.delete(np.arange(N),rem),add]
    before=margins(b[:N]); after=margins(b[selected])
    assert np.array_equal(before,after) and 0<len(add)==len(rem)<=14
    old=int((flags[:N]==2).sum()); new=int((flags[selected]==2).sum())
    assert old-new==len(add)//2
    return rows[selected],rows[rem],rows[add],dict(axes=[0,j],target=list(t),
        target_before=old,target_after=new,margins_before=before,margins_after=after)

def stress(ds,x,rows,kind,dom,i):
    """Remove 14 closest instances and refill from farther reserve rows."""
    p=x[rows]; s=seed('v3-stress',ds,i,kind)
    z=dom.sample(4,s); a=0; j=3 if ds=='causal' else 1
    if kind=='edge':
        j=1 if ds=='tless' else 0
        cost=1-p[:,j]
        detail=dict(axis=j,side='upper')
    elif kind=='oblique':
        # Tangential displacement on the circular axis is the short arc.
        u=p[:,a]-z[0,a]
        if a in dom.periodic:
            u=(u+.5)%1-.5
        slope=.8*(-1 if i%2 else 1)
        cost=np.abs(u+slope*(p[:,j]-z[0,j]))
        detail=dict(axes=[a,j],anchor=z[0],slope=slope)
    elif kind=='fragments':
        cost=np.minimum.reduce([np.linalg.norm(dom.delta(p,q),axis=1) for q in z])
        detail=dict(anchors=z)
    else:
        raise ValueError(kind)
    n=round(.15*N)
    rem=np.argsort(cost[:N],kind='stable')[:n]
    threshold=cost[rem[-1]]
    add=N+np.flatnonzero(cost[N:]>threshold)[:n]
    assert len(add)==n
    selected=np.r_[np.delete(np.arange(N),rem),add]
    return rows[selected],rows[rem],rows[add],dict(**detail,threshold=float(threshold),seed=s)

def build():
    rows_all=[];summary=[];proc={};audit=[]
    with np.load(OUT/'prior.npz') as p:
        prior={ds:p[ds] for ds in SOURCES}
    for ds in SOURCES:
        dat=dataset(ds);x=coords(ds);groups=set()
        hist=set(dat['group'][prior[ds]])
        for i,(c,cal,pool) in enumerate(partition(ds,prior[ds])):
            base_d=x.shape[1]
            block=f'{ds}_{c}_{i:02d}'
            base_name=block+'_natural'
            dom,r,cuts,idx,qs=calibrate(ds,c,cal,base_d)
            ids=rng(ds,c,i,'pool').permutation(pool)
            assert len(ids)>=384 and len(np.unique(ids))==len(ids)
            assert not np.isin(ids,np.r_[cal,prior[ds]]).any()
            gs=set(dat['group'][ids])
            assert not gs.intersection(groups) and not gs.intersection(dat['group'][cal])
            groups|=gs
            proc[block]=dict(pool=ids,cal=cal,cal_samples=idx,cuts=cuts,query_seeds={str(base_d):qs})
            def emit(kind,sel,rem,add,info,factor='main',value=0,k=K,rho=r,region=dom):
                profile='main' if factor=='main' else 'sens'
                name=block+'_'+kind if profile=='main' else block+f'_{factor}{value}'
                j=dict(name=name,dataset=ds,cls=c,split=i,profile=profile,block=block,
                       layout=kind,base_name=base_name,N=len(sel),k=k,rho=rho,
                       boxes=region.boxes,periodic=region.periodic,d=region.d,
                       rows=sel,removed=rem,added=add,detail=info,factor=factor,value=value)
                assert len(np.unique(sel))==len(sel) and np.isin(sel,ids).all()
                assert region.contains(load(j)[0]).all()
                assert set(sel)==set(ids[:N]).difference(rem).union(add)
                rows_all.append(j)
                summary.append(dict(**{h:j[h] for h in ('name','dataset','cls','block','split','profile','layout','base_name','factor','value','N','k','rho','d')},removed=len(rem),added=len(add),
                      before=info.get('target_before'),after=info.get('target_after')))
            base=ids[:N]
            emit('natural',base,[],[],{})
            emit('joint',*joint(ds,x,ids,cuts,i))
            typ=('edge','oblique','fragments')[(i+SOURCES.index(ds))%3]
            emit(typ,*stress(ds,x,ids,typ,dom,i))
            if i<2:
                for n in (48,192,384):
                    emit('natural',ids[:n],ids[n:N],ids[N:n],{},'n',n)
                for k in (2,8):
                    emit('natural',base,[],[],{},'k',k,k=k)
                for scale in (.90,1.10):
                    emit('natural',base,[],[],{},'rho',scale,rho=r*scale)
                if ds=='causal':
                    for dim in (2,3,5,6):
                        reg,rd,_,_,q=calibrate(ds,c,cal,dim)
                        proc[block]['query_seeds'][str(dim)]=q
                        emit('natural',base,[],[],{},'d',dim,region=reg,rho=rd)
            participants=np.unique(np.concatenate([j['rows'] for j in rows_all if j['block']==block and j['profile']=='main']))
            gra=set(dat['group'][participants])
            audit.append(dict(dataset=ds,block=block,cal_rows=len(cal),pool=len(ids),main_rows=len(participants),main_groups=len(gra),
                              prior_diagnosis_rows=len(prior[ds]),prev_diagnosis_row_overlap=len(np.intersect1d(participants,prior[ds])),
                              prev_diagnosis_group_overlap=len(gra.intersection(hist)),
                              prev_calibration_pool_overlap=len(np.intersect1d(participants,split(ds,c)[0])),
                              cal_overlap=0,other_block_group_overlap=0,rho=r))
    assert len(rows_all)==112 and len(set(j['name'] for j in rows_all))==112
    dump(OUT/'inputs.json',proc)
    dump(OUT/'jobs.json',rows_all)
    for nm,a in [('index',summary),('audit',audit)]:
        with open(OUT/(nm+'.csv'),'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=a[0].keys(),lineterminator='\n');w.writeheader();w.writerows(a)
    print('48 main + 64 paired sensitivity tasks')
if __name__=='__main__':
    build()
