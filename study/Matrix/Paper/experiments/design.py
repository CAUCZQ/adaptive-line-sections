"""Freeze grouped sources, radius, layout and row IDs before fitting any maps."""
import numpy as np
from pathlib import Path
import argparse,hashlib,json
from methods.domain import Domain,lard
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
LAYOUTS=['natural','axis','oblique','fragments']
BUDGETS={'M1':16384,'M2':16384,'M3':4095,'M4':4095,'M5':96,'M6':96,'M7':256,'M8':2047,'exact':0}
def seed(*args):
    return int.from_bytes(hashlib.sha256(("ALS-20261214|"+'|'.join(map(str,args))).encode()).digest()[:4],'little')
def dump(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,indent=1,ensure_ascii=False,default=lambda a:a.tolist()),encoding="utf8")
@lru_cache(None)
def dataset(name):
    name={'lard2':'lard','causal6':'causal'}.get(name,name)
    with np.load(ROOT/f'data/real/{name}.npz') as f:return {k:f[k] for k in f.files}
def coords(ds):
    data=dataset(ds);X=data['x']
    if ds=='lard2':return X[:,[0,3]]
    if ds=='causal6':return np.c_[X[:,:3],data['rotation']]
    return X
def domain(ds,c):
    if ds in ['lard','lard2']:return lard(4 if ds=='lard' else 2)
    if ds=='tless':return Domain([[[0,.5 if int(c) in (19,20) else 0],[1,1]]],(0,))
    return Domain.unit(coords(ds).shape[1])

def split(ds,c):
    dat=dataset(ds);ids=np.flatnonzero(dat['cls']==str(c))
    rng=np.random.default_rng(seed('split',ds.replace('lard2','lard').replace('causal6','causal')))
    if ds=='tless':
        cal=np.flatnonzero(np.isin(dat['cls'],['19'] if int(c)==20 else list('12345')))
        p=rng.permutation(ids);return cal,p[len(p)//5:],p[:len(p)//5]
    unique,inverse=np.unique(dat['group'],return_inverse=True);idx=rng.permutation(len(unique))[inverse[ids]]
    f=idx/len(unique)
    return ids[f<.2],ids[(f>=.2)&(f<.8)],ids[f>=.8]
def layout(X,ids,n,dom,kind,s,ratio=.15,delete_only=False):
    rng=np.random.default_rng(s)
    base=ids[:n]
    if kind=='natural':return base,np.array([],dtype=int),np.array([],dtype=int)
    q=X[ids];a,b=rng.permutation(dom.d)[:2]
    z=dom.sample(4,int(rng.integers(2**31)))
    offset=dom.delta(q,z[0])
    if kind=='axis':score=offset[:,a]
    elif kind=='oblique':
        slope=rng.choice([-1,1])*rng.uniform(.55,1.25)
        score=np.abs(q[:,a]-z[0,a]+slope*(q[:,b]-z[0,b]))
    elif kind=='fragments':
        score=np.minimum.reduce([np.linalg.norm(dom.delta(q,h)[:,[a,b]],axis=1) for h in z])
        edge=np.min(np.minimum(q,1.-q),axis=1)
        score=np.minimum(score,edge*10)
    else:raise ValueError(kind)
    count=round(n*ratio)
    idx=np.argsort(score[:n],kind='stable')[:count]
    cutoff=score[idx[-1]]
    suppl=ids[n:][score[n:]>cutoff][:count] if not delete_only else ids[:0]
    if len(suppl)<count and not delete_only:raise ValueError("insufficient replacement supply")
    return np.r_[np.delete(base,idx),suppl],base[idx],suppl

def make(ds,reps=5,profile="dev",size=None):
    data=dataset(ds);X=coords(ds)
    classes=sorted(np.unique(data['cls']).tolist())
    if ds=='tless':classes=[str(i) for i in range(6,31) if i!=19]
    all_runs=[];cards=[]
    for c in classes:
        dom=domain(ds,c);cal,pool,cand=split(ds,c)
        assert dom.contains(X[pool]).all()
        n=size or (2048 if ds=='lard2' else 256 if (ds=='tless' and c=='20') else 512)
        k=8 if ds=='lard2' else 4
        group=f'{profile}_{ds}_{c}';folder=ROOT/'manifests'/profile
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/f'{group}_pools.npz',calibration=cal,audit=pool,candidates=cand)
        if len(cal)<n or len(pool)<n*1.2:
            cards.append(dict(dataset=ds,cls=c,N=n,cal=len(cal),pool=len(pool),status='insufficient'));continue
        calibration=[]
        for j in range(5):
            rng=np.random.default_rng(seed('cal',ds,c,j))
            rows=rng.choice(cal,n,replace=False)
            calibration.append(dom.dk(X[rows],dom.sample(8192,seed('calq',ds,c,j)),k))
        r=.045 if ds=='lard2' else float(np.quantile(calibration,.9))
        common=dict(dataset=ds,cls=c,N=n,k=k,rho=r,cal=len(cal),pool=len(pool),candidates=len(cand),profile=profile)
        cards.append(dict(**common,status='ok',rho_each=[np.quantile(z,.9) for z in calibration]))
        repeat=1 if ds=='tless' and profile=='dev' else reps
        blocks=np.random.default_rng(seed(ds,c,'blocks')).permutation(pool)
        for i in range(repeat):
            # Independent source blocks where possible. Airport/sequence assignments stay in the audit pool.
            p=blocks if len(pool)<repeat*n*1.6 else np.array_split(blocks,repeat)[i]
            p=np.random.default_rng(seed(ds,c,i,'base')).permutation(p)
            for kind in LAYOUTS:
                name=f"{group}_{i:02d}_{kind}";s=seed(ds,c,i,kind)
                ids,removed,added=layout(X,p,n,dom,kind,s)
                assert len(ids)==len(set(ids))==n and not np.intersect1d(ids,cand).size
                job=dict(**common,layout=kind,split=i,name=name,seed=s,budgets=BUDGETS,rows=ids,removed=removed,added=added,
                         block_disjoint=bool(len(p)!=len(pool) or repeat==1),boxes=dom.boxes,periodic=dom.periodic)
                dump(folder/f'{name}.json',job);all_runs.append(name)
    dump(ROOT/'manifests'/profile/f'{ds}_plan.json',dict(tasks=all_runs,cards=cards))
    print(ds,len(all_runs),[(e['cls'],e.get('rho'),e['pool']) for e in cards],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('datasets',nargs='+');ap.add_argument('--reps',type=int,default=5);ap.add_argument('--profile',default='dev')
    ap.add_argument('--size',type=int,default=None)
    a=ap.parse_args()
    for ds in a.datasets:make(ds,a.reps,a.profile,a.size)
