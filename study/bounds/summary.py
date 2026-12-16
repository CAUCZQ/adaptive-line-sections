"""Summarize paired map results on the 64 inputs in study/tasks.json."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,argparse,itertools
import pandas as pd
import numpy as np
H=Path(__file__).resolve().parent
def read(f):
    return pd.read_csv(f,float_precision='round_trip')
def adjusted(records):
    x=pd.DataFrame(records)
    ix=np.argsort(x.p.values)
    x.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(x.p.values[ix]*np.arange(len(x),0,-1)))
    return x
def flip(x,seednum):
    a=np.abs(x[x!=0])
    n=len(a)
    if n==0:return 1.,'exact'
    if (x>=0).all() or (x<=0).all():return 2.**(1-n),'exact'
    atol=64*np.finfo(float).eps*sum(a)
    if n<=16:
        z=np.array([0.])
        for v in a:z=np.r_[z+v,z-v]
        return float((np.abs(z)>=abs(sum(x))-atol).mean()),'exact'
    rng=np.random.default_rng(seednum)
    c=0
    for _ in range(64):
        z=(rng.integers(2,size=(16384,n),dtype=np.int8)*2-1)@a
        c+=int((np.abs(z)>=abs(sum(x))-atol).sum())
    return (1+c)/(1+1048576),'MC'
def test(z,seednum,boot=True):
    z=z.groupby(level=['dataset','block']).mean()
    rng=np.random.default_rng(seednum)
    p,alg=flip(z.values,seednum+100)
    r=dict(blocks=len(z),wins=int((z>0).sum()),ties=int((z==0).sum()),losses=int((z<0).sum()),diff_pp=z.mean(),p=p,test=alg)
    if boot:
        y=sum(rng.choice(t.values,(131072,len(t))).sum(axis=1) for _,t in z.groupby(level='dataset'))/len(z)
        lo,hi=np.quantile(y,[.025,.975])
        r.update(lo_pp=lo,hi_pp=hi,seed=seednum)
    return r
def panels(x):
    yield 'natural',x[x.set=='natural']
    yield 'controlled',x[x.set=='controlled']
    yield 'primary_natural',x[(x.cohort=='main')&(x.set=='natural')]
    yield 'additional_natural',x[(x.cohort=='standard')&(x.set=='natural')]
    yield 'joint',x[x.layout=='joint']
    yield 'localized',x[(x.set=='controlled')&(x.layout!='joint')]
    yield 'primary_legacy',x[x.cohort=='main']
def main(O):
    tasks=json.loads((H.parent/'tasks.json').read_text())
    raw=read(O/'runs.csv')
    assert set(raw.name)=={d['name'] for d in tasks} and len(raw)==64*3*3
    assert raw.groupby('name').tree_digest.nunique().eq(1).all()
    assert raw.nodes.max()<=2047
    idx=['name','axes']
    times=['geom_ms','encode_ms','bound_ms','build_ms']
    for k in ['width_pp','delta_pp','iou_lower','lower','upper']:
        assert raw.groupby(idx)[k].nunique().eq(1).all()
    df=raw[raw.rep==0].drop(columns=times+['rep','order','order_seed']).merge(
        raw.groupby(idx,as_index=False)[times].median(),on=idx,validate='1:1').merge(
        read(O/'probe_counts.csv'),on=idx,validate='1:1')
    assert len(df)==64*3
    with np.load(O/'masks.npz') as masks:
        for n,g in df.groupby('name'):
            y=np.unpackbits(masks[n+'__truth']).astype(bool)
            assert len(y)==131072
            for row in g.itertuples():
                p=np.unpackbits(masks[n+'__'+row.axes]).astype(bool)
                assert (int((y&p).sum()),int((y&~p).sum()),int((~y&p).sum()),int((~y&~p).sum()))==(row.tp,row.fn,row.fp,row.tn)
    np.testing.assert_allclose(df.iou,df.tp/(df.tp+df.fn+df.fp),atol=1e-14)
    np.testing.assert_allclose(df.iou_lower,df.lower/(df.lower+df.delta),atol=1e-14)
    np.testing.assert_allclose(df.width_pp,100*(df.upper-df.lower),atol=1e-13)
    np.testing.assert_allclose(df.delta_pp,100*df[['whole_shell','local_shell','W']].min(axis=1),atol=1e-14)
    base=df[df['axes']=='none'].set_index('name')
    df['new_gap_pp']=100*(df.lower-df.name.map(base.lower))
    df['new_covered_pp']=100*(df.name.map(base.upper)-df.upper)
    assert (df[['new_gap_pp','new_covered_pp']].values>=-1e-10).all()
    df.to_csv(O/'per_map.csv',index=False)
    summary=[];pairs=[]
    for st,g in panels(df):
        for ds,sub in [('ALL',g),*g.groupby('dataset')]:
            for m in ['none','first','all']:
                t=sub[sub['axes']==m]
                summary.append(dict(set=st,dataset=ds,axes=m,n=len(t),width_pp=t.width_pp.mean(),delta_pp=t.delta_pp.mean(),
                    iou_lb=t.iou_lower.mean(),met_99=int((t.iou_lower>=.99).sum()),fn=int(t.fn.sum()),fp=int(t.fp.sum()),
                    probes=t.n_test.sum(),iou=t.iou.mean(),new_gap_pp=t.new_gap_pp.mean(),new_covered_pp=t.new_covered_pp.mean(),
                    kib=t.bytes.mean()/1024,**{k:t[k].mean() for k in times}))
        if st in ('natural','controlled'):
            for metric in ['width_pp','delta_pp']:
                a=g.pivot(index=['dataset','block','name'],columns='axes',values=metric)
                for m in ['none','first']:
                    z=a[m]-a['all']
                    pairs.append(dict(set=st,contrast=m,metric=metric,base=a[m].mean(),als=a['all'].mean(),
                        pct=100*z.mean()/a[m].mean(),**test(z,931000+len(pairs))))
    f=pd.DataFrame(summary)
    f.to_csv(O/'summary.csv',index=False)
    print(f.query('dataset=="ALL" and set in ["natural","controlled"]').T.to_string())
    adj=adjusted(pairs)
    adj.to_csv(O/'paired.csv',index=False)
    print(adj.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results')
    main(H/p.parse_args().out)
