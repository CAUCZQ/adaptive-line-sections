"""Geometric disagreement bounds for Q16, with no reference or blind inputs."""
import json,math
from pathlib import Path
import numpy as np
import pandas as pd

from methods.fastbox import FastBox
from methods.flats import Flats
from methods.peel import Strips
ROOT=Path(__file__).resolve().parent
NODE=np.dtype('f8,i4,i4,i4,i4,i4,i1,i1,i2')
LEAF=np.dtype('i4,i4,i4,i4,f8,f8,f8')

def shell(r,E,d):
    # Stable subtraction of the inner d-ball. Shortest-arc folding restricts
    # a full Euclidean shell to the product of the fundamental intervals.
    outer=r*r+E
    a=np.minimum(2*E,outer)
    unit=math.pi**(d/2)/math.gamma(d/2+1)
    if d==2:return unit*a
    if d==4:return unit*a*(2*outer-a)
    raise ValueError('only audited 2D and 4D tasks')

def bound(o,dom,L,U,p=None):
    if p is None:p=Flats(o,False)
    d,r=dom.d,o.rho
    info=p.leaves.ravel().view(LEAF)
    active=info['f1']>0
    E=np.zeros(len(info))
    E[active]=info['f5'][active]/info['f4'][active]
    emax=float(E.max(initial=0))
    global_bound=len(o.x)*float(shell(r,emax,d))/dom.volume
    local=0.
    pairs=0
    if active.any():
        nodes=o.z[:o._nodes*32].view(NODE)
        nd=nodes[(nodes['f1']<0)&(nodes['f6']<0)]
        assert len(nd)==len(info)
        B=(o.z[o._nodes*32:o._start].view('d').reshape(-1,2*d+1)[:,1:]
           if p.tight is None else p.tight)
        width=B[:,d:]-B[:,:d]
        volumes=np.prod(width,axis=1)
        count=np.where(active,nd['f4'],0)
        ix=np.repeat(np.arange(len(nd)),count)
        j=np.arange(len(ix))+np.repeat(nd['f3']-np.cumsum(count)+count,count)
        x=o.x[o.z[o._start:].view('i4')[j]]
        c=(B[:,:d]+B[:,d:])*.5
        h=width[ix]*.5
        a=dom.delta(x,c[ix])
        pad=128*np.finfo(float).eps*(1+r*r+d)
        mn=np.maximum(0,a-h-pad)
        mx=a+h+pad
        # Number of monotone branches of the unsigned distance, counting
        # multiplicity of regular levels, is <=2 even across the periodic seam.
        mult=np.where(mn==0,2,1)
        for axis in dom.periodic:
            mult[mx[:,axis]>=.5,axis]=2
            mx[:,axis]=np.minimum(.5,mx[:,axis])
        lo2=mn*mn
        hi2=mx*mx
        e=E[ix]
        low=np.maximum(mn,np.sqrt(np.maximum(0,(r*r-e-pad)[:,None]-(hi2.sum(axis=1)[:,None]-hi2))))
        high=np.minimum(mx,np.sqrt(np.maximum(0,(r*r+e+pad)[:,None]-(lo2.sum(axis=1)[:,None]-lo2))))
        # All shell points project into these coordinate intervals.
        projection=np.minimum(width[ix],mult*np.maximum(0,high-low+pad))
        # Uniform fiber length over any transverse coordinates. The distance
        # squared varies over a band of width at most 2E.
        cap=np.minimum(projection,mult*(2*e[:,None])/(np.sqrt(low**2+2*e[:,None])+low))
        v=np.minimum(volumes[ix],shell(r,e,d))
        for axis in range(d):
            volume=cap[:,axis].copy()
            for i in range(d):
                if i!=axis:volume*=projection[:,i]
            v=np.minimum(v,volume)
        aggregate=np.bincount(ix,weights=v,minlength=len(nd))
        local=float(np.minimum(aggregate,volumes).sum()/dom.volume)
        pairs=len(ix)
    W=max(0.,U-L)
    delta=max(0.,min(1.,W,global_bound,local))
    iou_lower=max(0.,1-delta/max(L+delta,1e-300)) if delta>0 else 1.
    return dict(lower=L,upper=U,W=W,max_E=emax,leaf_pairs=pairs,whole_shell=global_bound,
                local_shell=local,delta=delta,delta_pp=100*delta,iou_lower=iou_lower)

def tests():
    from methods.domain import Domain
    dom=Domain.unit(2,(0,))
    for x,k,r,w in [(np.array([[.5,.5]]),1,2.,0.),(np.zeros((0,2)),1,.3,0.),
                    (np.array([[0.,0.],[.5,1.]]),2,.55,None),(np.array([[.5,.5]]),1,.25,None)]:
        b=FastBox(x,dom,k,r,1)
        p=Strips(b,dom)
        for o,l,u in [(b,b.lower,b.upper),(p.model,p.lower,p.upper)]:
            z=bound(o,dom,l,u)
            assert 0<=z['delta']<=z['W']+1e-13 and 0<=z['iou_lower']<=1
            if w==0:assert z['delta']==0 and z['iou_lower']==1
    print('empty / complete / wrapping / tangent checks passed',flush=True)

