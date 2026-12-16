def fit(method,x,dom,k,rho,budget,seed,**kwargs):
    if method=="M8":
        from .als import ALS
        return ALS(x,dom,k,rho,budget,**kwargs)
    from .baselines import fit as baseline
    return baseline(method,x,dom,k,rho,budget,seed,**kwargs)
