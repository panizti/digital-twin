"""Re-estimate the static network on the reference log using six binary columns."""
from itertools import product
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

NAMES=["F_A","Q_A","F_B","Q_B","F_C","Q_C"]

def run_static(archive, output):
    output.mkdir(exist_ok=True,parents=True)
    cols=[c for m in "ABC" for c in (f"failure Machine {m}",f"Machine {m} flag")]
    with ZipFile(archive) as z:
        member,=[n for n in z.namelist() if n.endswith("/merged_logs/merged_logs.csv")]
        with z.open(member) as f:
            x=pd.read_csv(f,usecols=cols)[cols].to_numpy()
    assert np.isin(x,[0,1]).all()
    states=np.array(list(product(range(2),repeat=6)))
    freq=np.bincount(x @ (2**np.arange(5,-1,-1)),minlength=64)
    gram=(states.T*freq)@states/len(x)
    bounds=[(0,0) if i==j or j%2==0 else (None,None) for i in range(6) for j in range(6)]
    weights=np.zeros(36)
    rho,alpha,old=1.,0.,np.inf
    with threadpool_limits(1):
        for iteration in range(100):
            while rho<1e20:
                def objective(w):
                    W=w.reshape(6,6)
                    e=expm(W*W)
                    h=np.trace(e)-6
                    residual=np.eye(6)-W
                    loss=np.sum(residual*(gram@residual))/2
                    grad=-gram@residual+(alpha+rho*h)*2*W*e.T
                    return loss+alpha*h+rho*h*h/2, grad.ravel()
                res=minimize(objective,weights,jac=True,bounds=bounds,method="L-BFGS-B",options={"ftol":1e-13,"maxiter":1000})
                W=res.x.reshape(6,6)
                h=np.trace(expm(W*W))-6
                if h<=.25*old: break
                rho*=10
            weights=res.x.copy()
            old=h
            alpha+=rho*h
            if h<=1e-8: break
    edges=np.argwhere(np.abs(W)>=.3)
    edge_df=pd.DataFrame([(NAMES[i],NAMES[j],W[i,j]) for i,j in edges],columns=["source","target","weight"])
    edge_df.to_csv(output/"static_edges.csv",index=False)
    parents=[np.flatnonzero(np.abs(W[:,j])>=.3) for j in range(6)]
    joint=np.ones(64)
    for j,par in enumerate(parents):
        for config in product(range(2),repeat=len(par)):
            mask=(states[:,par]==config).all(axis=1)
            p=(freq[mask & (states[:,j]==1)].sum()+1)/(freq[mask].sum()+2)
            joint[mask]*=np.where(states[mask,j],p,1-p)
    np.testing.assert_allclose(joint.sum(),1)
    pairs=[(5,None),(0,1),(2,3),(4,5),(0,5),(2,5),(1,5),(3,5)]
    probabilities=[]
    for j,k in pairs:
        mask=np.ones(64,bool) if k is None else states[:,k]==1
        probabilities.append((NAMES[j],"none" if k is None else NAMES[k],joint[mask & (states[:,j]==1)].sum()/joint[mask].sum()))
    probs=pd.DataFrame(probabilities,columns=["target","condition_equal_to_one","probability"])
    probs.to_csv(output/"static_posteriors.csv",index=False)
    print(len(x),"observations")
    print(edge_df.to_string(index=False))
    print(probs.to_string(index=False))
    return edge_df,probs
