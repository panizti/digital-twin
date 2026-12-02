"""Paired run bootstrap for descriptive equal-exposure comparisons."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import revision_analysis as R
import hybrid_evaluation as H

def run(root,out):
    models,tables=R.fit([H.load_run(root,s) for s in H.TRAIN],True)
    models={k:v for k,v in models.items() if k in R.CORE+list(R.MESSAGES)+["current_age"]}
    archive=pd.read_csv(root.parent/"metrics"/"per_run.csv")
    ids=archive.query('cohort=="confirmation"')[["scenario","seed"]].drop_duplicates().sort_values(["scenario","seed"])
    series={m:[] for m in models}
    ns=[]
    es=[]
    for s in ids.seed:
        r=H.load_run(root,s)
        ns.append(len(r["y"]))
        es.append(len(r["onsets"]))
        for m,p in R.score(r,models,tables):
            series[m].append(H.summarize_scores(r,p))
    rng=np.random.default_rng(76301)
    ix=np.column_stack([rng.integers(i,i+10,(2000,10)) for i in range(0,40,10)])
    weights=np.vstack((np.ones(40),[np.bincount(i,minlength=40) for i in ix]))
    rates=np.array([.05,.1,.2,.5,1.])
    results={}
    for m,runs in series.items():
        neg=np.concatenate([n for n,_ in runs])
        high=np.sort(neg)[-5000:]
        cuts=np.unique(np.r_[np.inf,high,np.nextafter(high,np.inf),np.concatenate([p for _,p in runs])])[::-1]
        f=np.vstack([len(n)-n.searchsorted(cuts) for n,_ in runs])
        h=np.vstack([len(p)-p.searchsorted(cuts) for _,p in runs])
        draws=[]
        for start in range(0,len(weights),100):
            w=weights[start:start+100]
            fps=w@f
            hits=w@h
            for x,y,n,e in zip(fps,hits,w@ns,w@es):
                keep=np.r_[x[1:]!=x[:-1],True]
                assert x[-1]>rates.max()*n/1440
                draws.append(100*np.interp(rates*n/1440,x[keep],y[keep])/e)
        results[m]=np.array(draws)
    pairs=[("machine_to_line","temporal_age"),("hierarchical_boosting","flat_boosting"),("machine_to_line","local_C_added"),("C_A","local_C_added"),("C_B","local_C_added"),("C_AB","local_C_added"),("C_AB_max","C_AB"),("machine_to_line","C_AB_max"),("temporal_age","current_age")]
    rows=[]
    for m,b in pairs:
        delta=results[m]-results[b]
        low,hi=np.percentile(delta[1:],[2.5,97.5],axis=0)
        for j,r in enumerate(rates):
            rows.append((r,m,b,delta[0,j],low[j],hi[j]))
    df=pd.DataFrame(rows,columns=["FP24","model","baseline","gain_pp","low","high"])
    df.to_csv(out/"paired_equal_burden.csv",index=False)
    exact=pd.read_csv(out/"equal_burden.csv")
    for a in df.itertuples():
        t=exact[np.isclose(exact.FP24,a.FP24)].set_index("model").recall
        np.testing.assert_allclose(a.gain_pp,t[a.model]-t[a.baseline],atol=1e-8)
    return df

if __name__=="__main__":
    from pathlib import Path
    import sys
    with threadpool_limits(1):
        run(Path(sys.argv[1]),Path(sys.argv[2]))
