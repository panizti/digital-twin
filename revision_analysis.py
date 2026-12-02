"""Reproduce operating points, paired contrasts and diagnostic equal-burden curves."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits
import hybrid_evaluation as H

BUDGETS = (.2, .5, 1.)
CORE = list(H.MODELS)
SLICES = {
    "current": list(range(6)), "history": list(range(30)),
    "current_age": list(range(6)) + list(range(30, 36)),
    "ages_only": list(range(30, 36)), "C_clock": [32],
}
MESSAGES = {"C_A": [0, 1], "C_B": [0, 2], "C_AB": [0, 1, 2], "C_AB_max": [0, 1, 2, 3]}
ALL = CORE + list(SLICES) + list(MESSAGES)

def fit(runs, extra):
    models, tables = H.train_models(runs)
    if extra:
        flat = np.vstack([r["flat"] for r in runs])
        y = np.concatenate([r["y"] for r in runs])
        msg = np.vstack([H.hierarchy_inputs(r, H.machine_tables([s for s in runs if s is not r])) for r in runs])
        for name in list(SLICES) + list(MESSAGES):
            X = features(flat, msg, name)
            models[name] = clone(models["temporal_age"]).fit(X, y)
        # A completion resets the C clock. A new 474-second gap cannot form
        # within a 300-second horizon after a reset. Estimate the risk of
        # reaching that boundary using training-only, 30-second age bands.
        models["C_age_risk"] = ClockRisk(flat[:,32], y)
    return models, tables

class ClockRisk:
    def __init__(self, ages, labels):
        band = ages.astype(int) // 30
        total = np.bincount(band, minlength=16)
        positive = np.bincount(band, weights=labels, minlength=16)
        self.risk = (positive + 1) / (total + 2)

    def predict_proba(self, flat):
        ages = flat[:,32].astype(int)
        probability = np.where(ages + 300 >= 474, self.risk[ages // 30], 0.)
        return np.column_stack((1-probability, probability))

def features(flat, msg, name):
    if name in SLICES:
        return flat[:, SLICES[name]]
    if name in MESSAGES:
        return np.column_stack((flat, msg[:, MESSAGES[name]]))
    return H.design(flat, msg, name)

def score(run, models, tables):
    msg = H.hierarchy_inputs(run, tables)
    for name, model in models.items():
        yield name, model.predict_proba(features(run["flat"], msg, name))[:, 1]

def thresholds(summaries, budget, omit=None):
    selected = {}
    for name, items in summaries.items():
        hit = np.zeros(len(H.GRID), int)
        fp = np.zeros_like(hit)
        ok = np.ones(len(hit), bool)
        for seed, (n, neg, peaks) in items.items():
            if seed == omit:
                continue
            hit += len(peaks) - np.searchsorted(peaks, H.GRID)
            errors = len(neg) - np.searchsorted(neg, H.GRID)
            fp += errors
            ok &= errors * 1440 / n <= budget + 1e-12
        ix = np.flatnonzero(ok)
        selected[name] = H.GRID[ix[np.lexsort((-H.GRID[ix], fp[ix], -hit[ix]))[0]]]
    return selected

def validation(runs, models, tables):
    groups = {m: {} for m in models}
    for r in runs:
        for m, p in score(r, models, tables):
            groups[m][r["seed"]] = (len(p), *H.summarize_scores(r, p))
    return groups

def counts(neg, peaks, cutoff):
    return len(neg)-neg.searchsorted(cutoff), len(peaks)-peaks.searchsorted(cutoff)

def aggregate(df):
    keys = ["cohort", "model", "budget"]
    a = df.groupby(keys).agg(n=("n","sum"),events=("events","sum"),detected=("detected","sum"),
            FP=("false_samples","sum"), over=("over","sum"), AP=("AP","mean"), Brier=("Brier","mean")).reset_index()
    a["recall"] = 100*a.detected/a.events
    a["FP24"] = 1440*a.FP/a.n
    return a

def analyze(root, out):
    out.mkdir(parents=True, exist_ok=True)
    archive = pd.read_csv(root.parent/"metrics"/"per_run.csv")
    train = [H.load_run(root,s) for s in H.TRAIN]
    val = [H.load_run(root,s) for s in H.VAL]
    models,tables = fit(train,True)
    summaries = validation(val,models,tables)
    cuts = {b:thresholds(summaries,b) for b in BUDGETS}
    pd.DataFrame(cuts).rename_axis("model").to_csv(out/"validation_thresholds.csv")
    clock = []
    for folder in sorted(root.glob("seed*")):
        d = pd.read_csv(folder/"timeseries_60s.csv",usecols=["Q_C","age_since_completion_C_s"])
        clock.append((folder.name,len(d),int(((d.age_since_completion_C_s>473)!=d.Q_C).sum())))
    pd.DataFrame(clock,columns=["run","minutes","mismatches"]).to_csv(out/"clock_audit.csv",index=False)
    rows = []
    pooled = {m:[[],[]] for m in models}
    for key in archive[["cohort","scenario","seed"]].drop_duplicates().itertuples(index=False):
        r = H.load_run(root,key.seed)
        for m,p in score(r,models,tables):
            neg,peaks = H.summarize_scores(r,p)
            if key.cohort=="confirmation":
                pooled[m][0].append(neg)
                pooled[m][1].append(peaks)
            ap = average_precision_score(r["y"],p)
            br = brier_score_loss(r["y"],p)
            for b,c in cuts.items():
                fp,hits = counts(neg,peaks,c[m])
                rows.append(dict(cohort=key.cohort,scenario=key.scenario,seed=key.seed,model=m,budget=b,threshold=c[m],n=len(p),positives=r["y"].sum(),events=len(peaks),detected=hits,false_samples=fp,over=fp*1440/len(p)>b+1e-12,AP=ap,Brier=br))
    df=pd.DataFrame(rows)
    cols=["cohort","scenario","seed","model"]
    comp=df[(df.budget==1)&df.model.isin(CORE)].merge(archive,on=cols,validate="one_to_one",suffixes=("","_arch"))
    assert len(comp)==len(archive)==600
    for col in ["n","positives","events","detected","false_samples"]:
        np.testing.assert_array_equal(comp[col],comp[col+"_arch"])
    for col,tol in [("threshold",1e-12),("AP",1e-12),("Brier",1e-9)]:
        np.testing.assert_allclose(comp[col],comp[col+"_arch"],atol=tol,rtol=0)
    df.to_csv(out/"per_run.csv",index=False)
    aggregate(df).to_csv(out/"operating_points.csv",index=False)
    conf=df[df.cohort=="confirmation"]
    pairs(conf,out)
    equal_burden(pooled,int(conf[(conf.budget==1)&(conf.model=="temporal_age")].n.sum()),out)
    print("Reproduced all 600 archive records. Clock audit:",sum(t[2] for t in clock),"mismatches.",flush=True)

def pairs(conf,out):
    keys=["scenario","seed"]
    baselines={"flat_boosting":"temporal_age","hierarchical_boosting":"flat_boosting","local_C_added":"temporal_age","machine_to_line":"temporal_age"}
    comparisons=list(baselines.items())+[("machine_to_line","local_C_added"),("temporal_age","current_age"),("current_age","current"),("history","current"),("temporal_age","history"),("C_AB","local_C_added"),("C_AB_max","C_AB"),("machine_to_line","C_AB_max")]
    rng=np.random.default_rng(76301)
    ix=np.concatenate([rng.integers(i,i+10,(10000,10)) for i in range(0,40,10)],axis=1)
    rows=[]
    for b,g in conf.groupby("budget"):
        for m,base in comparisons:
            s=g[g.model==m].set_index(keys).sort_index()
            t=g[g.model==base].set_index(keys).loc[s.index]
            assert list(s.groupby(level=0).size())==[10]*4
            for metric,col,den,factor in [("recall_pp","detected","events",100),("FP24","false_samples","n",1440)]:
                delta=(s[col]-t[col]).to_numpy()
                exposure=s[den].to_numpy()
                draws=factor*delta[ix].sum(1)/exposure[ix].sum(1)
                low,high=np.percentile(draws,[2.5,97.5])
                rows.append((b,m,base,metric,factor*delta.sum()/exposure.sum(),low,high))
    pd.DataFrame(rows,columns=["budget","model","baseline","metric","delta","low","high"]).to_csv(out/"paired.csv",index=False)

def equal_burden(pooled,n,out):
    # A negative-score tie moves an entire block across threshold. Use a mixture
    # of adjacent attainable operating points to equalize expected FP counts.
    rows=[]
    for m,(neg,peaks) in pooled.items():
        neg=np.sort(np.concatenate(neg))
        peaks=np.sort(np.concatenate(peaks))
        top=neg[-min(5000,len(neg)):]
        cutoffs=np.unique(np.r_[np.inf,top,np.nextafter(top,np.inf),peaks])
        x=len(neg)-neg.searchsorted(cutoffs)
        hits=len(peaks)-peaks.searchsorted(cutoffs)
        curve=pd.DataFrame({"FP":x,"hits":hits}).groupby("FP").hits.max()
        for rate in np.linspace(0,1,101):
            target=rate*n/1440
            lo,hi=curve.index[curve.index<=target][-1],curve.index[curve.index>=target][0]
            recall=100*np.interp(target,curve.index,curve)/len(peaks)
            rows.append((m,rate,target,lo,hi,recall))
    pd.DataFrame(rows,columns=["model","FP24","expected_FP","left_FP","right_FP","recall"]).to_csv(out/"equal_burden.csv",index=False)

def sensitivity(root,out):
    train=[H.load_run(root,s) for s in H.TRAIN]
    val=[H.load_run(root,s) for s in H.VAL]
    archive=pd.read_csv(root.parent/"metrics"/"per_run.csv")
    ids=archive.loc[archive.cohort.eq("confirmation"),"seed"].unique()
    runs=[H.load_run(root,int(s)) for s in ids]
    rows=[]
    for missing in [None]+H.TRAIN:
        models,tables=fit([r for r in train if r["seed"]!=missing],False)
        groups=validation(val,models,tables)
        variants=[(s,thresholds(groups,1,s)) for s in H.VAL] if missing is None else [(None,thresholds(groups,1))]
        for r in runs:
            for m,p in score(r,models,tables):
                neg,peaks=H.summarize_scores(r,p)
                for v,cuts in variants:
                    fp,hits=counts(neg,peaks,cuts[m])
                    rows.append((missing,v,r["seed"],m,cuts[m],len(p),len(peaks),hits,fp))
        print("Sensitivity fold",missing,flush=True)
    pd.DataFrame(rows,columns=["omitted_training","omitted_validation","test_seed","model","threshold","n","events","detected","FP"]).to_csv(out/"sensitivity.csv",index=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["main","sensitivity"])
    parser.add_argument("--root",type=Path,default=Path("processed"))
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    with threadpool_limits(1):
        (analyze if args.mode=="main" else sensitivity)(args.root,args.out)
