"""Five-minute C-delay warning from machine-level forecasts and line-level history."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

T = 1036800
LAGS = (0, 1, 2, 5, 10)
TRAIN = list(range(1101, 1109))
VAL = list(range(2101, 2105))
SCENARIOS = {3: "reference", 4: "higher_failure", 5: "longer_repair", 6: "smaller_buffers"}
MODELS = ("temporal_age", "local_C_added", "machine_to_line", "flat_boosting", "hierarchical_boosting")
NODES = [f"{v}_{m}" for m in "ABC" for v in ("F", "Q")]
GRID = np.r_[np.linspace(0, 1, 1001), np.inf]


def load_run(root, seed):
    folder = root / f"seed{seed}"
    d = pd.read_csv(folder / "timeseries_60s.csv")
    ep = pd.read_csv(folder / "episodes_1s.csv")
    t = d.second.to_numpy()
    np.testing.assert_array_equal(t, np.arange(0, T, 60))
    valid = (t >= 600) & (t + 300 < T)
    use = valid & d.Q_C.eq(0).to_numpy()
    np.testing.assert_array_equal(use, d.eligible_prediction)
    delays = np.sort(ep.loc[ep.variable.eq("Q_C") & ep.start_second.gt(0), "start_second"])
    y = (np.searchsorted(delays, t[use] + 300, "right") >
         np.searchsorted(delays, t[use], "right")).astype(int)
    np.testing.assert_array_equal(y, d.target_onset_5min[use])
    # Include every event with a complete warning window and any eligible sample.
    onsets = []
    for onset in delays:
        start = ((onset - 300 + 59) // 60) * 60
        last = ((onset - 1) // 60) * 60
        if start >= t[valid][0] and last <= t[valid][-1] and np.any((t[use] >= start) & (t[use] <= last)):
            onsets.append(onset)
    flat = np.column_stack(
        [d[col].shift(lag)[use] for lag in LAGS for col in NODES]
        + [d[f"age_since_completion_{m}_s"][use] for m in "ABC"]
        + [d[f"has_completed_{m}"][use] for m in "ABC"]
    )
    local = {}
    for m in "ABC":
        # Coarse and fine contexts use only information available at the sample.
        # Shrink sparse temporal configurations toward current-state frequencies.
        age_min = np.minimum(d[f"age_since_completion_{m}_s"].to_numpy() // 60, 10)
        coarse = (age_min * 2 + d[f"F_{m}"].to_numpy()) * 2 + d[f"Q_{m}"].to_numpy()
        fine = coarse * 2 + d[f"has_completed_{m}"].to_numpy()
        for lag in LAGS[1:]:
            for node in ("F", "Q"):
                fine = fine * 2 + d[f"{node}_{m}"].shift(lag, fill_value=0).to_numpy()
        # Auxiliary training label, used only in the machine-level fit.
        future = d[f"Q_{m}"].shift(-5, fill_value=0).to_numpy()
        local[m] = (coarse.astype(int), fine.astype(int), future)
    return dict(seed=seed, times=t[use], y=y, valid=valid, use=use, flat=flat,
                local=local, onsets=np.array(onsets, dtype=int))


def machine_tables(runs):
    tables = {}
    for m in "ABC":
        levels = [np.concatenate([r["local"][m][j][r["valid"]] for r in runs]) for j in range(3)]
        coarse, fine, future = levels
        n = np.bincount(coarse, minlength=44)
        p0 = (np.bincount(coarse, weights=future, minlength=44) + 1) / (n + 2)
        size = 44 * 512
        n1 = np.bincount(fine, minlength=size)
        tables[m] = (np.bincount(fine, weights=future, minlength=size)
                     + 20 * p0[np.arange(size) // 512]) / (n1 + 20)
    return tables


def hierarchy_inputs(run, tables):
    a, b, c = [tables[m][run["local"][m][1][run["use"]]] for m in "ABC"]
    upstream = np.maximum(a, b)
    return np.column_stack((c, a, b, upstream, upstream * c))


def design(flat, messages, model):
    if model == "local_C_added":
        return np.column_stack((flat, messages[:, 0]))
    if model in ("machine_to_line", "hierarchical_boosting"):
        return np.column_stack((flat, messages))
    return flat


def train_models(train_runs):
    # Every training row receives auxiliary predictions from other runs.
    messages = []
    for held_out in train_runs:
        tables = machine_tables([r for r in train_runs if r is not held_out])
        messages.append(hierarchy_inputs(held_out, tables))
    messages = np.vstack(messages)
    flat = np.vstack([r["flat"] for r in train_runs])
    y = np.concatenate([r["y"] for r in train_runs])
    fitted = {}
    for model in MODELS:
        if model in ("flat_boosting", "hierarchical_boosting"):
            est = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                  min_samples_leaf=40, l2_regularization=1, early_stopping=False, random_state=1101)
        else:
            est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=1101))
        fitted[model] = est.fit(design(flat, messages, model), y)
    return fitted, machine_tables(train_runs)


def summarize_scores(run, p):
    t = run["times"]
    peaks = []
    for onset in run["onsets"]:
        lo, hi = np.searchsorted(t, onset - 300), np.searchsorted(t, onset - 180, "right")
        peaks.append(p[lo:hi].max() if hi > lo else -np.inf)
    return np.sort(p[run["y"] == 0]), np.sort(peaks)


def threshold_on_validation(validation):
    hits = np.zeros(len(GRID), dtype=int)
    fp = np.zeros(len(GRID), dtype=int)
    ok = np.ones(len(GRID), dtype=bool)
    for r, p in validation:
        negatives, peaks = summarize_scores(r, p)
        hits += len(peaks) - np.searchsorted(peaks, GRID)
        errors = len(negatives) - np.searchsorted(negatives, GRID)
        fp += errors
        ok &= errors * 1440 / len(p) <= 1 + 1e-12
    candidates = np.flatnonzero(ok)
    order = np.lexsort((-GRID[candidates], fp[candidates], -hits[candidates]))
    return GRID[candidates[order[0]]]


def scores(run, model, est, tables):
    x = design(run["flat"], hierarchy_inputs(run, tables), model)
    return est.predict_proba(x)[:, 1]


def evaluate(root, output, fresh=False, confirmation=False):
    runs = [load_run(root, s) for s in TRAIN]
    models, tables = train_models(runs)
    validation = [load_run(root, s) for s in VAL]
    thresholds = {m: threshold_on_validation([(r, scores(r, m, models[m], tables)) for r in validation])
                  for m in MODELS}
    rows = []
    cohorts = [("original", 100)]
    if fresh or confirmation:
        cohorts.append(("fresh", 200))
    if confirmation:
        cohorts.append(("confirmation", 300))
    for cohort, offset in cohorts:
        for group, scenario in SCENARIOS.items():
            for i in range(1, 11):
                seed = 1000 * group + offset + i
                r = load_run(root, seed)
                for m, est in models.items():
                    p = scores(r, m, est, tables)
                    neg, peaks = summarize_scores(r, p)
                    threshold = thresholds[m]
                    rows.append(dict(cohort=cohort, scenario=scenario, seed=seed, model=m, threshold=threshold,
                        n=len(p), positives=int(r["y"].sum()), events=len(peaks), detected=int((peaks >= threshold).sum()),
                        false_samples=int((neg >= threshold).sum()), AP=average_precision_score(r["y"], p),
                        Brier=brier_score_loss(r["y"], p)))
    output.mkdir(parents=True, exist_ok=True)
    by_run = pd.DataFrame(rows)
    by_run.to_csv(output/"per_run.csv", index=False)
    summary = by_run.groupby(["cohort", "scenario", "model"]).agg(
        n=("n","sum"), events=("events","sum"), detected=("detected","sum"), false_samples=("false_samples","sum"),
        AP=("AP","mean"), Brier=("Brier","mean"))
    summary["recall_pct"] = 100 * summary.detected / summary.events
    summary["false_per_24h"] = 1440 * summary.false_samples / summary.n
    summary.to_csv(output/"by_scenario.csv")
    # Paired run bootstrap preserves the two models' predictions on the same trajectory.
    rng = np.random.default_rng(76301)
    contrasts = []
    for (cohort, scenario), df in by_run.groupby(["cohort", "scenario"]):
        pivot = df.pivot(index="seed", columns="model", values="detected")
        events = df.groupby("seed").events.first().reindex(pivot.index).to_numpy()
        picks = rng.integers(len(events), size=(10000,len(events)))
        for model, baseline in (("machine_to_line","temporal_age"), ("machine_to_line","local_C_added"),
                                ("machine_to_line","flat_boosting"), ("hierarchical_boosting","flat_boosting")):
            d = (pivot[model] - pivot[baseline]).to_numpy()
            dist = 100 * d[picks].sum(axis=1) / events[picks].sum(axis=1)
            lo, hi = np.percentile(dist,[2.5,97.5])
            contrasts.append(dict(cohort=cohort,scenario=scenario,model=model,baseline=baseline,
                    recall_gain_pp=100*d.sum()/events.sum(),ci95_low=lo,ci95_high=hi))
    # Co-primary descriptive contrasts. Resample whole runs within each scenario.
    pooled = []
    for cohort, group in by_run.groupby("cohort"):
        base = group[group.model.eq("temporal_age")].sort_values(["scenario","seed"])
        ids = base.seed.to_numpy()
        blocks = np.arange(len(ids)).reshape(4,10)
        draws = np.concatenate([rng.choice(b, (10000, 10)) for b in blocks], axis=1)
        for model, baseline in (("machine_to_line","temporal_age"),
                                ("machine_to_line","local_C_added"),
                                ("hierarchical_boosting","flat_boosting")):
            left = group[group.model.eq(model)].set_index("seed").loc[ids]
            right = group[group.model.eq(baseline)].set_index("seed").loc[ids]
            for metric in ("recall_pp","AP","Brier"):
                if metric == "recall_pp":
                    diff = (left.detected - right.detected).to_numpy() * 100
                    denom = left.events.to_numpy()
                else:
                    diff = (left[metric] - right[metric]).to_numpy()
                    denom = np.ones(len(diff))
                boot = diff[draws].sum(axis=1) / denom[draws].sum(axis=1)
                lo, hi = np.percentile(boot, [2.5,97.5])
                pooled.append(dict(cohort=cohort,model=model,baseline=baseline,metric=metric,
                                   difference=diff.sum()/denom.sum(),low=lo,high=hi))
    pd.DataFrame(pooled).to_csv(output/"stratified_paired_contrasts.csv",index=False)
    pd.DataFrame(contrasts).to_csv(output/"paired_recall.csv",index=False)
    print(summary[["events","recall_pct","false_per_24h","AP","Brier"]].round(5).to_string())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed",type=Path,default=Path.home()/"manufacturing_v2"/"dataset_v2"/"processed")
    parser.add_argument("--out",type=Path,default=Path("hybrid_results"))
    parser.add_argument("--fresh",action="store_true",help="Include the fresh cohort (3201–3210, etc.).")
    parser.add_argument("--confirmation",action="store_true",help="Include both additional cohorts.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        evaluate(args.processed,args.out,args.fresh,args.confirmation)
