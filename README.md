# Early warning of assembly delays

Run notebooks 01, 02 and 03 in this directory with a Python kernel. Each already contains its execution outputs. Extract the entire ZIP first. No simulation, external path or GPU is required. The included CSVs are compact simulator replays. The independent static log comes from Lippi et al. (2023), DOI 10.1016/j.compind.2023.103892.

1. **01_Static_Diagnosis** reads the March 2022 archive, fits constrained unregularized NOTEARS with a 0.3 edge cutoff, estimates binary K2 conditional tables and computes eight posterior queries. The solver evaluates least squares from the six-variable Gram matrix. The original modern notebook is preserved under sources. Its centered, penalized alternative uses a different structure-learning specification. The portable notebook uses the original unregularized specification for the reference analysis.
2. **02_Direct_Early_Warning** runs the direct model families independently of any machine-score fit. It tests clock-only, history-only and current-state baselines and reproduces the two direct archived models on 120 test trajectories.
3. **03_Machine_to_Line** builds out-of-fold machine scores, reproduces all five archived models, scores the nested logistic ablations, evaluates three validation budgets, compares recall at equal realized false-sample rates, and performs training and validation omission sensitivity.

Install Python dependencies using `python -m pip install -r requirements.txt` and open the notebooks in Jupyter or VS Code. Run from this directory. Training uses seeds 1101–1108. Four reference validation runs select model-specific thresholds. Each of the three testing cohorts contains 40 complete runs. All run labels are set before scoring. Regenerating results writes the files in results/. Original reference metrics remain in metrics/.

## Results

- operating_points.csv and per_run.csv contain rates, counts, average precision and Brier scores for all cohorts. FP counts false-positive eligible minute samples. Pooled FP/24 h is 1440 × FP / eligible minutes.
- paired.csv uses 10,000 paired scenario-stratified bootstrap draws. equal_burden.csv gives the confirmation curve at 101 common pooled rates. paired_equal_burden.csv rebuilds both curves within each of 2,000 paired bootstrap draws. Their percentile intervals are pointwise and conditional on the fitted models. Test-sweep cutoffs are retrospective.
- sensitivity_by_fold.csv supplies results for eight omitted training runs and four omitted validation runs. sensitivity.csv provides underlying test-run counts. Clock-risk logistic and the gated 30-second age-band estimator are distinct baselines. The historical v2 age-only comparator uses three ages and three first-completion indicators.
- clock_audit.csv checks the current C delay flag at every archived minute. static_edges.csv and static_posteriors.csv document the separate static analysis.
- Source notebooks are retained for provenance. The numbered notebooks are portable entry points. hybrid_evaluation.py is the original script, unchanged. The article refers to the same held-out confirmation cohort throughout the added analyses. These retrospective comparisons do not provide a new external cohort.
