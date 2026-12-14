from nbkit import build
C = []
a = lambda k, t: C.append((k, t))
a("md", r"""
# 04 · Model architecture development and experiments

**Notebook 4 of 7.** We (1) define the *target architecture* for the MQ + BME280 device and justify each block, (2) use the **real breast breath-MS cohort** as the only available cancer data to screen model families and design choices under identical, leakage-free, patient-grouped validation, and (3) state which conclusions transfer to the MQ array (design principles) and which do not (any numbers).

## 1. Target architecture for the MQ array

```mermaid
flowchart LR
  A[7 × MQ raw ADC<br/>+ BME280 T/RH/P] --> B[Raw QC gates<br/>saturation · warm-up · gaps · phases]
  B --> C[ADC→Rs→r t = ln Rs0/Rs<br/>Savitzky–Golay denoise]
  C --> D[Transient features per sensor<br/>r_max · slope · area · t_peak · recovery · fingerprint]
  D --> E[Environmental compensation<br/>ridge on T, AH, P fitted on blank/reference sessions]
  E --> F[Drift correction<br/>causal reference-gas · optional component correction]
  F --> G[Impute → scale → in-fold selection]
  G --> H[Classifier family<br/>L2-logistic · ExtraTrees · HGB · SVM]
  H --> I[Calibrated probability<br/>+ abstain band + QC verdict]
  R[(Reference & blank sessions<br/>label-free)] -.-> E
  R -.-> F
  M[DriftMonitor<br/>EWMA · CUSUM · PSI] -.-> B
```

**Sensor fusion strategy.** Seven cross-sensitive MOS sensors carry a *pattern*; we fuse at the **feature level** (early fusion of per-sensor transient features plus the concentration-invariant fingerprint). Environment is **not** a free input: BME280 signals only enter as covariates for compensation and are dropped before the classifier, because notebook 01 showed that environment and time alone can reproduce a headline AUC through batch confounding.

**Why not deep learning?** The expected sample size is 10²–10³ participants and 7 sensors × ~20 features; a 1-D CNN/LSTM on 300-sample waveforms would have orders of magnitude more parameters than independent labels, with no evidence it beats physics-informed features at this scale. The feature-based design is also inspectable (SHAP) and runs in milliseconds. Revisit with ≥ 10³ participants.

**Model families** (all with `class_weight='balanced'` where available): L2-logistic, elastic-net logistic, RBF-SVM (Platt-calibrated), ExtraTrees, Random Forest, histogram-GBM, XGBoost, LightGBM, PLS-DA (the chemometrics standard).

## 2. Screening model families on the breast cohort
Identical folds for every family: **patient-level** repeated stratified 5-fold × 3, default (not tuned) hyper-parameters, preprocessing fitted inside each fold. This is a *screening* step (selection bias is possible when picking from it), so the final choice is re-made inside nested CV in notebook 05.
""")
a("code", r"""
import time
from scent_of_cancer.external.breast import load_breast
from scent_of_cancer.external.breast_training import make_breast_pipeline
from scent_of_cancer.validation import repeated_cv_oof, within_stratum_auc
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
B = load_breast(); X, y, g = B.X, B.y, B.patients.Patient_ID.values
late = (B.patients.date >= "2022-07-01").values
agebin = pd.cut(B.patients.Age, [0, 30, 40, 50, 60, 100]).astype(str).values
families = ["logreg", "logreg_enet", "svm_rbf", "extra_trees", "random_forest", "hgb", "xgb", "lgbm", "plsda"]
rows, oofs = [], {}
for fam in families:
    t0 = time.time()
    fp = lambda Xtr, ytr, Xte, tr: make_breast_pipeline(fam, {}, 0).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    o = repeated_cv_oof(fp, X, y, g, 5, 3, seed=0); oofs[fam] = o; m = o.mean(0)
    aucs = [roc_auc_score(y, r) for r in o]
    rows.append({"family": fam, "AUC mean": np.mean(aucs), "AUC sd(repeats)": np.std(aucs), "AUC early (Mar-Jun)": roc_auc_score(y[~late], m[~late]),
                 "AUC late (Jul-Nov)": roc_auc_score(y[late], m[late]), "age-stratified AUC": within_stratum_auc(y, m, agebin)[0],
                 "bal.acc@0.5": np.mean([balanced_accuracy_score(y, r >= .5) for r in o]), "seconds": time.time() - t0})
zoo = pd.DataFrame(rows).set_index("family").sort_values("AUC mean", ascending=False); display(zoo.round(3))
""")
a("code", r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
zoo[["AUC early (Mar-Jun)", "AUC late (Jul-Nov)", "AUC mean"]].plot.barh(ax=ax[0]); ax[0].axvline(0.5, color="k", ls="--"); ax[0].set(title="Patient-grouped CV AUC by acquisition regime", xlabel="ROC-AUC"); ax[0].set_xlim(0.4, 1.02)
zoo["AUC mean"].plot.barh(xerr=zoo["AUC sd(repeats)"], ax=ax[1], color="C2"); ax[1].set(title="Pooled AUC (mean ± sd of 3 CV repeats)", xlabel="ROC-AUC"); ax[1].set_xlim(0.7, 1)
savefig("04_breast_model_zoo"); plt.show()
""")
a("md", r"""
**Reading (from the table).**
* A top group — L2-logistic, PLS-DA, ExtraTrees (pooled AUC 0.915–0.922) — is statistically indistinguishable at n = 238 (the spread over CV repeats, ≈ 0.006–0.009, is *not* the sampling uncertainty, which is ≈ ±0.03). Elastic-net, RF and boosted trees are somewhat lower (0.87–0.90) and the RBF-SVM/HGB weakest. **No family is established as superior**; regularised linear and extremely-randomised-tree models are the sensible candidates for small n.
* The pooled AUC hides a large *regime effect*: for every family separability is ≈ 1.0 in the late (Jul–Nov 2022) patients, but only 0.5–0.69 in the early (Mar–Jun) patients — boosted trees are at chance there. This is a property of the data and is the central caveat of notebook 05.
* The age-stratified AUC (pairs compared only within the same age band) is essentially equal to the pooled AUC, so the spectra carry information beyond the age confounder.
""")
a("md", r"""
## 3. Design experiment: replicate-level vs patient-level training
Two breath replicates per patient. Option A (used so far) fits on the *median spectrum* of each patient; option B fits on all **replicate rows** and averages the replicate probabilities per test patient. B doubles the rows but not the independent information; the **grouping rule is the critical element**: all replicates of a patient must be in the same fold, otherwise replicates leak the identity of the patient (we also show what happens if that rule is violated).
""")
a("code", r"""
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
Rp = B.replicates.reset_index(drop=True); Xr, yr, gr = Rp[B.mz_cols], Rp["y"].values, Rp["Patient_ID"].values
def eval_rep(fam, leaky=False, seeds=3):
    res = []
    for sd in range(seeds):
        oof = pd.Series(0.0, index=Rp.index)
        sp = (StratifiedKFold(5, shuffle=True, random_state=sd).split(Xr, yr) if leaky else StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(Xr, yr, gr))
        for tr, te in sp:
            oof.iloc[te] = make_breast_pipeline(fam, {}, 0).fit(Xr.iloc[tr], yr[tr]).predict_proba(Xr.iloc[te])[:, 1]
        pat = oof.groupby(gr).mean(); lab = pd.Series(yr, index=Rp.index).groupby(gr).first()
        res.append(roc_auc_score(lab.loc[pat.index], pat))
    return np.mean(res), np.std(res)
rows = []
for fam in ("logreg", "extra_trees"):
    pm = zoo.loc[fam, "AUC mean"]
    rows.append({"family": fam, "patient-median rows (grouped)": pm, "replicate rows, grouped by patient": eval_rep(fam)[0], "replicate rows, WRONG: split by row (leaky)": eval_rep(fam, leaky=True)[0]})
rep_df = pd.DataFrame(rows).set_index("family"); display(rep_df.round(3))
""")
a("md", r"""
Splitting by *row* instead of by patient inflates performance because the twin replicate of a test spectrum sits in training. Replicate-level training (grouped) gives no gain over the median spectrum, so the **patient-median representation is kept** (simpler, one row per independent unit). Replicate agreement is instead used as a robustness test in notebook 06.

## 4. Preprocessing/representation ablation (same folds)
""")
a("code", r"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scent_of_cancer.external.breast import SpectralPreprocessor
variants = {"log1p(10x), prevalence>5% (default)": dict(), "no log transform (log_scale→tiny)": dict(log_scale=1e-6), "TIC-normalised": dict(tic_normalize=True), "all bins (prevalence>0)": dict(min_prevalence=0.0)}
rows = []
for name, kw in variants.items():
    def fp(Xtr, ytr, Xte, tr, kw=kw):
        m = Pipeline([("spec", SpectralPreprocessor(**kw)), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))])
        return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    o = repeated_cv_oof(fp, X, y, g, 5, 3, seed=0); mm = o.mean(0)
    rows.append({"variant": name, "AUC": np.mean([roc_auc_score(y, r) for r in o]), "AUC early": roc_auc_score(y[~late], mm[~late]), "AUC late": roc_auc_score(y[late], mm[late])})
display(pd.DataFrame(rows).set_index("variant").round(3))
""")
a("md", r"""
**Reading.** The log transform is the one choice that clearly matters (AUC 0.83 without vs 0.92 with); TIC normalisation and keeping all bins change AUC by ≤ 0.005 (within noise). The default is retained.

## 5. What transfers to the MQ array — and what does not

| Conclusion | Transfers to MQ? |
|---|---|
| Group by participant; all fitting in-fold; nested CV for model selection | **Yes** (protocol) |
| Per-recording baseline referencing; log-ratio response | **Yes** (design) |
| Report regime/batch-specific performance, not only pooled | **Yes** (essential) |
| Simple regularised models are as good as heavy ones at n ~ 10² | Likely, to be re-tested |
| Any AUC/accuracy number | **No** — different physics, analyte coverage and resolution |

Planned MQ ablations (run by `scripts/train_mq.py` once data exist): ± environment compensation, drift mode (`none`/`reference`/`component`), ± fingerprint features, ± kinetic features, per-sensor leave-one-out (to test whether all 7 sensors earn their place), and batch-held-out (leave-one-day/device-out) validation.

Next: `05_training_hpo_validation.ipynb`.
""")
build("04_model_architecture_experiments", C, timeout=2400)
