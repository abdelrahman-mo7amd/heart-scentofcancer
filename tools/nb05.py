from nbkit import build
C = []
a = lambda k, t: C.append((k, t))
a("md", r"""
# 05 · Training, hyper-parameter optimisation and validation

**Notebook 5 of 7.** Heavy computation lives in `scripts/train_breast.py` (so results are reproducible from the command line); this notebook loads its outputs and adds the scientific checks that decide how much to trust them.

## 1. Validation protocol (breast breath-MS; one row = one patient)

```
Outer loop: repeated stratified 5-fold × 3 (patients never shared between train/test)
 └─ Inner loop (training patients only): Optuna-TPE, 14 trials, 3-fold CV, objective = mean ROC-AUC
      search space = {model family ∈ {L2-logistic, RBF-SVM, ExtraTrees}} × family hyper-parameters × k-best selection
      decision threshold = maximiser of balanced accuracy on the inner out-of-fold scores
 └─ Refit best configuration on all outer-training patients → predict the outer test fold ONCE
Independent check: temporal hold-out — train on the earliest 70 % of patients, test once on the latest 30 %
Final model: same search on all 238 patients (30 % of the information is never "reserved"), saved to models/
```
Model family, hyper-parameters **and** threshold are all chosen without ever seeing the outer test fold, so the reported numbers are nearly unbiased estimates of the performance of *this recipe* on new patients drawn from the same distribution.
""")
a("code", r"""
from scent_of_cancer.external.breast import load_breast
from scent_of_cancer.validation import binary_metrics, cluster_bootstrap, within_stratum_auc, wilson_ci
from sklearn.metrics import roc_auc_score
B = load_breast(); y = B.y; P = B.patients; groups = P.Patient_ID.values
late = (P.date >= "2022-07-01").values
oof = pd.read_csv(METRICS_DIR / "breast_oof.csv"); per_rep = pd.read_csv(METRICS_DIR / "breast_nested_per_repeat.csv")
nm = load_json(METRICS_DIR / "breast_nested_metrics.json"); params = pd.read_csv(METRICS_DIR / "breast_nested_params.csv")
print(f"patients={len(y)}, malignant={y.sum()}; majority-class accuracy = {max(y.mean(), 1-y.mean()):.3f}")
tab = pd.DataFrame({"mean": nm["nested_mean"], "sd over 3 repeats": nm["nested_sd"]}); display(tab.round(3))
pt, lo_, hi_ = nm["auc_pooled_ci95"]; print(f"pooled-score ROC-AUC with patient-cluster bootstrap 95% CI: {pt:.3f} [{lo_:.3f}, {hi_:.3f}]")
""")
a("md", r"""
**What was chosen in each outer fold?** (inner-CV AUC is the optimiser's own, optimistic estimate; compare with the outer figures above.)
""")
a("code", r"""
display(params.groupby("family").agg(folds=("family", "size"), inner_auc_mean=("inner_auc", "mean")).round(3))
display(params.drop(columns=["repeat", "fold"]).round(4).head(15))
""")
a("md", r"""
## 2. The headline number depends strongly on the acquisition regime
Notebook 01 found a measurement-regime change mid-study. We therefore split the *same* out-of-fold predictions (each patient predicted by a model that never saw them) by period. Thresholded metrics use each fold's own inner-chosen threshold.
""")
a("code", r"""
def regime_metrics(mask, name):
    rows = []
    for r, g in oof.groupby("repeat"):
        g = g.sort_values("index"); idx = g["index"].values; m = mask[idx]
        yy, pp, thr = y[idx][m], g.proba.values[m], g.threshold.values[m]; pred = (pp >= thr).astype(int)
        tp = ((pred == 1) & (yy == 1)).sum(); tn = ((pred == 0) & (yy == 0)).sum(); fp = ((pred == 1) & (yy == 0)).sum(); fn = ((pred == 0) & (yy == 1)).sum()
        rows.append({"AUC": roc_auc_score(yy, pp), "accuracy": (tp + tn) / len(yy), "balanced acc.": (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2,
                     "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1)})
    d = pd.DataFrame(rows).mean(); d["n"] = int(mask.sum()); d["malignant"] = int(y[mask].sum()); d["majority acc."] = max(y[mask].mean(), 1 - y[mask].mean())
    return d.rename(name)
reg = pd.concat([regime_metrics(np.ones(len(y), bool), "ALL (pooled)"), regime_metrics(~late, "EARLY  Mar–Jun 2022"), regime_metrics(late, "LATE  Jul–Nov 2022")], axis=1).T
display(reg.round(3))
""")
a("md", r"""
**This is the most important result table of the breast experiment.**
* **Pooled** performance (accuracy ≈ 0.80, AUC ≈ 0.91) is an average of two regimes.
* **Early** patients (n = 107): AUC ≈ 0.60 and accuracy ≈ 0.55 — *below* the 0.65 majority-class accuracy. In this regime the pipeline provides no useful screening ability.
* **Late** patients (n = 131): AUC ≈ 1.00 and accuracy ≈ 0.997 under the *same* leakage-free protocol. Essentially the entire pooled signal comes from these patients.

Near-perfect separation of breast-lesion type from breath alone, appearing abruptly in July 2022, is itself a reason for suspicion (biological effect sizes this large are rare in breath studies).

We cannot determine from the data why. Candidate explanations: (i) an instrument/protocol change that exposed a real difference; (ii) a class-linked change in sampling procedure (e.g. different collection staff/site/device for malignant patients) — an artefact that would not generalise. A linear model trained on the early patients scores AUC ≈ 0.99 on the late ones (§4), so a consistent direction exists, which is compatible with (i) but does not exclude (ii); ExtraTrees does *not* transfer (§4). **Resolving this needs the original study's acquisition log or a prospective replication; until then the late-regime figures must not be quoted as expected real-world performance.**
""")
a("md", "## 3. Is it just age? Is it leakage? (two controls)")
a("code", r"""
# (a) age-stratified AUC of the nested OOF scores (pairs compared only within the same age band)
score = oof.groupby("index").proba.mean().sort_index().values
agebin = pd.cut(P.Age, [0, 30, 40, 50, 60, 100]).astype(str).values
au, pairs = within_stratum_auc(y, score, agebin)
_, lo, hi = cluster_bootstrap(lambda a_, b_, c_: within_stratum_auc(a_, b_, c_)[0], [y, score, agebin], np.arange(len(y)), 1000, 0)
print(f"age-stratified AUC of nested-CV scores: {au:.3f}  (95% CI {lo:.3f}-{hi:.3f}, {pairs} pairs)  vs  age alone: {roc_auc_score(y, P.Age):.3f}")
# (b) leakage canary on REAL data: permute labels, rerun the full CV recipe (fixed LR pipeline) -> AUC must collapse to 0.5
from scent_of_cancer.external.breast_training import make_breast_pipeline
from scent_of_cancer.validation import repeated_cv_oof, permutation_pvalue
rng = np.random.default_rng(0); null = []
fp = lambda Xtr, ytr, Xte, tr: make_breast_pipeline("logreg", {}, 0).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
for _ in range(80):
    yp = rng.permutation(y); null.append(roc_auc_score(yp, repeated_cv_oof(lambda Xtr, ytr, Xte, tr: fp(Xtr, ytr, Xte, tr), B.X, yp, groups, 5, 1, seed=int(rng.integers(1e6)))[0]))
obs = roc_auc_score(y, repeated_cv_oof(fp, B.X, y, groups, 5, 1, seed=0)[0])
print(f"permuted-label CV AUC: mean {np.mean(null):.3f} sd {np.std(null):.3f} max {np.max(null):.3f}  |  observed {obs:.3f}  |  permutation p = {permutation_pvalue(obs, null):.4f}")
fig, ax = plt.subplots(figsize=(6, 3)); ax.hist(null, bins=20, color="gray"); ax.axvline(obs, color="C3", lw=2, label="observed"); ax.set(xlabel="CV ROC-AUC", title="Label-permutation null (leakage canary)"); ax.legend()
savefig("05_breast_permutation_null"); plt.show()
""")
a("md", r"""
* **Age:** the spectral score keeps an age-stratified AUC (≈ 0.91) essentially equal to its pooled AUC, versus 0.81 for age alone — the spectra add information beyond age.
* **Leakage canary:** with labels shuffled, the full cross-validation recipe returns AUC ≈ 0.49 (sd ≈ 0.05, max 0.60 over 80 shuffles), so the pipeline itself does not manufacture signal; the observed AUC (0.93, single logistic configuration) lies outside the null, p ≤ 0.0123 (the resolution limit of 80 permutations). A leaking pipeline would show a null mean well above 0.5.

## 4. Independent and cross-regime tests
""")
a("code", r"""
th = load_json(METRICS_DIR / "breast_temporal_holdout.json")
m = th["metrics"]
print(f"TEMPORAL HOLD-OUT  train {th['train_dates'][0]}..{th['train_dates'][1]} (n={th['n_train']})  ->  test {th['test_dates'][0]}..{th['test_dates'][1]} (n={th['n_test']}, malignant={th['n_test_pos']})")
print(f"  selected: {th['model']['family']}  inner-CV AUC on training period only = {th['model']['inner_cv_auc']:.3f}")
print(f"  AUC {m['roc_auc']:.3f} (95% CI {th['auc_ci95'][1]:.3f}-{th['auc_ci95'][2]:.3f}); accuracy {m['accuracy']:.3f} (95% CI {th['acc_ci95'][1]:.3f}-{th['acc_ci95'][2]:.3f}) vs majority {m['majority_baseline_accuracy']:.3f}; sens {m['sensitivity']:.3f}, spec {m['specificity']:.3f}")
# cross-regime transfer with a fixed simple pipeline (no tuning on the target regime)
rows = []
for fam in ("logreg", "extra_trees"):
    mk = lambda: make_breast_pipeline(fam, {}, 0)
    e, l = ~late, late
    rows.append({"family": fam, "train EARLY → test LATE (AUC)": roc_auc_score(y[l], mk().fit(B.X[e], y[e]).predict_proba(B.X[l])[:, 1]),
                 "train LATE → test EARLY (AUC)": roc_auc_score(y[e], mk().fit(B.X[l], y[l]).predict_proba(B.X[e])[:, 1])})
display(pd.DataFrame(rows).set_index("family").round(3))
""")
a("md", r"""
* The **temporal hold-out is excellent (≈ 0.99 accuracy, n = 71) but sits entirely inside the high-separability regime** (test dates Aug–Nov 2022; training-period inner AUC was only ≈ 0.83). It confirms that a model trained earlier works later; it does **not** estimate performance in a "hard" regime.
* **Cross-regime transfer is asymmetric and model-dependent:** a *linear* model trained on the early patients scores AUC 0.99 on the late patients, but ExtraTrees trained the same way scores 0.51 (tree thresholds on absolute intensities do not survive the regime shift). Late → early reaches only ≈ 0.66–0.68 for both. So a model fitted in one acquisition regime may fail in another — a direct warning for our device: train across every condition (day, device, operator, humidity) you intend to deploy in, and report batch-held-out performance.

## 5. Does the 90 % accuracy target hold?

| Evaluation | Accuracy | Majority baseline | Verdict |
|---|---|---|---|
| Nested CV, pooled, all 238 patients | 0.797 | 0.676 | **target not met** |
| Nested CV, late regime only (n = 131) | 0.997 | 0.695 | exceeds 0.90, regime-specific, suspicious |
| Nested CV, early regime only (n = 107) | 0.551 | 0.654 | **below the majority baseline** |
| Temporal hold-out (n = 71) | ≈ 0.99 | 0.606 | exceeds 0.90, single regime, small n |

An honest summary is therefore *"high accuracy where the data are clean, not a robust 90 % overall"*. We do not tune thresholds on test data to reach 90 %.

## 6. S-OH: why there is no hyper-parameter search
Optimising hyper-parameters is pointless when there is no signal to optimise. A regularisation sweep under the batch-controlled protocol confirms the within-week AUC is flat at chance level:
""")
a("code", r"""
from scent_of_cancer.external import soh
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
S = soh.load_soh(); FS = soh.feature_sets(S); rows = []
for C_ in (1e-3, 1e-2, 1e-1, 1.0):
    r = soh.controlled_lowo_eval(FS["R: delta (Exp-Base)"], S.y_c34.values, S.week.values, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C_, max_iter=3000, class_weight="balanced")), n_boot=100)
    rows.append({"C (inverse L2 strength)": C_, "within-week AUC": r["within_week_auc"], "CI lo": r["ci_lo"], "CI hi": r["ci_hi"], "null mean": r["null_mean"], "perm p": r["perm_p"]})
display(pd.DataFrame(rows).round(3))
""")
a("md", r"""
No setting separates from the null. No S-OH model is saved: *a model that fails controlled validation is not an asset*, and shipping it would invite misuse.

## 7. The MQ model: what happens when someone runs the trainer today
`train_mq` uses the **same** `nested_cv` engine with an `MQClassifier` (environment → drift → classifier all inside the fold), participant-level grouping, a confounding audit and hard size guards. Without real data it refuses:
""")
a("code", r"""
from scent_of_cancer.mq.pipeline import load_session_table, InsufficientDataError
from scent_of_cancer.mq.hardware import HardwareConfig
from scent_of_cancer.mq.features import FeatureConfig
from scent_of_cancer.mq.qc import QCConfig
from scent_of_cancer.config import DATA_MQ
cfgmq = load_config("mq_array")
try:
    load_session_table(DATA_MQ / "raw", DATA_MQ / "sessions.csv", DATA_MQ / "participants.csv", HardwareConfig.from_yaml(), FeatureConfig.from_dict(cfgmq["features"]), QCConfig.from_dict(cfgmq["qc"]))
except InsufficientDataError as e:
    print("InsufficientDataError:", e)
""")
a("md", r"""
That refusal is a feature: **no MQ performance number can exist in this repository until real participants are measured.**

### Persist headline numbers for the README
""")
a("code", r"""
summary = {"breast": {"nested_cv": nm["nested_mean"], "nested_sd": nm["nested_sd"], "auc_ci95": nm["auc_pooled_ci95"], "by_regime": reg.round(4).to_dict("index"),
                      "age_stratified_auc": [au, lo, hi], "permutation_null": {"mean": float(np.mean(null)), "sd": float(np.std(null)), "p": permutation_pvalue(obs, null)},
                      "temporal_holdout": {"n_test": th["n_test"], "accuracy": m["accuracy"], "auc": m["roc_auc"], "auc_ci95": th["auc_ci95"][1:], "acc_ci95": th["acc_ci95"][1:],
                                           "sensitivity": m["sensitivity"], "specificity": m["specificity"], "majority": m["majority_baseline_accuracy"]}},
           "mq": "NO REAL DATA - no performance reported"}
save_json(summary, METRICS_DIR / "headline_results.json"); print("saved headline_results.json")
""")
build("05_training_hpo_validation", C, timeout=1200)
