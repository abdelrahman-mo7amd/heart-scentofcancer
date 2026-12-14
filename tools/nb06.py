from nbkit import build
C = []
a = lambda k, t: C.append((k, t))
a("md", r"""
# 06 · Explainability, performance evaluation and robustness

**Notebook 6 of 7.** Four questions about the breast breath-MS model (external data, *not* the MQ array):

1. How well does it discriminate, how calibrated is it, and where does it fail?
2. **What** does it use (SHAP) and are those explanations stable?
3. Does it survive realistic measurement perturbations (gain noise, additive noise, m/z calibration shift, missing bins, single replicate)?
4. As an *audit tool*: what does a naive S-OH model really rely on?

> **Interpretation guardrail.** Features here are **m/z bins** of a mass spectrum, not identified compounds. SHAP explains *the model's behaviour*, not biology; an important bin is a hypothesis for the original investigators, not a validated biomarker.
""")
a("md", "## 1. Performance (out-of-fold, from notebook 05 / `train_breast.py`)")
a("code", r"""
from scent_of_cancer.external.breast import load_breast
from scent_of_cancer.plotting import roc_pr_panel, confusion_panel, calibration_panel
from sklearn.metrics import roc_auc_score
B = load_breast(); y = B.y; P = B.patients
late = (P.date >= "2022-07-01").values
oof = pd.read_csv(METRICS_DIR / "breast_oof.csv")
score = oof.groupby("index").proba.mean().sort_index().values
roc_pr_panel(y, score, "(nested CV, pooled)", "06_breast_roc_pr_pooled"); plt.show()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
from sklearn.metrics import roc_curve
for nm_, m_ in (("early Mar–Jun", ~late), ("late Jul–Nov", late)):
    f, t, _ = roc_curve(y[m_], score[m_]); ax[0].plot(f, t, label=f"{nm_} (AUC {roc_auc_score(y[m_], score[m_]):.2f})")
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set(title="ROC by acquisition regime", xlabel="1-specificity", ylabel="sensitivity"); ax[0].legend()
for nm_, m_ in (("early", ~late), ("late", late)):
    ax[1].hist(score[m_ & (y == 0)], bins=15, alpha=.5, label=f"{nm_} benign"); ax[1].hist(score[m_ & (y == 1)], bins=15, alpha=.5, label=f"{nm_} malignant")
ax[1].set(title="Score distributions", xlabel="mean OOF probability"); ax[1].legend(fontsize=7); savefig("06_breast_roc_by_regime"); plt.show()
""")
a("code", r"""
g0 = oof[oof.repeat == 0].sort_values("index"); pred0 = (g0.proba.values >= g0.threshold.values).astype(int)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
from sklearn.metrics import ConfusionMatrixDisplay
ConfusionMatrixDisplay.from_predictions(y, pred0, display_labels=["benign", "malignant"], ax=ax[0], colorbar=False, cmap="Blues"); ax[0].set_title("pooled, repeat 0 (inner thresholds)")
ConfusionMatrixDisplay.from_predictions(y[~late], pred0[~late], display_labels=["benign", "malignant"], ax=ax[1], colorbar=False, cmap="Oranges"); ax[1].set_title("early regime")
ConfusionMatrixDisplay.from_predictions(y[late], pred0[late], display_labels=["benign", "malignant"], ax=ax[2], colorbar=False, cmap="Greens"); ax[2].set_title("late regime")
savefig("06_breast_confusions"); plt.show()
calibration_panel(y, score, "(pooled nested CV)", "06_breast_calibration"); plt.show()
from scent_of_cancer.validation import expected_calibration_error
print("pooled ECE: %.3f; Brier: %.3f" % (expected_calibration_error(y, score), np.mean((score - y) ** 2)))
""")
a("md", r"""
The model is a **ranker**: its raw scores are not calibrated probabilities (ExtraTrees scores are compressed toward the centre), so any deployed use must recalibrate on data from the target setting. In the early regime the score distributions of the two classes overlap almost completely.

## 2. Explainability with SHAP
For the saved final model (ExtraTrees on log-transformed, prevalence-filtered m/z bins) we use exact **TreeSHAP**: $\phi_j(x)$ is the Shapley value of bin *j*, $f(x)=\phi_0+\sum_j\phi_j(x)$, for the malignant-class output. SHAP is computed on all 238 patients with the final (all-data) model, so it describes *what the model uses*, not out-of-sample performance.
""")
a("code", r"""
import joblib, shap
from scent_of_cancer.external.breast import group_mz_bins, mz_value
bundle = joblib.load(MODELS_DIR / "breast_ms_benign_vs_malignant" / "model.joblib"); model = bundle["model"]
spec = model.named_steps["spec"]; clf = model.steps[-1][1]
Xt = np.asarray(model[:-1].transform(B.X)); names = list(spec.get_feature_names_out(B.mz_cols))
print("final model:", type(clf).__name__, "| features after filtering:", Xt.shape[1])
sv = shap.TreeExplainer(clf).shap_values(Xt)
sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
imp = np.abs(sv).mean(0)
top = pd.DataFrame({"m/z bin": names, "mean|SHAP|": imp}).sort_values("mean|SHAP|", ascending=False).head(15).reset_index(drop=True); display(top.round(4))
plt.figure(figsize=(8, 5)); shap.summary_plot(sv, Xt, feature_names=names, max_display=15, show=False); plt.title("SHAP summary (malignant class)"); savefig("06_breast_shap_beeswarm"); plt.show()
""")
a("code", r"""
win = group_mz_bins(names, imp, top=40, gap=0.45).head(12); display(win.round(4))
by_reg = pd.DataFrame({"mean|SHAP| early": np.abs(sv[~late]).mean(0), "mean|SHAP| late": np.abs(sv[late]).mean(0)}, index=names)
print(f"mean total |SHAP| per patient: early {np.abs(sv[~late]).sum(1).mean():.3f} vs late {np.abs(sv[late]).sum(1).mean():.3f}  (similar attribution mass in both regimes)")
# confounder check: does the model's total attribution simply track age?
from scipy.stats import spearmanr
print("Spearman(model log-odds proxy sum SHAP, age) = %.2f ; Spearman(sum SHAP, malignant) = %.2f" % (spearmanr(sv.sum(1), P.Age)[0], spearmanr(sv.sum(1), y)[0]))
fig, ax = plt.subplots(figsize=(10, 3)); mzv = np.array([mz_value(n) for n in names]); ax.stem(mzv, imp, markerfmt=" ", basefmt=" "); ax.set(xlabel="m/z", ylabel="mean |SHAP|", title="Where in the spectrum the model looks"); savefig("06_breast_shap_spectrum"); plt.show()
""")
a("md", r"""
### 2.1 Are the explanations stable?
An explanation that changes with a different random draw of patients is not trustworthy. We refit the final configuration on 15 bootstrap resamples of patients and compare **impurity importances** between refits (Spearman rank correlation, top-20 Jaccard overlap), and against the full-data SHAP ranking.
""")
a("code", r"""
from sklearn.base import clone
rng = np.random.default_rng(0); imps = []
for b in range(15):
    idx = rng.choice(len(y), len(y), replace=True)
    m = clone(model).fit(B.X.iloc[idx], y[idx]); sp = m.named_steps["spec"]
    full = pd.Series(m.steps[-1][1].feature_importances_, index=sp.get_feature_names_out(B.mz_cols)).reindex(B.mz_cols).fillna(0.0)
    imps.append(full.values)
imps = np.array(imps); top20 = [set(np.argsort(-r)[:20]) for r in imps]
rho = [spearmanr(imps[i], imps[j])[0] for i in range(15) for j in range(i + 1, 15)]
jac = [len(top20[i] & top20[j]) / len(top20[i] | top20[j]) for i in range(15) for j in range(i + 1, 15)]
shap_full = pd.Series(imp, index=names).reindex(B.mz_cols).fillna(0.0).values
print(f"bootstrap-pair Spearman of importances: median {np.median(rho):.2f}; top-20 Jaccard: median {np.median(jac):.2f}")
print(f"Spearman(mean bootstrap importance, full-data SHAP): {spearmanr(imps.mean(0), shap_full)[0]:.2f}")
""")
a("md", r"""
The whole-spectrum rank correlation is very high (≈ 0.99, inflated because ~⅔ of bins have near-zero importance), but the *specific* top-20 bins agree only moderately between bootstrap refits (Jaccard ≈ 0.5): neighbouring and correlated bins substitute for each other. **Treat the named bins as candidate m/z regions, not as a stable biomarker list.** The SHAP total correlates with age at ρ ≈ 0.4 (and with the label at ρ ≈ 0.8), i.e. the model score partly co-varies with age, as expected given the age–label association; the age-stratified AUC in notebook 05 shows information remains beyond age.

## 3. Robustness to measurement perturbations
Models are refit on training folds (final hyper-parameters), then evaluated on **perturbed held-out spectra** (5-fold, one repeat; AUC of pooled out-of-fold scores). Two families are compared: the saved ExtraTrees configuration and an L2-logistic reference. We report pooled AUC and late-regime AUC (the early regime has no signal to degrade).

| perturbation | models |
|---|---|
| per-spectrum **gain** $x\to x\,e^{\varepsilon}$, $\varepsilon\sim\mathcal N(0,\sigma^2)$ | detector gain / breath volume |
| **additive noise** $x\to\max(0,x+\mathcal N(0,(k\,s_j)^2))$, $s_j$ = training SD of bin *j* | electronic noise |
| **m/z shift** by *s* bins (0.2 amu each) | mass-axis calibration drift |
| **bin dropout** with prob. *p* | missing/failed bins |
| **single replicate** instead of the patient median | fewer measurements |
""")
a("code", r"""
from sklearn.model_selection import StratifiedKFold
from scent_of_cancer.external.breast_training import make_breast_pipeline
meta = load_json(MODELS_DIR / "breast_ms_benign_vs_malignant" / "metadata.json")["selected"]
cfgs = {"ExtraTrees (saved config)": (meta["family"], meta["params"]), "L2-logistic": ("logreg", {"C": 0.01})}
Xv = B.X.values; rep = B.replicates.set_index("Patient_ID"); rng = np.random.default_rng(0)
def perturb(X, kind, lvl, sd):
    X = X.copy()
    if kind == "gain": X = X * np.exp(rng.normal(0, lvl, (len(X), 1)))
    elif kind == "additive": X = np.maximum(0, X + rng.normal(0, 1, X.shape) * lvl * sd)
    elif kind == "mz_shift": X = np.roll(X, int(lvl), axis=1)
    elif kind == "dropout": X = X * (rng.random(X.shape) > lvl)
    return X
levels = {"gain": [0, .1, .2, .4, .8], "additive": [0, .1, .25, .5, 1.0], "mz_shift": [0, 1, 2, 3], "dropout": [0, .1, .3, .5]}
rows = []
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xv, y))
for cname, (fam, prm) in cfgs.items():
    models = [make_breast_pipeline(fam, prm, 0).fit(B.X.iloc[tr], y[tr]) for tr, _ in folds]
    sds = [Xv[tr].std(0) for tr, _ in folds]
    for kind, lv in levels.items():
        for l in lv:
            sc = np.zeros(len(y))
            for (tr, te), m, sd in zip(folds, models, sds):
                sc[te] = m.predict_proba(pd.DataFrame(perturb(Xv[te], kind, l, sd), columns=B.mz_cols))[:, 1]
            rows.append({"model": cname, "perturbation": kind, "level": l, "AUC pooled": roc_auc_score(y, sc), "AUC late": roc_auc_score(y[late], sc[late])})
    # single replicate (replicate 1 / 2) instead of median spectrum
    for r_ in (1, 2):
        R_ = rep[rep.Replicate == r_].loc[P.Patient_ID][B.mz_cols].values; sc = np.zeros(len(y))
        for (tr, te), m in zip(folds, models): sc[te] = m.predict_proba(pd.DataFrame(R_[te], columns=B.mz_cols))[:, 1]
        rows.append({"model": cname, "perturbation": "single replicate", "level": r_, "AUC pooled": roc_auc_score(y, sc), "AUC late": roc_auc_score(y[late], sc[late])})
rob = pd.DataFrame(rows); display(rob.pivot_table(index=["perturbation", "level"], columns="model", values=["AUC pooled", "AUC late"]).round(3))
""")
a("code", r"""
fig, ax = plt.subplots(1, 4, figsize=(17, 3.6), sharey=True)
for a_, kind in zip(ax, levels):
    for cname in cfgs:
        d = rob[(rob.perturbation == kind) & (rob.model == cname)]; a_.plot(d.level, d["AUC pooled"], "o-", label=cname)
    a_.set(title=kind, xlabel="level"); a_.axhline(0.5, color="k", ls=":")
ax[0].set_ylabel("pooled OOF AUC"); ax[0].legend(fontsize=7); savefig("06_breast_robustness"); plt.show()
""")
a("md", r"""
**Reading.**
* **m/z-axis shift is catastrophic:** shifting the spectrum by just **one bin (0.2 amu) drops AUC from 0.91 to ≈ 0.49 (chance)** for both models, because every learned feature is tied to an exact mass bin. Mass-axis calibration therefore has to be a hard QC gate for any mass-spectral deployment.
* **Gain and additive noise degrade gracefully:** a gain error with σ = 0.4 (±40 %) costs ≈ 0.02–0.03 pooled AUC; additive noise at 0.5 training-SD costs ≈ 0.04; at 1 SD pooled AUC falls to ≈ 0.79–0.82 (late regime ≈ 0.95).
* **Missing bins:** ExtraTrees is more tolerant (0.86 pooled at 50 % dropout) than logistic regression (0.79).
* **Single replicate** is as good as the median spectrum (≈ 0.90–0.91), so the signal is reproducible between replicates of the same patient.
* For our MQ device the analogous failure modes are *gain/sensitivity drift* (reference-gas correction), *humidity shifts* (compensation) and *baseline offset* (per-session baseline referencing); each has a unit test, and the same robustness protocol must be re-run on real MQ features once they exist.

## 4. XAI as an audit of the S-OH "shortcut" model
Group-permutation importance for a model trained on **all** S-OH sensor-side features with naive stratified CV: we permute each *group* of columns on held-out folds and record the AUC drop. A model that truly reads breath should depend on gas-response columns; one riding on batch/drift depends on baselines and environment.
""")
a("code", r"""
from scent_of_cancer.external import soh
from sklearn.ensemble import HistGradientBoostingClassifier
S = soh.load_soh(); ys = S.y_c34.values
groups_ = {
  "R clean-air baseline (Base_Mean)": [f"{r}_Base_Mean" for r in soh.R_CHANNELS],
  "R exposure/recovery levels (Exp, Rec, Mean, Min, Max)": [f"{r}_{s}" for r in soh.R_CHANNELS for s in ("Exp_Mean", "Rec_Mean", "Mean", "Min", "Max")],
  "R response (Delta_Exp_Base) and Std": [f"{r}_{s}" for r in soh.R_CHANNELS for s in ("Delta_Exp_Base", "Std")],
  "BME280 T/RH/P": [f"{v}_{s}" for v in soh.BME_VARS for s in soh.SUMMARY_SUFFIXES],
  "aux gas modules": [f"{v}_{s}" for v in soh.AUX_VARS for s in soh.SUMMARY_SUFFIXES]}
allc = sorted({c for v in groups_.values() for c in v}); Xs = S[allc]
rng = np.random.default_rng(0); drops = {k: [] for k in groups_}; base_auc = []
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xs, ys):
    m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, max_depth=3, random_state=0, class_weight="balanced").fit(Xs.iloc[tr], ys[tr])
    a0 = roc_auc_score(ys[te], m.predict_proba(Xs.iloc[te])[:, 1]); base_auc.append(a0)
    for k, cols in groups_.items():
        d = []
        for _ in range(5):
            Xp = Xs.iloc[te].copy(); Xp[cols] = Xp[cols].values[rng.permutation(len(te))]
            d.append(a0 - roc_auc_score(ys[te], m.predict_proba(Xp)[:, 1]))
        drops[k].append(np.mean(d))
aud = pd.Series({k: np.mean(v) for k, v in drops.items()}).sort_values()
print(f"naive S-OH model AUC (5-fold): {np.mean(base_auc):.3f}")
print(aud.round(4).to_string())
ax = aud.plot.barh(figsize=(8, 3.2)); ax.set(xlabel="AUC drop when the column group is permuted", title="What the naive S-OH model relies on"); savefig("06_soh_group_permutation"); plt.show()
""")
a("md", r"""
**Reading.** The naive S-OH model (AUC ≈ 0.86) loses ≈ 0.10 AUC when the **BME280 environment** columns are shuffled and ≈ 0.11 when the **absolute exposure/recovery levels** are shuffled — the two column groups that carry session environment and slow drift. Shuffling the gas-**response** columns (Δ and Std), the clean-air baselines (redundant with the levels) or the auxiliary modules changes AUC by ≈ 0. (Correlated groups can mask each other, so this is suggestive rather than proof.) Together with notebook 01 — time-only and BME280-only models match it, and within-week AUC ≈ 0.5 — it shows the model is **not demonstrably reading lung-cancer breath chemistry**; it reads where and when the recording happened.

## 5. Limitations of this notebook
* Explanations and robustness are for an **external** mass-spectrometry model, not for MQ sensors.
* SHAP/importances are descriptive; no causal or chemical-identity claims.
* Perturbations are synthetic stress tests and do not replace prospective, multi-site validation.

Next: `07_inference_deployment.ipynb`.
""")
build("06_explainability_evaluation_robustness", C, timeout=1500)
