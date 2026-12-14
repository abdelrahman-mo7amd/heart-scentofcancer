from nbkit import build
C = []
a = lambda k, t: C.append((k, t))

a("md", r"""
# 01 · Dataset exploration and scientific audit

**Project:** Scent of Cancer · **Notebook 1 of 7** · Track: *external datasets* (nothing here is an MQ-array measurement)

## Why an audit comes first
A breath-analysis classifier is only as credible as the weakest assumption in its data. Before any model is fitted we therefore answer four questions for every supplied dataset:

1. **What was measured, on which platform?** (MOS e-nose, GC-MS, mass spectrometry …)
2. **What exactly is the label, and what is the unit of independence?** (patient, replicate, recording)
3. **What else varies with the label?** (age, sex, recording week, site, environment — *confounders and shortcuts*)
4. **Which claims are therefore *not* supportable?**

### Hardware boundary (non-negotiable)
Our device is **MQ-2, MQ-3, MQ-5, MQ-7, MQ-8, MQ-9, MQ-135 + BME280**. None of the supplied public datasets was recorded with it. The S-OH channels `enose_R1 … R17` belong to a *different* 17-channel MOS e-nose and are **never** renamed or mapped to MQ sensors. GC-MS / mass-spectrometry tables are different analytical modalities again. External data are therefore used to (i) learn *methodology* and *failure modes*, and (ii) test pipeline ideas — never to claim MQ-array performance.
""")
a("md", "## 1. Inventory and provenance\nEvery prepared table has a recorded SHA-256 (`data/external/CHECKSUMS.sha256`). We verify them so any later change to the data is detected.")
a("code", r"""
import hashlib
man = pd.read_csv(DATA_EXTERNAL / "prepared_dataset_manifest.csv")
display(man[["file", "rows", "columns", "modality", "label_definition"]])
bad = []
for line in open(DATA_EXTERNAL / "CHECKSUMS.sha256"):
    digest, fname = line.split()
    if hashlib.sha256(open(DATA_EXTERNAL / fname, "rb").read()).hexdigest() != digest:
        bad.append(fname)
print("checksum mismatches:", bad or "none")
""")
a("md", r"""
## 2. S-OH: 17-channel MOS e-nose (lung cancer C34 vs everything else)

Each row is one patient (1,234 patients, 9 diagnosis groups). Features are *summaries* of a ~920 s recording (clean-air baseline → gas exposure → recovery): `Mean, Std, Min, Max, Base_Mean, Exp_Mean, Rec_Mean, Delta_Exp_Base` for every channel. `enose_temperature_*`/`enose_humidity_*` are constant placeholders (10000 / 44) and are **excluded**.
""")
a("code", r"""
from scent_of_cancer.external import soh
S = soh.load_soh()
cnt = S.Diagnosis_Code.value_counts()
display(pd.DataFrame({"n": cnt, "description": S.groupby("Diagnosis_Code").Diagnosis_Description.first()}))
prev = S.y_c34.mean()
print(f"C34 prevalence = {prev:.3f}  ->  majority-class ('always say not-C34') accuracy = {1-prev:.3f}")
""")
a("md", r"""
> **Reading guide.** With 8.1 % prevalence, a model that never detects cancer is already 91.9 % accurate. *Accuracy is therefore uninformative here*; we report ROC-AUC, balanced accuracy and — crucially — batch-controlled metrics.

### 2.1 Is the diagnosis confounded with *when/where* the data were recorded?
The sensors drift. If one class was mostly recorded in a different week than the others, drift alone can masquerade as a diagnosis signal.
""")
a("code", r"""
ct = soh.confound_table(S)
display(ct.T)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
tab = pd.crosstab(S.week, S.Diagnosis_Code)
sns.heatmap(tab, annot=True, fmt="d", cmap="mako_r", cbar=False, ax=ax[0]); ax[0].set(title="Patients per recording week × diagnosis")
ax[1].bar(ct.index, ct.c34_fraction, color=np.where(ct.has_both_classes, "tab:blue", "tab:red"))
ax[1].set(xlabel="week", ylabel="fraction C34", title="C34 fraction per week (red = single-class week)")
savefig("01_soh_week_confound"); plt.show()
print("Weeks containing BOTH classes (the only ones that can give controlled evidence):", list(ct.index[ct.has_both_classes]))
""")
a("md", r"""
Week 11 contains **only** C34 patients, week 10 is 34 % C34, and most other weeks have almost none. Recording time is thus strongly entangled with the label. Demographics are also unbalanced:
""")
a("code", r"""
g = S.groupby("Diagnosis_Code").agg(age=("Age_metadata", "mean"), age_sd=("Age_metadata", "std"), pct_male=("male", "mean"), n=("y_c34", "size")).round(2)
display(g)
sites = pd.crosstab(S.Metadata_Site, S.Diagnosis_Code); display(sites)
""")
a("md", r"""
### 2.2 Shortcut audit — how much of the "performance" needs no breath at all?
We train an identical gradient-boosted model on feature sets that contain **no breath information** (recording time, week/site, age+sex, BME280 environment) and compare to the e-nose channels, using the naive validation most pipelines would use (stratified 5-fold).
""")
a("code", r"""
from sklearn.ensemble import HistGradientBoostingClassifier
from scent_of_cancer.validation import shortcut_audit
FS = soh.feature_sets(S)
mk = lambda: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, max_depth=3, random_state=0, class_weight="balanced")
naive = shortcut_audit(FS, S.y_c34.values, mk).set_index("feature_set")
display(naive.round(3))
""")
a("md", r"""
### 2.3 The batch-controlled alternative: within-week AUC

Let $\mathcal P_w,\mathcal N_w$ be the C34 and non-C34 patients of week $w$. Define

$$\mathrm{AUC}_{\text{within}}=\frac{\sum_w \sum_{i\in\mathcal P_w}\sum_{j\in\mathcal N_w}\big[\mathbb 1(s_i>s_j)+\tfrac12\mathbb 1(s_i=s_j)\big]}{\sum_w |\mathcal P_w|\,|\mathcal N_w|}.$$

Only patients recorded in the **same week** are compared, so any score that depends only on the week (drift, season, operator) gets exactly 0.5. Models are trained by **leave-one-week-out**, so the held-out week is genuinely unseen. Significance is assessed against a null obtained by permuting labels *within* weeks.
""")
a("code", r"""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))
y, wk = S.y_c34.values, S.week.values
rows = []
for name, X in FS.items():
    if name in ("recording time only", "week + site only"):
        continue                       # by construction 0.5 under within-week comparison (leave-week-out also removes them)
    for mname, mf in (("LR", LR), ("HGB", mk)):
        r = soh.controlled_lowo_eval(X, y, wk, mf, n_boot=200)
        rows.append({"features": name, "model": mname, **{k: r[k] for k in ("within_week_auc", "ci_lo", "ci_hi", "null_mean", "null_sd", "perm_p")}})
ctrl = pd.DataFrame(rows)
display(ctrl.round(3))
""")
a("code", r"""
best_ctrl = ctrl.sort_values("within_week_auc", ascending=False).groupby("features").head(1).set_index("features")
cmp = naive[["roc_auc"]].rename(columns={"roc_auc": "naive 5-fold AUC"}).join(best_ctrl[["within_week_auc"]].rename(columns={"within_week_auc": "within-week LOWO AUC"}))
cmp.loc["recording time only", "within-week LOWO AUC"] = 0.5; cmp.loc["week + site only", "within-week LOWO AUC"] = 0.5
cmp = cmp.sort_values("naive 5-fold AUC")
ax = cmp.plot.barh(figsize=(9, 5)); ax.axvline(0.5, color="k", ls="--", lw=1); ax.set(xlabel="ROC-AUC", title="S-OH C34: naive vs batch-controlled evaluation"); ax.legend(loc="lower right")
savefig("01_soh_naive_vs_controlled"); plt.show()
save_json({"naive": naive.reset_index().to_dict("records"), "controlled": ctrl.to_dict("records")}, METRICS_DIR / "soh_audit.json")
""")
a("md", r"""
### 2.4 Conclusions for S-OH (from the numbers above)
* Naive validation produces impressive-looking figures (high accuracy because of prevalence; AUC ≈ 0.85–0.9) — but **recording time alone, or BME280 environment alone, match or beat the e-nose channels**. Those numbers are not evidence of breath chemistry.
* Under batch-controlled evaluation (14 feature-set × model comparisons) **only age + sex remain clearly above chance** (within-week AUC ≈ 0.82–0.83). The gas-*response* features (`delta`, `fractional`) sit at or *below* 0.5. The largest remaining e-nose-side values (≈ 0.57–0.60: clean-air baselines, BME280 environment, all-summary sets) are weak, mostly built from **pre-breath baseline or environment** columns rather than from the response to breath, and do not survive a Bonferroni correction over the 14 tests (α ≈ 0.004). We read them as residual session/environment effects, not as lung-cancer chemistry.
* **Consequence:** we do **not** claim, train or ship a "lung-cancer e-nose" model from S-OH. The dataset remains valuable as a *real drift dataset* (notebook 03) and as a cautionary template for our own data-collection design (interleave classes within every session/day, record reference exposures, log environment).

*Caveat:* patient-level summaries cannot rule out signal in the raw time series, and the within-week design has limited power (≈4 k comparable pairs, dominated by weeks 7, 9, 10).
""")
a("md", r"""
## 3. Breast-cancer breath mass spectra (benign vs malignant)

238 patients × 2 breath replicates, 1,500 m/z bins (20–319.8 in 0.2 steps). Label: **benign vs malignant breast lesion** — not healthy-vs-cancer. Replicates of one patient are **never independent**: we use one row per patient (median of replicates) for model fitting, and any replicate-level analysis is grouped by `Patient_ID`.
""")
a("code", r"""
from scent_of_cancer.external.breast import load_breast
B = load_breast(); P = B.patients; y_b = B.y
print(f"patients={len(P)}  malignant={y_b.sum()} ({y_b.mean():.1%})  replicates={len(B.replicates)}  m/z bins={len(B.mz_cols)}")
print("replicates per patient:", B.replicates.groupby('Patient_ID').size().unique())
Xv = P[B.mz_cols].values
print(f"fraction of zero entries: {(Xv==0).mean():.3f};  bins non-zero in >5% of patients: {((Xv>0).mean(0)>0.05).sum()}")
from sklearn.metrics import roc_auc_score
print("single-variable AUC  age: %.3f   BMI: %.3f   test date: %.3f" % (roc_auc_score(y_b, P.Age), roc_auc_score(y_b, P.BMI), roc_auc_score(y_b, P.date.astype('int64'))))
display(P.groupby("Diagnosis")[["Age", "BMI"]].agg(["mean", "std"]).round(1))
""")
a("md", r"""
Malignant patients are ~12 years older, so **age is a confounder** (age alone: AUC ≈ 0.81). Any spectral model must therefore be shown to beat age (notebook 05: age-stratified AUC).

### 3.1 Acquisition-period heterogeneity (a finding of this audit)
Acquisition QC fields reveal that the spectra change character during the study. We look at the number of populated bins per month and class-prevalence over time.
""")
a("code", r"""
R = B.replicates.copy(); R["month"] = pd.to_datetime(R.Test_Date.astype(str)).dt.to_period("M").astype(str)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
sns.boxplot(data=R, x="month", y="NonZero_Bins", hue="Diagnosis", ax=ax[0]); ax[0].set(title="Populated m/z bins per replicate"); ax[0].tick_params(axis="x", rotation=45)
mt = P.assign(month=P.date.dt.to_period("M").astype(str)).groupby("month").y.agg(["size", "mean"])
ax[1].bar(mt.index, mt["size"], color="lightgray"); ax2 = ax[1].twinx(); ax2.plot(mt.index, mt["mean"], "o-", color="C3"); ax2.set_ylim(0, 1)
ax[1].set(title="Patients per month (bars) and malignant fraction (line)"); ax[1].tick_params(axis="x", rotation=45)
savefig("01_breast_period"); plt.show()
""")
a("md", r"""
The populated-bin count drops sharply from August 2022, i.e. the **measurement regime changed** during data collection. Notebook 05 shows that class separability differs enormously between regimes (weak before July 2022, near-perfect afterwards). This is reported as a limitation, not smoothed over: pooled metrics average two very different regimes.

## 4. The remaining tables (non-cancer / not patient matrices)
""")
a("code", r"""
cb = pd.read_csv(DATA_EXTERNAL / "clinical_breathomics_obstructive_disease.csv")
ibd = pd.read_csv(DATA_EXTERNAL / "ibd_hc_breath_vocs_sheet_1.csv")
dss1 = pd.read_csv(DATA_EXTERNAL / "dss_een_hc_breath_vocs_sheet_1.csv"); dss2 = pd.read_csv(DATA_EXTERNAL / "dss_een_hc_breath_vocs_sheet_2.csv")
voc = [c for c in cb.columns if " | " in c]
audit = pd.DataFrame([
    {"table": "clinical breathomics (GC-MS)", "rows": len(cb), "features": len(voc), "classes": cb.dataset_disease.value_counts().to_dict(), "missing_frac": round(cb[voc].isna().mean().mean(), 3), "cancer?": "no (asthma/bronchiectasis/COPD)"},
    {"table": "IBD vs HC VOCs", "rows": len(ibd), "features": ibd.shape[1] - 2, "classes": ibd.group.value_counts().to_dict(), "missing_frac": round(ibd.isna().mean().mean(), 3), "cancer?": "no (IBD)"},
    {"table": "DSS/EEN/HC sheet 1", "rows": len(dss1), "features": dss1.shape[1] - 2, "classes": dss1.group.value_counts().to_dict(), "missing_frac": round(dss1.isna().mean().mean(), 3), "cancer?": "no"},
    {"table": "DSS/EEN/HC sheet 2", "rows": len(dss2), "features": dss2.shape[1] - 2, "classes": dss2.group.value_counts().to_dict(), "missing_frac": round(dss2.isna().mean().mean(), 3), "cancer?": "no"},
])
display(audit)
print(open(DATA_EXTERNAL / "gastric_cancer_supplementary_document_extracted.txt", encoding="utf-8").read()[:600], "...")
""")
a("md", r"""
* **Clinical breathomics:** 28.5 % structurally missing cells because each disease cohort had a different compound panel — blanks mean "not in panel", never "zero". No healthy controls, no cancer.
* **IBD/DSS-EEN-HC:** concentration tables of other diseases; sample/group definitions must be confirmed with the source publication before any supervised use. Sheets 1 and 2 of DSS-EEN-HC may be related samples → never pool or split them naively.
* **Gastric cancer supplement:** a *document* (summary tables of 26 cancer / 17 control patients measured by PTR-TOF-MS), **not** a patient-level matrix. It can motivate candidate biomarkers (e.g. propanal, isoprene) but cannot train a model.

## 5. Dataset → usage decision

| Dataset | Platform | Cancer label | Used for | MQ-transferable? |
|---|---|---|---|---|
| S-OH | 17-ch MOS e-nose + BME280 | lung (C34), confounded | audit, drift/environment analysis, negative result | **No** (different sensors) |
| Breast breath | mass spectrometry | breast benign/malignant | validated-methodology benchmark, XAI/robustness templates | **No** |
| Clinical breathomics | GC-MS | none | audit only | No |
| IBD / DSS-EEN-HC | VOC concentrations | none | audit only | No |
| Gastric supplement | PTR-TOF-MS summary doc | gastric (summary) | candidate-biomarker context | No |
| **Our MQ array** | MQ×7 + BME280 | — | **no data supplied** → hardware pipeline built, training awaits real data | — |

Next: `02_preprocessing_feature_engineering.ipynb`.
""")
build("01_dataset_exploration_audit", C)
