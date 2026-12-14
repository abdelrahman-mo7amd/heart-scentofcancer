from nbkit import build
C = []
a = lambda k, t: C.append((k, t))
a("md", r"""
# 08 · Real results report — scorecard and figures (replaces the placeholder panel)

The summary image you supplied (accuracy 92.6 %, fusion +43.6 points, 14 s classification, 52 s recovery, $36 cost, sensor shares 24/20/15 %…) **cannot be reproduced by any code in this project**: no MQ-array measurements exist, so those values are placeholders. They must not be presented as results.

This notebook rebuilds the *same panels* with **real numbers only**:

| Original panel | What is real today | What needs real MQ data |
|---|---|---|
| **Table 1** design scorecard | external reference (breast-MS nested CV), measured compute latency, recorded protocol time | MQ accuracy / sensitivity / specificity, fusion gain, recovery time, bill-of-materials cost |
| **Figure 8** drift compensation | real *instability across acquisition months* on the breast data (raw vs TIC-normalised) | accuracy per measurement session with/without drift compensation on the MQ array |
| **Figure 10** fusion vs single sensor | real S-OH *per-channel vs fused* comparison — showing how naive validation produces this exact kind of figure and controlled validation removes it | MQ per-sensor vs fused accuracy |
| **Figure 11** sensor importance | real S-OH per-channel/environment importance | MQ per-sensor importance |

Everything MQ-specific is computed by `scent_of_cancer.mq.report` and filled in automatically by `python scripts/make_mq_report.py` once real sessions exist. Until then the cells print **PENDING** — never an invented value.
""")
a("md", "## 1. Table 1 — scorecard with real values")
a("code", r"""
import json, os
from scent_of_cancer.mq import report as R
from scent_of_cancer.config import DATA_MQ
H = load_json(METRICS_DIR / "headline_results.json")["breast"]["nested_cv"]
lat = load_json(METRICS_DIR / "latency_benchmark.json")["timing_placeholder_on_synthetic"]["end_to_end"]
protocol_s = sum(d for _, d in load_config("mq_array")["protocol"]["timeline"])
mq_report = METRICS_DIR / "mq_report.json"
mq = load_json(mq_report)["mq"] if mq_report.exists() else None

import pathlib
bom_file = pathlib.Path("../configs/bill_of_materials.csv")
bom_total = None
if bom_file.exists():
    b = pd.read_csv(bom_file)
    if b.unit_price_usd.notna().all(): bom_total = float((b.quantity * b.unit_price_usd).sum())
sc = R.build_scorecard(mq, {"accuracy": H["accuracy"], "sensitivity": H["sensitivity"], "specificity": H["specificity"]},
                       {"compute_median_ms": lat["median_ms"], "protocol_s": protocol_s}, bom_total)
display(sc)
save_json(sc.to_dict("records"), METRICS_DIR / "scorecard.json")
fig, ax = plt.subplots(figsize=(15, 3.4)); ax.axis("off")
t = ax.table(cellText=sc.drop(columns="Note").values, colLabels=sc.drop(columns="Note").columns, loc="center", cellLoc="left"); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.7)
for (r, c), cell in t.get_celld().items():
    if r == 0: cell.set_facecolor("#dbe4f0"); cell.set_text_props(weight="bold")
    elif c == 3:
        txt = cell.get_text().get_text(); cell.set_facecolor("#f8d7da" if "NOT MET" in txt and "MET ·" not in txt else "#fff3cd" if "PENDING" in txt or "·" in txt else "#d1e7dd")
ax.set_title("Table 1 — design criteria scorecard (REAL values; PENDING = needs MQ data)", fontweight="bold"); savefig("08_table1_scorecard_REAL"); plt.show()
""")
a("md", r"""
**Reading.** The external reference (breast mass-spectrometry, a *different instrument*) does **not** reach the 85 % accuracy or 80 % sensitivity targets under leakage-free nested cross-validation (≈ 80 % accuracy, ≈ 78 % sensitivity); specificity sits at the 80 % line. The compute time (tens of milliseconds, measured with a timing-placeholder model) is far below 15 s, but the whole physical test takes 300 s with the current protocol, so the "≈ 15 s test" target is **not** met by the protocol itself. Cost and recovery need your actual bill of materials and MQ recordings: copy `configs/bill_of_materials_template.csv` to `configs/bill_of_materials.csv` and fill your real unit prices.

## 2. Figure 10 analogue — "fusion beats every single sensor"? (real S-OH data, 17 MOS channels)
The original panel claims fusion beats each single sensor by a large margin. We reproduce that *kind* of analysis on the only real multi-sensor e-nose data we have, with **two** validations: the naive stratified CV that would generate such a figure, and the batch-controlled within-week leave-one-week-out AUC.
""")
a("code", r"""
from scent_of_cancer.external import soh
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
S = soh.load_soh(); y = S.y_c34.values; wk = S.week.values
mk = lambda: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, max_depth=3, random_state=0, class_weight="balanced")
def naive_auc(X):
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y): oof[te] = mk().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return roc_auc_score(y, oof)
sets = {r.replace("enose_", ""): S[[f"{r}_{s}" for s in soh.SUMMARY_SUFFIXES]] for r in soh.R_CHANNELS}
sets["BME280"] = S[[f"{v}_{s}" for v in soh.BME_VARS for s in soh.SUMMARY_SUFFIXES]]
sets["FUSED (17 channels)"] = S[[f"{r}_{s}" for r in soh.R_CHANNELS for s in soh.SUMMARY_SUFFIXES]]
rows = []
for k, X in sets.items():
    c = soh.controlled_lowo_eval(X, y, wk, mk, n_boot=20)
    rows.append({"set": k, "naive AUC": naive_auc(X), "controlled within-week AUC": c["within_week_auc"]})
f10 = pd.DataFrame(rows).set_index("set").sort_values("naive AUC")
display(f10.round(3))
fig, ax = plt.subplots(figsize=(8, 6.5)); pos = np.arange(len(f10)); h = 0.38
ax.barh(pos + h/2, f10["naive AUC"], h, label="naive stratified CV", color="C0"); ax.barh(pos - h/2, f10["controlled within-week AUC"], h, label="batch-controlled (within-week, leave-one-week-out)", color="C1")
ax.set_yticks(pos); ax.set_yticklabels(f10.index); ax.axvline(0.5, color="k", ls="--", lw=1); ax.set(xlabel="ROC-AUC", title="Fig. 10 analogue — fused vs single channel (S-OH, C34; REAL data, NOT the MQ array)"); ax.legend(loc="lower right", fontsize=8)
savefig("08_figure10_fusion_REAL"); plt.show()
best_single = f10.drop(["FUSED (17 channels)", "BME280"])["naive AUC"].max()
print(f"naive: fused {f10.loc['FUSED (17 channels)','naive AUC']:.3f} vs best single channel {best_single:.3f} (+{100*(f10.loc['FUSED (17 channels)','naive AUC']-best_single):.1f} AUC points); "
      f"controlled: fused {f10.loc['FUSED (17 channels)','controlled within-week AUC']:.3f}")
""")
a("md", r"""
**Reading.** In these real data **fusion does not beat the single channels**, even under the naive stratified validation: the fused 17-channel model (AUC 0.858) is slightly *below* the best single channel (R5, 0.874), and the BME280 environment columns alone score highest (0.888). Under the batch-controlled validation every set falls to ≈ 0.4–0.65 (fused 0.56). So the premise of the original panel — a large, clean fusion advantage — is **not** supported by the only real multi-sensor e-nose data we have. Whether it holds for the MQ array is an open empirical question: `R.per_sensor_vs_fused` answers it on real MQ sessions (fixed model, participant-grouped CV, same folds), via `scripts/make_mq_report.py`.

## 3. Figure 11 analogue — which sensors drive the decisions? (real S-OH data)
Grouped permutation importance of the fused naive model (permute all columns of a channel jointly on held-out folds; share of total AUC drop).
""")
a("code", r"""
groups_ = {r.replace("enose_", ""): [f"{r}_{s}" for s in soh.SUMMARY_SUFFIXES] for r in soh.R_CHANNELS}
groups_["BME280"] = sets["BME280"].columns.tolist(); groups_["aux gas modules"] = [f"{v}_{s}" for v in soh.AUX_VARS for s in soh.SUMMARY_SUFFIXES]
cols = [c for v in groups_.values() for c in v]; Xf = S[cols]; rng = np.random.default_rng(0); dr = {k: [] for k in groups_}
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xf, y):
    m = mk().fit(Xf.iloc[tr], y[tr]); a0 = roc_auc_score(y[te], m.predict_proba(Xf.iloc[te])[:, 1])
    for k, g_ in groups_.items():
        d = []
        for _ in range(3):
            Xp = Xf.iloc[te].copy(); Xp[g_] = Xp[g_].to_numpy()[rng.permutation(len(te))]; d.append(a0 - roc_auc_score(y[te], m.predict_proba(Xp)[:, 1]))
        dr[k].append(np.mean(d))
imp = pd.Series({k: max(np.mean(v), 0) for k, v in dr.items()}); imp = (100 * imp / imp.sum()).sort_values()
display(imp.round(1).to_frame("share of importance (%)").tail(8))
fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(imp.index, imp.values, color=["C3" if k in ("BME280", "aux gas modules") else "C0" for k in imp.index])
ax.set(xlabel="share of total importance (%)", title="Fig. 11 analogue — what the naive S-OH model relies on (REAL; red = non-breath modules)"); savefig("08_figure11_importance_REAL"); plt.show()
""")
a("md", r"""
**Reading.** The BME280 environment group carries **≈ 78 %** of the importance of this naive model and the strongest channel (R4) only ≈ 9 %; individual channels are each ≤ 5 %. A model whose decisions are driven by the environment sensor is not reading breath — consistent with notebooks 01 and 06. A share table like "24 % / 20 % / 15 % over MQ sensors" is only meaningful *after* a model has passed controlled validation; redundant sensors also mask each other under permutation, so importance must always be read together with the fusion table.

## 4. Figure 8 analogue — does compensation keep performance stable over time? (real breast-MS data)
The original panel shows accuracy decaying over measurement sessions without compensation. On real data we measure the same question across **acquisition months** of the breast study: out-of-fold AUC per month for raw spectra vs per-spectrum TIC-normalised spectra (a gain-compensation analogue).
""")
a("code", r"""
from scent_of_cancer.external.breast import load_breast, SpectralPreprocessor
from scent_of_cancer.validation import repeated_cv_oof
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scent_of_cancer.modeling import _reg_kw
B = load_breast(); Pb = B.patients; yb = B.y; month = Pb.date.dt.to_period("M").astype(str).values
res = {}
for name, tic in (("raw spectra", False), ("TIC-normalised (gain compensation)", True)):
    fp = lambda Xtr, ytr, Xte, tr, tic=tic: make_pipeline(SpectralPreprocessor(tic_normalize=tic), StandardScaler(), LogisticRegression(**_reg_kw(0.01), max_iter=5000, class_weight="balanced")).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    sc_ = repeated_cv_oof(fp, B.X, yb, Pb.Patient_ID.values, 5, 3, seed=0).mean(0)
    res[name] = {m_: roc_auc_score(yb[month == m_], sc_[month == m_]) for m_ in sorted(set(month)) if len(set(yb[month == m_])) == 2}
f8 = pd.DataFrame(res); f8["n patients"] = pd.Series(month).value_counts().sort_index(); display(f8.round(3))
fig, ax = plt.subplots(figsize=(8, 4)); 
for k in res: ax.plot(f8.index, f8[k], "o-", label=k)
ax.axhline(0.5, color="gray", ls=":"); ax.axhline(0.85, color="gray", ls="--"); ax.set(ylim=(0.4, 1.05), ylabel="AUC within month (out-of-fold)", title="Fig. 8 analogue — stability across acquisition months (REAL breast-MS data, NOT MQ)"); ax.legend(); plt.xticks(rotation=30)
savefig("08_figure8_stability_REAL"); plt.show()
""")
a("md", r"""
**Reading.** Performance is **not stable** across acquisition months: AUC ≈ 0.6 in March–April, 0.78 in May, then 1.0 in every later month (June has only 6 patients). Per-spectrum TIC normalisation changes almost nothing, so the instability is not a simple gain drift. This is the honest, real counterpart of "compensation keeps accuracy stable": here it does not, and the cause is unresolved.

## 5. The MQ panels — what appears here once you have real data
""")
a("code", r"""
mq_figs = ["mq_REAL_fusion.png", "mq_REAL_importance.png", "mq_REAL_stability.png"]
if all((FIGURES_DIR / f).exists() for f in mq_figs):
    from IPython.display import Image
    for f in mq_figs: display(Image(str(FIGURES_DIR / f)))
else:
    fig, ax = plt.subplots(1, 3, figsize=(14, 3))
    for a_, t_ in zip(ax, ("MQ fusion vs single sensors", "MQ sensor importance", "MQ drift stability (with/without compensation)")):
        a_.axis("off"); a_.set_facecolor("#eeeeee"); a_.text(.5, .55, "PENDING", ha="center", fontsize=22, color="gray", fontweight="bold"); a_.text(.5, .3, "requires real MQ+BME280\nsessions", ha="center", color="gray"); a_.set_title(t_, fontsize=10)
    plt.show()
    print("No real MQ data yet -> nothing to show. After collecting data:  python scripts/train_mq.py --pilot ;  python scripts/make_mq_report.py ;  re-run this notebook.")
""")
a("md", r"""
## 6. Checklist: turning PENDING into real numbers
1. Collect sessions (`docs/DATA_COLLECTION_PROTOCOL.md`), interleaving classes across days/devices; add daily blank + reference sessions.
2. `python scripts/train_mq.py --pilot` (or full) → `models/mq/mq_metrics.json` (accuracy/sensitivity/specificity under nested participant-grouped CV).
3. `python scripts/make_mq_report.py` → per-sensor vs fused accuracy, sensor importance, drift stability, recovery time (`reports/metrics/mq_report.json`, `reports/figures/mq_REAL_*.png`).
4. Fill `configs/bill_of_materials.csv` with your real prices.
5. Re-run this notebook → Table 1 and the MQ panels fill in automatically, with PASS/FAIL status computed against your targets.

If a target is missed, the scorecard will say **NOT MET**. That is the point of a scorecard.
""")
build("08_results_report_REAL", C, timeout=1500)
