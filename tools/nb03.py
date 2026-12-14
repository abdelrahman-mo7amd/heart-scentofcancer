from nbkit import build
C = []
a = lambda k, t: C.append((k, t))
a("md", r"""
# 03 · Environmental compensation and sensor-drift analysis

**Notebook 3 of 7.** S-OH is the only supplied dataset that is a genuine metal-oxide e-nose time-spread dataset (13 weeks, two sites), with **BME280** temperature/humidity/pressure alongside the gas channels. We therefore use it as a *real* test-bed for drift detection and environment compensation methodology. Our own MQ implementation of the same methods is demonstrated afterwards on **clearly labelled synthetic** signals because no real MQ data exist.

### What BME280 can and cannot do
* **Can:** explain *reversible* dependence of resistance on temperature and humidity (adsorbed water, thermal activation).
* **Cannot:** measure *irreversible* drift (ageing, poisoning, heater/contacts). That requires repeated **reference exposures**, device identity and time. Notebook sections 3–5 show this empirically.

Methods (implemented in `scent_of_cancer.mq.drift` / `environment`):

| purpose | method | equation |
|---|---|---|
| detect mean shift | **EWMA** | $z_t=\lambda x_t+(1-\lambda)z_{t-1}$, limits $\mu_0\pm L\sigma_0\sqrt{\tfrac{\lambda}{2-\lambda}}$ |
| detect mean shift | **CUSUM** | $S^+_t=\max(0,S^+_{t-1}+\tfrac{x_t-\mu_0}{\sigma_0}-k)$ |
| distribution change | **PSI**, **KS** | $\mathrm{PSI}=\sum_b (q_b-p_b)\ln\tfrac{q_b}{p_b}$ |
| environment | **ridge on $[T,AH,P,T\!\cdot\!AH]$**, fitted on reference rows | $f'=f-\hat b^\top(z-z_{ref})$ |
| drift | **reference-gas correction** / **component correction** | $r'=r/(s_t/s_0)$; $X'=X-(X-\mu)VV^\top$ |
""")
a("md", "## 1. Real drift in S-OH: clean-air baselines across 13 weeks")
a("code", r"""
from scent_of_cancer.external import soh
from scent_of_cancer.mq.hardware import absolute_humidity_gm3
S = soh.load_soh(); R = soh.R_CHANNELS
base = S[[f"{r}_Base_Mean" for r in R]].copy(); base.columns = R
wmed = base.groupby(S.week).median()
z = (wmed - wmed.mean()) / wmed.std()
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
sns.heatmap(z.T, cmap="vlag", center=0, ax=ax[0], cbar_kws={"label": "z-score of weekly median"}); ax[0].set(title="S-OH clean-air baseline per channel and week", xlabel="week")
wk_site = S.groupby("week").site.agg(lambda s: "/".join(sorted(set(s)))); print("site by week:", wk_site.to_dict())
for r in ("enose_R1", "enose_R2", "enose_R6"):
    ax[1].plot(wmed.index, wmed[r], "o-", label=r)
ax[1].set(title="Weekly median clean-air baseline (raw units)", xlabel="week"); ax[1].legend(); savefig("03_soh_baseline_drift"); plt.show()
""")
a("md", r"""
Baselines move by a factor of several over the campaign, non-monotonically (U-shaped / step-like), and weeks 12–13 are a different **site**. This is large, structured drift of exactly the kind that can masquerade as a class effect when classes are not interleaved in time.

### 1.1 Detect it automatically
Daily median baseline stream of channel R2 (chronological), monitored by EWMA and CUSUM with in-control parameters from the first 30 days.
""")
a("code", r"""
from scent_of_cancer.mq.drift import ewma_chart, cusum, first_alarm, population_stability_index, ks_drift
daily = S.assign(day=S.datetime.dt.date).groupby("day")["enose_R2_Base_Mean"].median()
ew, cu = ewma_chart(daily.values), cusum(daily.values)
fig, ax = plt.subplots(1, 2, figsize=(14, 3.6))
ax[0].plot(daily.values, ".", ms=4, label="daily median"); ax[0].plot(ew.ewma, label="EWMA"); ax[0].fill_between(range(len(ew)), ew.lcl, ew.ucl, alpha=.2, label="control limits")
ax[0].set(title="EWMA chart – S-OH R2 baseline"); ax[0].legend(); ax[1].plot(cu.s_pos, label="S+"); ax[1].plot(cu.s_neg, label="S-"); ax[1].axhline(10, color="k", ls="--"); ax[1].set(title="CUSUM"); ax[1].legend()
savefig("03_soh_control_charts"); plt.show()
print("first EWMA alarm: day", first_alarm(ew), "| first CUSUM alarm: day", first_alarm(cu), "| of", len(daily), "recording days")
ref = base[S.week == 2]
psi = pd.DataFrame({w: {r: population_stability_index(ref[r], base.loc[S.week == w, r]) for r in R} for w in sorted(S.week.unique()) if w != 2})
print("Median PSI of each week vs week 2 (0.1 moderate, 0.25 major):"); display(psi.median().round(2).to_frame("median PSI over 17 channels").T)
""")
a("md", r"""
**Reading.** Both charts fire only around day 55–56, i.e. at the Site-A → Site-B transition, not earlier. That is a limitation worth stating: the in-control window (first 30 days) already contains the large earlier U-shaped movement, which inflates $\sigma_0$ and desensitises the charts. Control charts are only as good as their in-control reference — which is why the MQ protocol records a *standard reference exposure* every session instead of relying on patient data. PSI against week 2 is far above the 0.25 "major shift" rule of thumb for every week (values > 4, i.e. the distributions barely overlap).

### 1.2 Operating characteristics of the detectors (why defaults are not textbook values)
Textbook constants ($L=3$; $h=5$) assume the in-control mean and σ are *known*. In practice they are estimated from a short window, which inflates false alarms. We calibrate by Monte-Carlo (stationary N(0,1) stream of 100 points, plus a 2.5σ step at point 60).
""")
a("code", r"""
rows = []
for n0 in (20, 30):
    for kind, grid in (("CUSUM h", (5, 8, 10)), ("EWMA L", (3, 4, 4.5))):
        for g in grid:
            fa, delay, miss = [], [], 0
            for s in range(300):
                x0 = np.random.default_rng(s).normal(0, 1, 100); x1 = x0.copy(); x1[60:] += 2.5
                f = (lambda x: cusum(x, h=g, n0=n0)) if kind.startswith("CUSUM") else (lambda x: ewma_chart(x, L=g, n0=n0))
                fa.append(first_alarm(f(x0)) is not None)
                al = first_alarm(f(x1)); (delay.append(al - 60) if al is not None and al >= 60 else None)
            rows.append({"detector": kind, "value": g, "n0": n0, "false-alarm rate /100 pts": np.mean(fa), "median delay (samples)": np.median(delay) if delay else np.nan})
oc = pd.DataFrame(rows); display(oc.round(3))
""")
a("md", r"""
Library defaults (`n0=30`, CUSUM $h=10$, EWMA $L=4.5$) keep the false-alarm rate ≈ 3 % per 100 samples with a ≈ 3–4-sample detection delay for a 2.5σ shift. Re-calibrate with the real reference-stream noise level once available.

## 2. Does the BME280 environment explain the drift?
For each channel's clean-air baseline $b$ we regress on BME280 $[T,\ AH,\ P]$ (baseline-phase medians) three ways:
1. **pooled in-sample** $R^2$ (optimistic);
2. **leave-one-week-out** $R^2$ — can the environment *predict* a new week's baseline level?
3. **within-week** $R^2$ — after removing each week's mean from both sides (week fixed effects), does short-term environmental variation explain short-term baseline variation?
""")
a("code", r"""
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
T, RH, P_ = S["bme280_temperature_Base_Mean"], S["bme280_humidity_Base_Mean"], S["bme280_pressure_Base_Mean"] / 100
Z = pd.DataFrame({"T": T, "AH": absolute_humidity_gm3(T, RH), "P": P_}); Z = (Z - Z.mean()) / Z.std()
Z["TxAH"] = Z["T"] * Z["AH"]
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
out = []
for r in R:
    yv = np.arcsinh(base[r].values / 100.0)             # variance-stabilised for zero-clipped channel
    pooled = r2(yv, Ridge(1.0).fit(Z, yv).predict(Z))
    oof = np.zeros(len(yv))
    for tr, te in LeaveOneGroupOut().split(Z, yv, S.week):
        oof[te] = Ridge(1.0).fit(Z.iloc[tr], yv[tr]).predict(Z.iloc[te])
    yw = yv - pd.Series(yv).groupby(S.week.values).transform("mean").values
    Zw = Z - Z.groupby(S.week.values).transform("mean")
    within = r2(yw, Ridge(1.0).fit(Zw, yw).predict(Zw))
    out.append({"channel": r, "pooled R²": pooled, "leave-week-out R²": r2(yv, oof), "within-week R²": within})
env = pd.DataFrame(out).set_index("channel"); display(env.round(3)); display(env.median().round(3).to_frame("median over channels").T)
""")
a("md", r"""
**Reading.** If the environment were the cause of the week-to-week baseline movement, *leave-week-out* $R^2$ would be high. Its median is only ≈ 0.06 (range ≈ −0.41 … 0.31; negative for 7 of 17 channels, ≥ 0.3 for only R4, R12, R13): BME280 temperature/humidity/pressure **largely cannot predict a new week's baseline level**, so most of the drift is not reversible environmental dependence. The pooled in-sample $R^2$ (≈ 0.37) is inflated because environment and week co-vary. The within-week $R^2$ (median ≈ 0.12) shows what environment *does* explain: modest short-term variation. This validates the design position that BME280 compensation is necessary but **not sufficient**; reference exposures are required.

## 3. Does correction reduce batch information while keeping signal?
Metric: **week predictability** = macro one-vs-rest AUC of a classifier that tries to identify the recording week from the features (5-fold). Lower = less batch information. We compare representations and an unsupervised-in-fold **component correction** whose reference set is the healthy-control recordings (Z00) of the training fold. Then we re-test C34 detection with the batch-controlled within-week AUC.
""")
a("code", r"""
from scent_of_cancer.validation import adversarial_domain_auc
from scent_of_cancer.mq.drift import ComponentCorrector
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
FS = soh.feature_sets(S)
cands = {"clean-air baseline": FS["R: clean-air baseline only"], "exposure mean": FS["R: exposure mean"],
         "delta (Exp-Base)": FS["R: delta (Exp-Base)"], "fractional": FS["R: fractional response"]}
wk_auc = {k: adversarial_domain_auc(v, S.week.values, LR) for k, v in cands.items()}
# component correction on delta features, reference = Z00 rows of the training fold
D = FS["R: delta (Exp-Base)"].copy(); D["meta__is_reference"] = (S.Diagnosis_Code == "Z00").astype(int).values
def cc_week_auc(k):
    wk = S.week.values; keep = pd.Series(wk).map(pd.Series(wk).value_counts()).values >= 5
    Dk, wkk = D[keep].reset_index(drop=True), wk[keep]; cls = np.unique(wkk); oof = np.zeros((len(wkk), len(cls)))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Dk, wkk):
        cc = ComponentCorrector(k).fit(Dk.iloc[tr]); m = LR().fit(cc.transform(Dk.iloc[tr]).drop(columns="meta__is_reference"), wkk[tr])
        oof[te] = m.predict_proba(cc.transform(Dk.iloc[te]).drop(columns="meta__is_reference"))
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(wkk, oof, multi_class="ovr", labels=cls)
for k in (1, 2, 3): wk_auc[f"delta + component correction (k={k})"] = cc_week_auc(k)
wk_df = pd.Series(wk_auc, name="week-predictability AUC").to_frame(); display(wk_df.round(3))
wk_df.plot.barh(legend=False, figsize=(8, 3.6)).set(xlabel="macro OVR AUC for identifying recording week (lower = less batch info)"); savefig("03_soh_week_predictability"); plt.show()
""")
a("code", r"""
y, wk = S.y_c34.values, S.week.values
def lowo_cc(k):
    from scent_of_cancer.validation import leave_one_group_out_oof, within_stratum_auc
    def fp(Xtr, ytr, Xte, tr):
        cc = ComponentCorrector(k).fit(Xtr) if k else None
        f = (lambda X: cc.transform(X)) if k else (lambda X: X)
        return LR().fit(f(Xtr).drop(columns="meta__is_reference"), ytr).predict_proba(f(Xte).drop(columns="meta__is_reference"))[:, 1]
    oof = leave_one_group_out_oof(fp, D, y, wk)
    return within_stratum_auc(y, oof, wk)[0]
res = {"no correction": lowo_cc(0), **{f"component correction k={k}": lowo_cc(k) for k in (1, 2, 3)}}
display(pd.Series(res, name="C34 within-week AUC (leave-one-week-out)").round(3).to_frame())
""")
a("md", r"""
**Reading.** Referencing to the in-recording baseline (delta/fractional) lowers week-identifiability only from 0.98 to ≈ 0.90; component correction helps a little more at $k\ge2$ (0.89, 0.87) and does *not* help at $k=1$ (0.92). All values remain far above 0.5: the recording week is still easy to identify, i.e. **none of these generic corrections truly removes batch structure** here — expected when there is no per-week reference exposure to anchor the correction. The C34 within-week AUC under correction is 0.46–0.56 (null SD ≈ 0.045), i.e. no evidence of a hidden signal, consistent with notebook 01. (Correction can only reveal a signal that drift was hiding; there is no evidence one exists.)

**Important identifiability limit.** In week 11 every patient is C34. No algorithm can separate "week-11 drift" from "cancer" there; component/batch correction would also remove true class signal. Only *experimental design* (interleaving classes within every session) fixes this — which is why the MQ protocol (docs/DATA_COLLECTION_PROTOCOL.md) mandates it and `confounding_report` blocks inferential claims otherwise.

---
## 4. Our MQ implementation on **synthetic** signals (software verification only)
These checks use `scent_of_cancer.mq.synthetic`, where ground truth is known. They show that the code does what the mathematics says; they say nothing about real MQ sensors.
""")
a("code", r"""
from scent_of_cancer.mq.hardware import HardwareConfig
from scent_of_cancer.mq.features import FeatureConfig, extract_session_features
from scent_of_cancer.mq.synthetic import synthetic_session
from scent_of_cancer.mq.environment import EnvironmentalCompensator
from scent_of_cancer.mq.drift import ReferenceDriftCorrector, DriftMonitor
hw = HardwareConfig.from_yaml(); fc = FeatureConfig.from_dict(load_config("mq_array")["features"])
rng = np.random.default_rng(0)
# (a) environment: blank/reference sessions with varying humidity, no analyte (sensitivity 0)
blank = pd.DataFrame([extract_session_features(synthetic_session(hw, rng, 0, 0, sensitivity_scale=0.0, participant=f"B{i}", session_id=f"B{i}"), hw, fc) for i in range(80)])
blank["meta__is_reference"] = 1
comp = EnvironmentalCompensator().fit(blank); fixed = comp.transform(blank)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); col = "MQ135__r_end"
for a_, d_, t_ in ((ax[0], blank, "before"), (ax[1], fixed, "after compensation")):
    a_.scatter(blank["ENV__AH_exp"], d_[col], s=12); a_.set(title=f"SYNTHETIC {col} vs absolute humidity – {t_}", xlabel="AH (g/m³)")
savefig("03_mq_env_compensation_SYNTHETIC"); plt.show()
ev = comp.explained_variance(blank); print("median variance explained by environment before compensation (r_* features):", round(float(ev[[c for c in ev.index if '__r_' in c]].median()), 3))
""")
a("code", r"""
# (b) irreversible drift: stable for 40 days, then baseline walk + 30 % sensitivity loss; one reference session per day
rows = []
for day in range(90):
    ramp = max(0, day - 40) / 50.0
    for kind in ("reference", "subject"):
        f = extract_session_features(synthetic_session(hw, rng, 0, 0.0, participant=f"{kind}{day}", session_id=f"{kind}{day}", device_id="D1",
                                                       sensitivity_scale=1.0 - 0.30 * ramp, baseline_walk=0.08 * ramp, t0_hours=24 * day), hw, fc)
        f.update({"meta__t_hours": 24.0 * day, "meta__device_id": "D1", "meta__is_reference": int(kind == "reference")}); rows.append(f)
tab = pd.DataFrame(rows); drift_fix = ReferenceDriftCorrector(n_init=5, halflife_hours=72).fit(tab).transform(tab)
sub = tab.meta__is_reference == 0
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); day = tab.loc[sub, "meta__t_hours"] / 24
for a_, col, ttl in ((ax[0], "MQ3__r_max", "response magnitude"), (ax[1], "MQ3__ln_Rs0", "baseline ln Rs0")):
    a_.plot(day, tab.loc[sub, col], "o-", ms=3, label="uncorrected"); a_.plot(day, drift_fix.loc[sub, col], "s-", ms=3, label="reference-corrected (causal)")
    a_.axvline(40, color="k", ls=":"); a_.set(title=f"SYNTHETIC {ttl}", xlabel="day"); a_.legend()
savefig("03_mq_drift_correction_SYNTHETIC"); plt.show()
from scipy.stats import spearmanr
late = (day >= 41).values
for col in ("MQ3__r_max", "MQ3__ln_Rs0"):
    print(f"{col}: |Spearman rho vs day| on days>40  uncorrected {abs(spearmanr(day[late], tab.loc[sub, col][late])[0]):.2f} -> corrected {abs(spearmanr(day[late], drift_fix.loc[sub, col][late])[0]):.2f};"
          f"  total change over days 41-89: {tab.loc[sub, col][late].iloc[-1]-tab.loc[sub, col][late].iloc[0]:+.3f} -> {drift_fix.loc[sub, col][late].iloc[-1]-drift_fix.loc[sub, col][late].iloc[0]:+.3f}")
mon = DriftMonitor(); flags = []
for v in tab.loc[tab.meta__is_reference == 1, "MQ3__ln_Rs0"]: flags.append(mon.update({"MQ3__ln_Rs0": v})["MQ3__ln_Rs0"]["status"])
print("DriftMonitor: first 'DRIFT' at reference session #", flags.index("DRIFT") if "DRIFT" in flags else None, "(true change starts at day 40)")
""")
a("md", r"""
### Take-aways
1. **Real data (S-OH):** large structured baseline drift; detectable by EWMA/CUSUM/PSI; **not** explained by BME280; referencing to the in-recording baseline removes most week information; none of this creates a cancer signal where the design confounds batch with class.
2. **Our code (synthetic ground truth):** the environment compensator removes the injected humidity dependence (≈ 85 % of `r_*` variance in blank sessions); the causal reference corrector removes the injected *baseline* walk (|ρ| vs day 1.00 → 0.31; net change 0.076 → 0.004 ln-units); the monitor flags the change 4 sessions after onset. The *response-sensitivity* part of the corrector is **not** convincingly demonstrated here: in this simulator `r_max` is dominated by the humidity term, so the correct order (environment first, then drift) matters and is what `MQClassifier` does; it must be validated on real reference-gas data. Parameters (half-life, $n_{init}$, thresholds) must be re-tuned on real reference sessions.
3. **Data requirement:** a *reference exposure every session/day, per device*, plus blank (humidified clean-air) sessions to fit the environment model.

Next: `04_model_architecture_experiments.ipynb`.
""")
build("03_environment_compensation_drift", C)
