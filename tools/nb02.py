from nbkit import build
C = []
a = lambda k, t: C.append((k, t))
a("md", r"""
# 02 · Preprocessing and feature engineering

**Notebook 2 of 7.** Three parts: (A) the physics-based feature pipeline for the **MQ + BME280** hardware, demonstrated on a clearly labelled *synthetic* waveform because no real MQ data exist yet; (B) feature-representation choice on the real S-OH recordings, judged by **drift robustness**; (C) spectral preprocessing for the real breast breath-MS data.

> ⚠️ Anything in Part A is a **software demonstration on simulated signals** (`scent_of_cancer.mq.synthetic`). No accuracy figure derived from it is meaningful, and none is reported.
""")
a("md", r"""
## A. MQ-array signal chain

### A.1 From ADC counts to a drift-tolerant response
Each MQ module is a voltage divider (sensing element $R_s$ in series with load $R_L$). With supply $V_c$ and measured $V_{out}$:

$$V_{out}=V_c\frac{R_L}{R_s+R_L}\quad\Longrightarrow\quad R_s=R_L\,\frac{V_c-V_{out}}{V_{out}},\qquad V_{out}=\frac{\text{counts}}{2^{b}-1}\,V_{ref}.$$

We do **not** use the datasheet $R_0$ (it differs between individual sensors and ages). Instead each session carries its own clean-air reference, the median of the last $T_b$ seconds of the baseline phase, $R_{s0}$, and the analysed signal is the **log conductance ratio**

$$r(t)=\ln\frac{R_{s0}}{R_s(t)}\;\;(\,>0\text{ for reducing gases/VOCs on n-type SnO}_2\,).$$

Why log-ratio? (i) it cancels the unknown multiplicative sensor constant, so slow *multiplicative* ageing drops out of $r$; (ii) responses of MOS sensors are roughly power-law in concentration, hence additive in log space; (iii) it is symmetric around 0 so oxidising and reducing responses are handled uniformly.

### A.2 Humidity is the dominant interferent for breath
Exhaled breath is ≈ 34 °C and ≈ 90–100 % RH. The BME280 gives $T$ and RH, from which **absolute humidity** (Magnus–Tetens) is computed,

$$e_s=6.112\,e^{\frac{17.62\,T}{243.12+T}}\ [\text{hPa}],\qquad AH=216.7\,\frac{(RH/100)\,e_s}{273.15+T}\ [\text{g m}^{-3}].$$

AH, not RH, is the physically meaningful regressor for water adsorption on the oxide surface. Compensation is handled in notebook 03.
""")
a("code", r"""
from scent_of_cancer.mq.hardware import HardwareConfig, raw_to_rs, SENSOR_NAMES
from scent_of_cancer.mq.features import FeatureConfig, extract_session_features, smooth
from scent_of_cancer.mq.synthetic import synthetic_session
hw = HardwareConfig.from_yaml(); fcfg = FeatureConfig.from_dict(load_config("mq_array")["features"])
rng = np.random.default_rng(7)
sess = synthetic_session(hw, rng, label=1, effect_size=1.0, noise=0.006)          # SYNTHETIC
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
t = sess.elapsed_seconds
for s in SENSOR_NAMES:
    rs = raw_to_rs(sess[f"raw_{s}"].values, s, hw); b = sess.phase.values == "baseline"
    rs0 = np.median(rs[b][-20:]); ax[0].plot(t, sess[f"raw_{s}"], lw=.8, label=s); ax[1].plot(t, rs / 1e3, lw=.8)
    ax[2].plot(t, smooth(np.log(rs0 / rs), 5, 2), lw=1.2)
ax[0].set(title="SYNTHETIC raw ADC counts", xlabel="s"); ax[0].legend(ncol=2, fontsize=7)
ax[1].set(title="Sensor resistance Rs [kΩ]", xlabel="s"); ax[2].set(title="log response r(t)=ln(Rs0/Rs), smoothed", xlabel="s")
for a_ in ax:
    for edge in (90, 180): a_.axvline(edge, color="k", ls=":", lw=1)
savefig("02_mq_signal_chain_SYNTHETIC"); plt.show()
""")
a("md", r"""
The humidity step at *t* = 90 s (breath entering the chamber) is visible as a response even for sensors with weak analyte sensitivity — exactly why BME280 compensation is mandatory.

### A.3 Transient features (per sensor, per session)
Engineered from $r(t)$ — all causal within the session, no cross-session information (hence leakage-free):

| feature | definition | physical meaning |
|---|---|---|
| `r_max`, `r_mean`, `r_end` | max / mean / tail-mean of $r$ in exposure | steady-state sensitivity |
| `t_peak`, `rise_time_10_90` | time of peak; $t_{90\%}-t_{10\%}$ | adsorption kinetics |
| `slope_init`, `slope_max` | OLS slope over first 10 s; max $\dot r$ | initial rate (≈ concentration × reactivity) |
| `area` | $\int r\,dt$ | integrated response |
| `r_at_10s/20s/40s` | interpolated $r$ at fixed lags | fixed-time fingerprints |
| `rec_frac`, `rec_t50` | $1-r_{rec,end}/r_{max}$; time to fall to 50 % | desorption kinetics, irreversible binding |
| `fingerprint` | $f_i=r_{max,i}/\sum_j|r_{max,j}|$ | **concentration-invariant** pattern across the 7 sensors |
| `ln_Rs0`, `base_noise`, `base_slope` | baseline level / MAD-noise / slope | health & drift indicators (QC, drift, not predictors of disease) |
| `ENV__*` | BME280 T, RH, AH, P at baseline and exposure | covariates for compensation only |

*Design choice:* distinguishing **pattern** (fingerprint) from **magnitude** matters because breath volume/flow varies between people; the fingerprint is the part least affected by dilution.
""")
a("code", r"""
f = extract_session_features(sess, hw, fcfg)
tab = pd.Series(f).to_frame("value")
tab["sensor"] = [k.split("__")[0] for k in tab.index]; tab["feature"] = [k.split("__")[-1] for k in tab.index]
display(tab[tab.sensor != "ENV"].pivot(index="feature", columns="sensor", values="value")[SENSOR_NAMES].round(3).head(26))
print(len(f), "features for one session;", sum(k.startswith("ENV") for k in f), "are environment covariates")
""")
a("md", r"""
### A.4 Noise reduction — measured, not assumed
We use a Savitzky–Golay filter (local quadratic fit) which preserves peak height and rise time better than a moving average. Its window is a hyper-parameter; we quantify the error of `r_max` and `slope_init` against the **noise-free ground truth of the simulator** (same latent draws, noise switched off).
""")
a("code", r"""
import dataclasses
def truth_and_noisy(seed, noise):
    clean = synthetic_session(hw, np.random.default_rng(seed), 0, 0.0, noise=0.0)
    noisy = synthetic_session(hw, np.random.default_rng(seed), 0, 0.0, noise=noise)
    return clean, noisy
res = []
for noise in (0.004, 0.01, 0.02):
    for win in (0, 5, 9, 15):
        err_max, err_slope = [], []
        for seed in range(25):
            c, n = truth_and_noisy(seed, noise)
            tc = extract_session_features(c, hw, dataclasses.replace(fcfg, smooth_window=0))
            fn = extract_session_features(n, hw, dataclasses.replace(fcfg, smooth_window=win))
            err_max += [fn[f"{s}__r_max"] - tc[f"{s}__r_max"] for s in SENSOR_NAMES]
            err_slope += [fn[f"{s}__slope_init"] - tc[f"{s}__slope_init"] for s in SENSOR_NAMES]
        res.append({"noise σ (ln Rs)": noise, "SG window": win or "none", "r_max RMSE": np.sqrt(np.mean(np.square(err_max))), "r_max bias": np.mean(err_max), "slope_init RMSE": np.sqrt(np.mean(np.square(err_slope)))})
nr = pd.DataFrame(res); display(nr.round(4))
""")
a("md", r"""
In this simulation smoothing removes most of the **positive bias** that taking a *maximum* of noisy samples causes (e.g. σ=0.01: RMSE 0.017 → 0.011 with window 5 → 0.005 with window 15), while `slope_init` is barely affected. The simulator's kinetics are slow (τ = 15–90 s at 1 Hz), so it cannot show the opposite risk — over-smoothing genuine fast transients — and larger windows must not be adopted on this evidence alone. We keep the conservative default (window 5) and **re-tune it on real replicate sessions of a standard gas**.

---
## B. S-OH: choosing a drift-robust representation (real data)

S-OH channels are clipped at zero (many clean-air baselines are exactly 0), so a ratio $x_{exp}/x_{base}$ is undefined for them. We compare representations by how much of each feature's variance is explained purely by **recording week** (a proxy for drift), via the one-way ANOVA effect size

$$\eta^2_{week}=\frac{SS_{between\ weeks}}{SS_{total}}.$$

A good *drift-robust* feature has low $\eta^2_{week}$ while (hopefully) retaining diagnosis information. Fractional response is $\frac{x_{exp}-x_{base}}{x_{base}+k}$ with $k$ the per-channel median baseline (a fixed, label-free constant).
""")
a("code", r"""
from scent_of_cancer.external import soh
S = soh.load_soh(); R = soh.R_CHANNELS
def eta2(x, g):
    x = pd.Series(x).astype(float); gm = x.groupby(g).transform("mean")
    return float(((gm - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum())
reps = {
  "Base_Mean (clean-air level)": pd.DataFrame({r: S[f"{r}_Base_Mean"] for r in R}),
  "Exp_Mean (exposure level)": pd.DataFrame({r: S[f"{r}_Exp_Mean"] for r in R}),
  "Delta = Exp - Base": pd.DataFrame({r: S[f"{r}_Exp_Mean"] - S[f"{r}_Base_Mean"] for r in R}),
  "Fractional (Exp-Base)/(Base+k)": soh.fractional_response(S).rename(columns=lambda c: c.replace("_frac", "")),
  "Recovery delta = Rec - Base": pd.DataFrame({r: S[f"{r}_Rec_Mean"] - S[f"{r}_Base_Mean"] for r in R}),
  "Std (within-recording)": pd.DataFrame({r: S[f"{r}_Std"] for r in R}),
}
eta = pd.DataFrame({k: [eta2(v[r], S.week) for r in R] for k, v in reps.items()}, index=R)
display(eta.median().round(3).to_frame("median η² across 17 channels"))
ax = sns.boxplot(data=eta, orient="h"); ax.set(xlabel="η² (variance explained by recording week)", title="S-OH: drift content of each representation"); savefig("02_soh_eta2_representations"); plt.show()
""")
a("md", r"""
**Reading.** Absolute levels (baseline, exposure mean) are dominated by week-to-week drift; the baseline-referenced **difference/fractional** representations carry markedly less drift variance. That is the quantitative justification for using a *per-recording baseline reference* — the same principle as $r(t)=\ln(R_{s0}/R_s)$ in our MQ pipeline. (Part of the remaining $\eta^2$ is real: the week also changes who was recorded.)

---
## C. Breast breath-MS: spectral preprocessing

Raw spectra are zero-inflated (87 % zeros), heavy-tailed, and mostly empty bins. Fold-safe steps (`SpectralPreprocessor`, fitted on the training fold only):

1. keep bins populated in $>5\%$ of training spectra (removes ~80 % of bins that are pure noise/zeros);
2. optional per-spectrum **TIC scaling** to the training median TIC (gain/volume normalisation);
3. variance stabilising transform $x\mapsto\ln(1+10x)$.
""")
a("code", r"""
from scent_of_cancer.external.breast import load_breast, SpectralPreprocessor
from scent_of_cancer.validation import repeated_cv_oof
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
B = load_breast(); X, y, groups = B.X, B.y, B.patients.Patient_ID.values
j = np.argsort(-(X.values > 0).mean(0))[:1][0]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
col = X.columns[np.argsort(-X.values.std(0))[3]]
ax[0].hist(X[col], bins=40); ax[0].set(title=f"raw intensity of {col}")
ax[1].hist(np.log1p(10 * X[col]), bins=40); ax[1].set(title="after ln(1+10x)"); savefig("02_breast_transform"); plt.show()
def cv_auc(**kw):
    def fp(Xtr, ytr, Xte, tr):
        m = make_pipeline(SpectralPreprocessor(**kw), StandardScaler(), LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))
        return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    o = repeated_cv_oof(fp, X, y, groups, 5, 3)
    return np.mean([roc_auc_score(y, r) for r in o]), np.std([roc_auc_score(y, r) for r in o])
rows = []
for prev in (0.0, 0.02, 0.05, 0.2):
    for tic in (False, True):
        m, s = cv_auc(min_prevalence=prev, tic_normalize=tic); rows.append({"min_prevalence": prev, "TIC-normalised": tic, "AUC (patient-grouped 5x3 CV)": round(m, 3), "sd over repeats": round(s, 3)})
display(pd.DataFrame(rows))
""")
a("md", r"""
**Reading.** For prevalence cut-offs ≤ 5 % and with/without TIC scaling, AUC changes by ≤ 0.005, far below the sampling uncertainty of an AUC from 238 patients (95 % CI half-width ≈ 0.03). Only the aggressive 20 % filter costs ≈ 0.02 AUC (it discards informative sparse bins). We therefore keep the a-priori default (5 %, no TIC scaling; TIC scaling stays available as a robustness option). *This table is descriptive; it is not used to tune the final model — hyper-parameters are chosen inside nested CV in notebook 05.*

### Feature selection and dimensionality
With $n=238$ patients and ~300 informative bins, selection must happen **inside** each training fold (`SelectKBest(f_classif)` or L2/elastic-net shrinkage within the pipeline). Selecting bins on the full data first and then cross-validating is the classic leakage error and is deliberately made impossible by the pipeline API.

Next: `03_environment_compensation_drift.ipynb`.
""")
build("02_preprocessing_feature_engineering", C)
