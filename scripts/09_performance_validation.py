"""
STAGE 9 - MODEL PERFORMANCE AND INTERNAL VALIDATION
Models: M1 (subtype), M2 (+ age), M3 (fully adjusted), fitted with the PRIMARY estimator
(grouped-time proportional hazards, Stage 7). Predicted S(t) = prod over months of (1 - h_m).

Decision path:
  9.1 Censoring check     : does censoring depend on covariates? (Cox model for censoring)
                            -> decides how much weight Harrell's C vs Uno's C (IPCW) gets
  9.2 Evaluation times    : AUC/calibration only where >= 20 events before t and >= 20 at
                            risk after t; month 59 instead of 60 (heaped events)
  9.3 Apparent performance: Harrell's C, Uno's C(tau=59), time-dependent AUC(t),
                            integrated Brier score (months 24-59), calibration slope
  9.4 Calibration         : predicted vs Kaplan-Meier observed by risk quintile at 36 and 59
  9.5 Internal validation : Harrell bootstrap optimism correction (B = 200)

Input   : data/clean/bc_model.csv, outputs/stage4/model_specification.json
Outputs : outputs/stage9/performance.csv, calibration_*.csv, decision_log.csv, fig*.png
"""
import json
import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sksurv.metrics import (concordance_index_ipcw, cumulative_dynamic_auc,
                            integrated_brier_score)
from sksurv.util import Surv

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "stage9"
OUT.mkdir(parents=True, exist_ok=True)
SEED, ALPHA = 2026, 0.05
B = int(os.environ.get("BOOT", 200))   # bootstrap resamples (set BOOT for a quick test)
rng = np.random.default_rng(SEED)
T, E = "time_months", "event_metastasis"
spec = json.loads((ROOT / "outputs" / "stage4" / "model_specification.json").read_text())
MODELS = spec["models"]
LEVELS = {"subtype": ["HR+/HER2-", "HER2+", "Triple negative"], "stage_grp": ["0-II", "III"],
          "node_grp": ["N0-1", "N2", "N3"], "histology_grp": ["IDC", "Non-IDC"],
          "ethnicity": ["Akan", "Ewe", "Ga/Adangbe", "Other"]}
df = pd.read_csv(ROOT / "data" / "clean" / "bc_model.csv")
for c, lv in LEVELS.items():
    df[c] = pd.Categorical(df[c], categories=lv)
decisions = []


def decide(step, check, result, decision, reason):
    decisions.append(dict(step=step, check=check, result=result,
                          decision=decision, reason=reason))


# ==========================================================================
# Grouped-time PH model: fit and predict
# ==========================================================================
def X_of(d, cols):
    X = pd.get_dummies(d[[c for c in cols if c != "age"]], drop_first=True, dtype=float)
    if "age" in cols:
        X["age"] = d.age.astype(float).values
    return X.reset_index(drop=True)


def band_of(month):
    return np.where(month == 60, 10, np.minimum((month - 1) // 6, 9))   # 0..9 = 6-month bands, 10 = month 60


def fit_gt(d, cols):
    X = X_of(d, cols)
    t = d[T].astype(int).values
    idx = np.repeat(np.arange(len(d)), t)
    month = np.concatenate([np.arange(1, ti + 1) for ti in t])
    y = np.concatenate([np.r_[np.zeros(ti - 1), ev] for ti, ev in zip(t, d[E].values)])
    bands = pd.get_dummies(pd.Categorical(band_of(month), categories=range(11)),
                           prefix="b", dtype=float)
    keep = bands.columns[bands.sum() > 0]
    Z = pd.concat([X.iloc[idx].reset_index(drop=True), bands[keep]], axis=1)
    g = sm.GLM(y, Z, family=sm.families.Binomial(sm.families.links.CLogLog())).fit()
    beta = g.params[X.columns]
    gam = np.full(11, -30.0)                      # bands with no events: hazard ~ 0
    for c in keep:
        gam[int(c.split("_")[1])] = g.params[c]
    return dict(beta=beta, gamma=gam, cols=cols, xcols=list(X.columns))


def lp_of(model, d):
    X = X_of(d, model["cols"]).reindex(columns=model["xcols"], fill_value=0.0)
    return X.values @ model["beta"].values


def surv_of(model, d, times):
    """S(t | x) for each row of d at each t in times (months, integers 1-60)."""
    lp = lp_of(model, d)
    months = np.arange(1, 61)
    eta = model["gamma"][band_of(months)][None, :] + lp[:, None]
    cumH = np.cumsum(np.exp(eta), axis=1)          # -log S for cloglog: sum of exp(eta)
    S = np.exp(-cumH)
    return S[:, np.asarray(times) - 1]


def slope_gt(lp, d):
    t = d[T].astype(int).values
    idx = np.repeat(np.arange(len(d)), t)
    month = np.concatenate([np.arange(1, ti + 1) for ti in t])
    y = np.concatenate([np.r_[np.zeros(ti - 1), ev] for ti, ev in zip(t, d[E].values)])
    bands = pd.get_dummies(pd.Categorical(band_of(month), categories=range(11)), prefix="b", dtype=float)
    bands = bands.loc[:, bands.sum() > 0]
    Z = pd.concat([pd.DataFrame({"lp": lp[idx]}), bands], axis=1)
    return sm.GLM(y, Z, family=sm.families.Binomial(sm.families.links.CLogLog())).fit().params["lp"]


# ==========================================================================
# 9.1 Does censoring depend on covariates?
# ==========================================================================
Xc = X_of(df, MODELS["M3_fully_adjusted"])
Xc[T], Xc["cens"] = df[T].values, (1 - df[E]).values
cc = CoxPHFitter().fit(Xc, T, "cens")
p_cens = cc.log_likelihood_ratio_test().p_value
early_cens = ((df[E] == 0) & (df[T] < 60)).sum()
decide("9.1", "Does censoring depend on covariates? (Cox model for censoring, M3 covariates)",
       f"LR test p={p_cens:.3g}; {early_cens} patients censored before month 60, "
       f"{((df[E] == 0) & (df[T] == 60)).sum()} at month 60",
       "Report Harrell's C and Uno's C side by side; treat Uno's C as primary"
       if p_cens < ALPHA else "Harrell's C acceptable",
       "Harrell's C depends on the censoring pattern; Uno's IPCW C is less affected "
       "(it assumes censoring independent of covariates, so neither is perfect)")

# ==========================================================================
# 9.2 Evaluation times
# ==========================================================================
cand = [12, 24, 36, 48, 59]
ok_times = []
for t in cand:
    ev_before = int(((df[T] <= t) & (df[E] == 1)).sum())
    at_risk_after = int((df[T] > t).sum())
    if ev_before >= 20 and at_risk_after >= 20:
        ok_times.append(t)
    decide("9.2", f"Evaluation time {t} months", f"events <= t: {ev_before}; at risk > t: {at_risk_after}",
           "Use" if t in ok_times else "Skip", "Need >= 20 events before and >= 20 at risk after")
TIMES = ok_times
decide("9.2", "Horizon for IPCW metrics (Uno's C, AUC, Brier)",
       "Censoring KM reaches 0 at month 60 (all remaining patients censored there)",
       "Truncate follow-up at 59.5 months for IPCW metrics only",
       "IPCW weights 1/G(t) are undefined where G(t) = 0; all evaluation times are <= 59")

# ==========================================================================
# 9.3 Performance metrics
# ==========================================================================
HORIZON = 59.5   # IPCW metrics need G(t) > 0; everyone still at risk is censored at 60
IBS_GRID = np.arange(24, 60)   # sksurv needs the grid inside every sample's follow-up range;
                               # bootstrap samples can lack the few patients followed < 15 months


def y_trunc(d):
    """Survival outcome truncated at the evaluation horizon (for IPCW metrics only)."""
    t = np.minimum(d[T].values.astype(float), HORIZON)
    e = (d[E].values == 1) & (d[T].values <= HORIZON)
    return Surv.from_arrays(e, t)


def metrics(model, train, test):
    lp = lp_of(model, test)
    y_tr, y_te = y_trunc(train), y_trunc(test)
    out = {"Harrell_C": concordance_index(test[T], -lp, test[E])}
    out["Uno_C_tau59"] = concordance_index_ipcw(y_tr, y_te, lp, tau=59)[0]
    risk_t = 1 - surv_of(model, test, TIMES)
    for k, t in enumerate(TIMES):
        out[f"AUC_{t}"] = cumulative_dynamic_auc(y_tr, y_te, risk_t[:, k], [t])[0][0]
    out["IBS_24_59"] = integrated_brier_score(y_tr, y_te, surv_of(model, test, IBS_GRID), IBS_GRID)
    # calibration slope: regress the outcome on the linear predictor with the SAME
    # grouped-time likelihood (a Cox-Efron refit would shrink it because of the ties)
    out["calibration_slope"] = slope_gt(lp, test)
    return out


fits = {m: fit_gt(df, cols) for m, cols in MODELS.items()}
apparent = {m: metrics(f, df, df) for m, f in fits.items()}

# Null model reference for the Brier score (no covariates: KM)
km_all = KaplanMeierFitter().fit(df[T], df[E])
y_all = y_trunc(df)
ibs_null = integrated_brier_score(y_all, y_all,
                                  np.tile(km_all.survival_function_at_times(IBS_GRID).values, (len(df), 1)),
                                  IBS_GRID)

# ==========================================================================
# 9.5 Bootstrap optimism correction
# ==========================================================================
t0 = time.time()
opt = {m: [] for m in MODELS}
n = len(df)
for b in range(B):
    bs = df.iloc[rng.integers(0, n, n)].reset_index(drop=True)
    for m, cols in MODELS.items():
        f = fit_gt(bs, cols)          # no silent skipping: a failing resample stops the run
        a, t_ = metrics(f, bs, bs), metrics(f, bs, df)
        opt[m].append({k: a[k] - t_[k] for k in a})
elapsed = time.time() - t0

rows = []
for m in MODELS:
    o = pd.DataFrame(opt[m])
    for k, v in apparent[m].items():
        rows.append(dict(model=m, metric=k, apparent=v, optimism=o[k].mean(),
                         corrected=v - o[k].mean(), n_boot=len(o)))
perf = pd.DataFrame(rows)
perf.round(4).to_csv(OUT / "performance.csv", index=False)
p3 = perf[perf.model == "M3_fully_adjusted"].set_index("metric")
decide("9.5", f"Bootstrap optimism correction (B={B}, {elapsed / 60:.1f} min)",
       "; ".join(f"{k}: {r.apparent:.3f} -> {r.corrected:.3f}" for k, r in p3.iterrows()),
       "Little optimism: M3 is not overfitted" if abs(p3.loc["Uno_C_tau59", "optimism"]) < .02
       and p3.loc["calibration_slope", "corrected"] > .9 else
       "Meaningful optimism: shrink coefficients or simplify",
       "Corrected slope >= 0.9 and C optimism < 0.02 are conventional thresholds")
decide("9.3", "Integrated Brier score (24-59 months) vs null (KM) model",
       f"null {ibs_null:.4f}; " + "; ".join(
           f"{m.split('_')[0]} {perf[(perf.model == m) & (perf.metric == 'IBS_24_59')].corrected.iloc[0]:.4f}"
           for m in MODELS),
       "Report IBS with the null reference", "IBS is only interpretable relative to the null model")
for a, b_ in [("M1_crude", "M2_age_adjusted"), ("M2_age_adjusted", "M3_fully_adjusted")]:
    ca = perf[(perf.model == a) & (perf.metric == "Uno_C_tau59")].corrected.iloc[0]
    cb = perf[(perf.model == b_) & (perf.metric == "Uno_C_tau59")].corrected.iloc[0]
    decide("9.3", f"Added discrimination {a} -> {b_} (corrected Uno's C)",
           f"{ca:.3f} -> {cb:.3f} ({cb - ca:+.3f})", "Reported",
           "How much the extra covariates add beyond subtype")

# ==========================================================================
# 9.4 Calibration by risk quintile at 36 and 59 months (M3)
# ==========================================================================
cal_rows = []
m3 = fits["M3_fully_adjusted"]
CAL_T = [t for t in [36, 59] if t in TIMES]
for t in CAL_T:
    pred = surv_of(m3, df, [t])[:, 0]
    q = pd.qcut(-pred, 5, labels=False, duplicates="drop")   # 0 = lowest risk
    for g in sorted(np.unique(q)):
        d = df[q == g]
        km = KaplanMeierFitter().fit(d[T], d[E])
        s = km.survival_function_at_times(t).values[0]
        ci = km.confidence_interval_.loc[:t].iloc[-1].values
        cal_rows.append(dict(month=t, quintile=g + 1, n=len(d), events=int(d[E].sum()),
                             predicted_S=pred[q == g].mean(), observed_S=s,
                             obs_ci_low=ci[0], obs_ci_high=ci[1]))
cal = pd.DataFrame(cal_rows)
cal.round(4).to_csv(OUT / "calibration_M3.csv", index=False)
for t in CAL_T:
    c = cal[cal.month == t]
    inside = ((c.predicted_S >= c.obs_ci_low) & (c.predicted_S <= c.obs_ci_high)).sum()
    decide("9.4", f"Calibration of M3 at {t} months (risk quintiles)",
           f"max |pred - obs| = {np.abs(c.predicted_S - c.observed_S).max():.3f}; "
           f"{inside}/{len(c)} predictions inside the KM 95% CI",
           "Well calibrated" if inside >= len(c) - 1 else "Miscalibrated in some groups",
           "Predicted vs observed metastasis-free probability by quintile of predicted risk")

# ==========================================================================
# Figures
# ==========================================================================
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
pal = {"M1_crude": "#9c9c9c", "M2_age_adjusted": "#f47230", "M3_fully_adjusted": "#257de0"}
fig, axs = plt.subplots(1, 1 + len(CAL_T), figsize=(4.2 * (1 + len(CAL_T)), 3.9))
for m in MODELS:
    pr = perf[(perf.model == m) & perf.metric.str.startswith("AUC_")]
    tt = [int(x.split("_")[1]) for x in pr.metric]
    axs[0].plot(tt, pr.corrected, marker="o", color=pal[m], lw=2, ms=6, label=m.replace("_", " "))
axs[0].axhline(.5, color="#666666", lw=.8, ls=":")
axs[0].set(xlabel="Months", ylabel="Time-dependent AUC (optimism-corrected)",
           title="Discrimination over time", ylim=(.45, 1), xticks=TIMES)
axs[0].legend(frameon=False, fontsize=8, loc="lower left")
for a, t in zip(axs[1:], CAL_T):
    c = cal[cal.month == t]
    a.plot([0, 1], [0, 1], color="#666666", ls="--", lw=1)
    a.errorbar(c.predicted_S, c.observed_S, yerr=[c.observed_S - c.obs_ci_low,
               c.obs_ci_high - c.observed_S], fmt="o", color="#257de0", ms=7, elinewidth=1.4)
    a.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Predicted metastasis-free probability",
          ylabel="Observed (Kaplan-Meier)", title=f"M3 calibration at {t} months (risk quintiles)")
fig.tight_layout()
fig.savefig(OUT / "fig1_discrimination_calibration.png", dpi=300)

pd.DataFrame(decisions).to_csv(OUT / "decision_log.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 220)
print(perf.round(3).to_string(index=False))
print("\n", cal.round(3).to_string(index=False))
print("\n", pd.DataFrame(decisions)[["step", "check", "result", "decision"]].to_string(index=False))
