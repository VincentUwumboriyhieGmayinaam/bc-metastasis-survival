"""
STAGE 8 - PARAMETRIC AND INTERVAL-CENSORED MODELS (robustness of the subtype effect)

Why: Stage 7 chose a grouped-time PH model because 95 of 223 events are recorded at
month 60. Stage 8 asks whether the subtype conclusion depends on that choice.

Decision path:
  8.1 Which distribution fits?  Linearised KM plots by subtype (months < 60):
        Weibull      : log(-log S)        vs log t  linear
        log-normal   : probit(1 - S)      vs log t  linear
        log-logistic : log((1 - S) / S)   vs log t  linear
      + AIC of AFT models (M3 covariates)  -> best distribution
  8.2 Fit AFT models (right-censored) -> time ratios (TR < 1 = metastasis sooner)
  8.3 Interval-censored AFT: month-60 events treated as "detected at the 60-month visit,
      occurred after the previous visit". Visit spacing unknown, so two scenarios:
      window (54, 60] and (48, 60]. Events before 60 kept as exact.
  8.4 Compare subtype effects across all estimators (stable direction and size?)
  Flexible parametric (Royston-Parmar) models are fitted in R: 08b_flexible_parametric.R

Input   : data/clean/bc_model.csv, outputs/stage4/model_specification.json
Outputs : outputs/stage8/aft_model_comparison.csv, aft_time_ratios.csv,
          linearity_checks.csv, decision_log.csv, fig1_linearised_km.png, fig2_aft_fit.png
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import (KaplanMeierFitter, LogLogisticAFTFitter, LogNormalAFTFitter,
                       WeibullAFTFitter)
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "stage8"
OUT.mkdir(parents=True, exist_ok=True)
T, E = "time_months", "event_metastasis"
spec = json.loads((ROOT / "outputs" / "stage4" / "model_specification.json").read_text())
GROUPS = ["HR+/HER2-", "HER2+", "Triple negative"]
COLORS = {"HR+/HER2-": "#257de0", "HER2+": "#f47230", "Triple negative": "#00b894"}
LEVELS = {"subtype": GROUPS, "stage_grp": ["0-II", "III"], "node_grp": ["N0-1", "N2", "N3"],
          "histology_grp": ["IDC", "Non-IDC"], "ethnicity": ["Akan", "Ewe", "Ga/Adangbe", "Other"]}
df = pd.read_csv(ROOT / "data" / "clean" / "bc_model.csv")
for c, lv in LEVELS.items():
    df[c] = pd.Categorical(df[c], categories=lv)
decisions = []


def decide(step, check, result, decision, reason):
    decisions.append(dict(step=step, check=check, result=result,
                          decision=decision, reason=reason))


# ==========================================================================
# 8.1 Linearised KM plots: which distribution is plausible?
# ==========================================================================
TRANSFORMS = {
    "Weibull": lambda s: np.log(-np.log(s)),
    "Log-normal": lambda s: stats.norm.ppf(1 - s),
    "Log-logistic": lambda s: np.log((1 - s) / s),
}
lin_rows, curves = [], {}
for g in GROUPS:
    d = df[df.subtype == g]
    sf = KaplanMeierFitter().fit(d[T], d[E]).survival_function_.iloc[:, 0]
    sf = sf[(sf.index > 0) & (sf.index < 60) & (sf < 1) & (sf > 0)]
    curves[g] = sf
    for name, f in TRANSFORMS.items():
        x, y = np.log(sf.index.values), f(sf.values)
        r = stats.linregress(x, y)
        lin_rows.append(dict(subtype=g, distribution=name, n_points=len(x),
                             r_squared=r.rvalue ** 2, slope=r.slope))
lin = pd.DataFrame(lin_rows)
lin.round(4).to_csv(OUT / "linearity_checks.csv", index=False)
mean_r2 = lin.groupby("distribution").r_squared.mean().sort_values(ascending=False)
w_slopes = lin[lin.distribution == "Weibull"].set_index("subtype").slope
decide("8.1", "Linearity of transformed KM (months < 60), mean R^2 over subtypes",
       "; ".join(f"{k}: {v:.3f}" for k, v in mean_r2.items()),
       f"Graphically best: {mean_r2.index[0]}", "The most linear transform suggests the best "
       "distribution; parallel lines would also support proportional hazards (Weibull) or "
       "proportional odds (log-logistic)")
decide("8.1", "Weibull plot slopes by subtype (equal slopes = PH under Weibull)",
       "; ".join(f"{g}: {s:.2f}" for g, s in w_slopes.items()),
       "Slopes differ" if w_slopes.max() / w_slopes.min() > 1.5 else "Slopes similar",
       "Unequal shape by subtype means a single-shape model is an approximation")

# ==========================================================================
# 8.2 Right-censored AFT models (M3 and M2 covariates)
# ==========================================================================
def design(cols):
    X = pd.get_dummies(df[[c for c in cols if c != "age"]], drop_first=True, dtype=float)
    if "age" in cols:
        X["age"] = df.age.astype(float)
    return X


FITTERS = {"Weibull": WeibullAFTFitter, "Log-normal": LogNormalAFTFitter,
           "Log-logistic": LogLogisticAFTFitter}
SCALE_PARAM = {"Weibull": "lambda_", "Log-normal": "mu_", "Log-logistic": "alpha_"}
comp, tr_rows, fitted = [], [], {}
for mname in ["M2_age_adjusted", "M3_fully_adjusted"]:
    X = design(spec["models"][mname])
    for dname, F in FITTERS.items():
        data = X.assign(**{T: df[T].values, E: df[E].values})
        m = F().fit(data, T, E)
        fitted[(mname, dname, "right-censored")] = (m, data)
        comp.append(dict(model=mname, distribution=dname, data="right-censored",
                         loglik=m.log_likelihood_, AIC=m.AIC_, n_params=len(m.params_)))
        s = m.summary.loc[SCALE_PARAM[dname]]
        for term in [t for t in s.index if t.startswith("subtype")]:
            tr_rows.append(dict(model=mname, distribution=dname, data="right-censored",
                                term=term, time_ratio=np.exp(s.loc[term, "coef"]),
                                ci_low=np.exp(s.loc[term, "coef lower 95%"]),
                                ci_high=np.exp(s.loc[term, "coef upper 95%"]),
                                p=s.loc[term, "p"]))

# ==========================================================================
# 8.3 Interval-censored AFT: month-60 events occurred in (60 - w, 60]
# ==========================================================================
WINDOWS = [6, 12]
for w in WINDOWS:
    lower = np.where(df[E] == 1, np.where(df[T] == 60, 60 - w, df[T]), df[T]).astype(float)
    upper = np.where(df[E] == 1, df[T], np.inf).astype(float)
    for mname in ["M2_age_adjusted", "M3_fully_adjusted"]:
        X = design(spec["models"][mname])
        data = X.assign(lo=lower, hi=upper)
        for dname, F in FITTERS.items():
            m = F().fit_interval_censoring(data, "lo", "hi")
            label = f"interval-censored ({60 - w},60]"
            fitted[(mname, dname, label)] = (m, data)
            comp.append(dict(model=mname, distribution=dname, data=label,
                             loglik=m.log_likelihood_, AIC=m.AIC_, n_params=len(m.params_)))
            s = m.summary.loc[SCALE_PARAM[dname]]
            for term in [t for t in s.index if t.startswith("subtype")]:
                tr_rows.append(dict(model=mname, distribution=dname, data=label, term=term,
                                    time_ratio=np.exp(s.loc[term, "coef"]),
                                    ci_low=np.exp(s.loc[term, "coef lower 95%"]),
                                    ci_high=np.exp(s.loc[term, "coef upper 95%"]),
                                    p=s.loc[term, "p"]))
comp = pd.DataFrame(comp)
comp["delta_AIC"] = comp.groupby(["model", "data"]).AIC.transform(lambda a: a - a.min())
comp.round(2).to_csv(OUT / "aft_model_comparison.csv", index=False)
tr = pd.DataFrame(tr_rows)
tr.round(4).to_csv(OUT / "aft_time_ratios.csv", index=False)

for data_kind in comp.data.unique():
    c = comp[(comp.model == "M3_fully_adjusted") & (comp.data == data_kind)].sort_values("AIC")
    decide("8.2" if data_kind == "right-censored" else "8.3",
           f"AIC of AFT distributions, M3, {data_kind}",
           "; ".join(f"{r.distribution}: {r.AIC:.1f} (dAIC {r.delta_AIC:.1f})" for r in c.itertuples()),
           f"Best: {c.iloc[0].distribution}" + (" (clear)" if c.iloc[1].delta_AIC > 4 else
                                                " (others within 4 AIC: similar support)"),
           "AIC difference > 4 = meaningfully better fit")
BEST = comp[(comp.model == "M3_fully_adjusted") & (comp.data == "right-censored")] \
    .sort_values("AIC").iloc[0].distribution

# Does the best AFT reproduce the KM curves? (mean absolute deviation by subtype, M1-style)
dev_rows = []
for dname in FITTERS:
    sub = pd.get_dummies(df[["subtype"]], drop_first=True, dtype=float)
    m = FITTERS[dname]().fit(sub.assign(**{T: df[T].values, E: df[E].values}), T, E)
    for g in GROUPS:
        x = pd.DataFrame([{c: float(c == f"subtype_{g}") for c in sub.columns}])
        grid = np.arange(1, 60)
        pred = m.predict_survival_function(x, times=grid).values[:, 0]
        km = KaplanMeierFitter().fit(df[df.subtype == g][T], df[df.subtype == g][E])
        obs = km.survival_function_at_times(grid).values
        dev_rows.append(dict(distribution=dname, subtype=g,
                             mean_abs_dev_1_59=np.mean(np.abs(pred - obs)),
                             max_abs_dev_1_59=np.max(np.abs(pred - obs)),
                             S60_model=m.predict_survival_function(x, times=[60]).values[0, 0],
                             S60_KM=km.survival_function_at_times(60).values[0]))
dev = pd.DataFrame(dev_rows)
dev.round(4).to_csv(OUT / "aft_vs_km_deviation.csv", index=False)
worst = dev.groupby("distribution").max_abs_dev_1_59.max()
decide("8.2", "Calibration of subtype-only AFT vs KM (months 1-59)",
       "; ".join(f"{k}: max |S_model - S_KM| = {v:.3f}" for k, v in worst.items()),
       "Parametric curves acceptable" if worst.min() < .10 else
       "No single distribution reproduces KM: use AFT only as a robustness check",
       "The month-60 cliff cannot be produced by a smooth distribution")

# Weibull AFT is also a PH model: HR = exp(-rho * beta). Compare with Stage 7 grouped-time HRs.
wb_rows = []
for (mname, dname, data_kind), (m, _) in fitted.items():
    if dname != "Weibull" or mname != "M3_fully_adjusted":
        continue
    rho = np.exp(m.params_.loc[("rho_", "Intercept")])
    for term in ["subtype_HER2+", "subtype_Triple negative"]:
        b = m.params_.loc[("lambda_", term)]
        se = m.standard_errors_.loc[("lambda_", term)]
        wb_rows.append(dict(data=data_kind, term=term, rho=rho, HR=np.exp(-rho * b),
                            ci_low=np.exp(-rho * (b + 1.96 * se)),
                            ci_high=np.exp(-rho * (b - 1.96 * se))))
wb = pd.DataFrame(wb_rows)
wb.round(4).to_csv(OUT / "weibull_implied_hr_M3.csv", index=False)
gt = pd.read_csv(ROOT / "outputs" / "stage7" / "discrete_time_vs_cox.csv")
gt = gt[gt.model == "M3_fully_adjusted"].set_index("term").HR_discrete
decide("8.4", "Weibull-implied HR (M3) vs Stage 7 grouped-time HR",
       "; ".join(f"{r.data} {r.term.replace('subtype_', '')}: {r.HR:.2f} "
                 f"({r.ci_low:.2f}-{r.ci_high:.2f})" for r in wb.itertuples()) +
       f" | grouped-time: HER2+ {gt['subtype_HER2+']:.2f}, TNBC {gt['subtype_Triple negative']:.2f}",
       "Consistent with grouped-time estimates" if
       (abs(np.log(wb.groupby("term").HR.mean() / gt)) < np.log(1.25)).all()
       else "Differs from grouped-time by > 25%: report range",
       "Two different likelihoods reaching similar HRs supports the Stage 7 primary estimate "
       "(CI ignores uncertainty in rho: approximate)")

# ==========================================================================
# 8.4 Stability of the subtype effect across estimators
# ==========================================================================
m3 = tr[tr.model == "M3_fully_adjusted"]
same_dir = (m3.time_ratio < 1).all()
decide("8.4", "Direction of subtype effect, all M3 AFT fits (3 distributions x 3 data versions)",
       f"time ratios range HER2+ {m3[m3.term == 'subtype_HER2+'].time_ratio.min():.2f}-"
       f"{m3[m3.term == 'subtype_HER2+'].time_ratio.max():.2f}; TNBC "
       f"{m3[m3.term == 'subtype_Triple negative'].time_ratio.min():.2f}-"
       f"{m3[m3.term == 'subtype_Triple negative'].time_ratio.max():.2f}",
       "ROBUST: all show shorter metastasis-free time" if same_dir else "Not robust: inspect",
       "Agreement across distributions and censoring assumptions = the finding does not "
       "depend on how month-60 events are handled")

# ==========================================================================
# Figures
# ==========================================================================
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for a, (name, f) in zip(axs, TRANSFORMS.items()):
    for g in GROUPS:
        sf = curves[g]
        a.step(np.log(sf.index), f(sf.values), where="post", color=COLORS[g], lw=2, label=g)
    a.set(title=f"{name} (mean R² {mean_r2[name]:.3f})", xlabel="log(months)")
axs[0].set_ylabel("Transformed KM estimate")
axs[0].legend(frameon=False, fontsize=8)
fig.suptitle("Linearised Kaplan-Meier plots (months < 60): straight lines support the distribution",
             fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig1_linearised_km.png", dpi=300)

fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
sub = pd.get_dummies(df[["subtype"]], drop_first=True, dtype=float)
grid = np.linspace(0, 60, 241)
for a, dname in zip(axs, FITTERS):
    m = FITTERS[dname]().fit(sub.assign(**{T: df[T].values, E: df[E].values}), T, E)
    for g in GROUPS:
        km = KaplanMeierFitter().fit(df[df.subtype == g][T], df[df.subtype == g][E])
        a.step(km.survival_function_.index, km.survival_function_.iloc[:, 0], where="post",
               color=COLORS[g], lw=1.5, alpha=.5)
        x = pd.DataFrame([{c: float(c == f"subtype_{g}") for c in sub.columns}])
        a.plot(grid, m.predict_survival_function(x, times=grid).values[:, 0], color=COLORS[g],
               lw=2, ls="--", label=g)
    a.set(title=f"{dname} AFT (dashed) vs KM (solid)", xlabel="Months",
          xticks=range(0, 61, 12), ylim=(0, 1.02))
axs[0].set_ylabel("Metastasis-free probability")
axs[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "fig2_aft_fit.png", dpi=300)

pd.DataFrame(decisions).to_csv(OUT / "decision_log.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 200)
print(lin.round(3).to_string(index=False))
print("\n", comp.round(1).to_string(index=False))
print("\n", tr[tr.model == "M3_fully_adjusted"].round(3).to_string(index=False))
print("\n", dev.round(3).to_string(index=False))
print("\n", wb.round(3).to_string(index=False))
print("\n", pd.DataFrame(decisions)[["step", "check", "result", "decision"]].to_string(index=False))
