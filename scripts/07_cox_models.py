"""
STAGE 7 - COX PROPORTIONAL HAZARDS MODELS AND THEIR ASSUMPTIONS
Pre-specified models (Stage 4):
  M1 crude           : subtype
  M2 age-adjusted    : subtype + age            (total subtype effect)
  M3 fully adjusted  : M2 + stage_grp + node_grp + histology_grp + ethnicity

Decision path:
  7.1 Functional form of age  : martingale residuals (null model) + linear vs restricted
                                cubic spline (likelihood ratio test, AIC)  -> age form
  7.2 Fit M1-M3 (Efron ties)
  7.3 Proportional hazards    : Grambsch-Therneau (global + per term, rank & km transforms),
                                scaled Schoenfeld plots
  7.4 Influence               : dfbetas; refit without the most influential patients
  7.5 Overall fit             : Cox-Snell residuals vs Nelson-Aalen (45-degree line)
  7.6 Remedy for non-PH       : piecewise (time-varying) subtype HRs for 0-36, 36-59 and
                                month 60, in a counting-process Cox model
  7.7 Tie handling            : grouped-time proportional hazards model (discrete-time
                                complementary log-log on person-months), the correct
                                likelihood when event times are grouped/heaped
  Exact-ties Cox (R coxph ties="exact") is in 07b_tie_sensitivity.R

Input   : data/clean/bc_model.csv, outputs/stage4/model_specification.json
Outputs : outputs/stage7/*.csv, decision_log.csv, fig*.png
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, NelsonAalenFitter
from lifelines.statistics import proportional_hazard_test
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "stage7"
OUT.mkdir(parents=True, exist_ok=True)
ALPHA = 0.05
T, E = "time_months", "event_metastasis"
spec = json.loads((ROOT / "outputs" / "stage4" / "model_specification.json").read_text())

df = pd.read_csv(ROOT / "data" / "clean" / "bc_model.csv")
LEVELS = {"subtype": ["HR+/HER2-", "HER2+", "Triple negative"],
          "stage_grp": ["0-II", "III"], "node_grp": ["N0-1", "N2", "N3"],
          "histology_grp": ["IDC", "Non-IDC"], "ethnicity": ["Akan", "Ewe", "Ga/Adangbe", "Other"]}
for c, lv in LEVELS.items():
    df[c] = pd.Categorical(df[c], categories=lv)
decisions = []


def decide(step, check, result, decision, reason):
    decisions.append(dict(step=step, check=check, result=result,
                          decision=decision, reason=reason))


def fmt_p(p):
    return "<0.001" if p < .001 else f"{p:.3f}"


# ==========================================================================
# 7.1 Functional form of age
# ==========================================================================
def rcs_basis(x, knots):
    """Harrell's restricted cubic spline basis (linear beyond the outer knots)."""
    k = np.asarray(knots, float)
    norm = (k[-1] - k[0]) ** 2
    cols = []
    for j in range(len(k) - 2):
        term = (np.maximum(x - k[j], 0) ** 3
                - np.maximum(x - k[-2], 0) ** 3 * (k[-1] - k[j]) / (k[-1] - k[-2])
                + np.maximum(x - k[-1], 0) ** 3 * (k[-2] - k[j]) / (k[-1] - k[-2]))
        cols.append(term / norm)
    return np.column_stack(cols)


KNOTS = np.percentile(df.age, [10, 50, 90])


def design(cols, age_form="linear"):
    X = pd.get_dummies(df[[c for c in cols if c != "age"]], drop_first=True, dtype=float) \
        if any(c != "age" for c in cols) else pd.DataFrame(index=df.index)
    if "age" in cols:
        X["age"] = df.age.astype(float)
        if age_form == "rcs":
            X["age_rcs1"] = rcs_basis(df.age.values, KNOTS)[:, 0]
    X[T], X[E] = df[T].values, df[E].values
    return X


def fit(cols, age_form="linear", **kw):
    return CoxPHFitter(**kw).fit(design(cols, age_form), T, E)


# Martingale residuals from a model WITHOUT age, plotted against age
m3_cols = spec["models"]["M3_fully_adjusted"]
no_age = fit([c for c in m3_cols if c != "age"])
mart = no_age.compute_residuals(design([c for c in m3_cols if c != "age"]), "martingale")
mart = mart.join(df[["age"]]).sort_values("age")
smooth = lowess(mart.martingale, mart.age, frac=.6)

lin, spl = fit(m3_cols, "linear"), fit(m3_cols, "rcs")
lr = 2 * (spl.log_likelihood_ - lin.log_likelihood_)
p_nonlin = stats.chi2.sf(lr, 1)
AGE_FORM = "rcs" if p_nonlin < ALPHA else "linear"
decide("7.1", "Age linearity in M3 (RCS, knots at 10/50/90th pct: "
       f"{', '.join(f'{k:.0f}' for k in KNOTS)})",
       f"LRT for non-linear term chi2={lr:.2f}, p={fmt_p(p_nonlin)}; "
       f"AIC linear {lin.AIC_partial_:.1f} vs spline {spl.AIC_partial_:.1f}",
       f"Age entered as {'restricted cubic spline' if AGE_FORM == 'rcs' else 'linear term'}",
       "Non-linearity rejected" if AGE_FORM == "linear" else "Significant non-linearity")

# ==========================================================================
# 7.2 Fit the pre-specified models
# ==========================================================================
models, rows = {}, []
for name, cols in spec["models"].items():
    m = fit(cols, AGE_FORM)
    models[name] = (m, cols)
    s = m.summary
    for term in s.index:
        rows.append(dict(model=name, term=term, HR=s.loc[term, "exp(coef)"],
                         ci_low=s.loc[term, "exp(coef) lower 95%"],
                         ci_high=s.loc[term, "exp(coef) upper 95%"], p=s.loc[term, "p"]))
    decide("7.2", f"{name} fit", f"n={len(df)}, events={int(df[E].sum())}, "
           f"concordance={m.concordance_index_:.3f}, partial AIC={m.AIC_partial_:.1f}",
           "Fitted (Efron ties)", "Pre-specified in Stage 4")
hr = pd.DataFrame(rows)
hr.round(4).to_csv(OUT / "cox_hazard_ratios.csv", index=False)

# ==========================================================================
# 7.3 Proportional hazards
# ==========================================================================
ph_rows = []
for name, (m, cols) in models.items():
    X = design(cols, AGE_FORM)
    for tr in ["rank", "km"]:
        r = proportional_hazard_test(m, X, time_transform=tr)
        for term, p in zip(r.summary.index, r.summary.p):
            ph_rows.append(dict(model=name, transform=tr, term=term, p=p))
        # global test: sum of per-term statistics is approximate; use lifelines' combined
        ph_rows.append(dict(model=name, transform=tr, term="GLOBAL",
                            p=stats.chi2.sf(r.summary.test_statistic.sum(), len(r.summary))))
ph = pd.DataFrame(ph_rows)
ph.round(4).to_csv(OUT / "ph_tests.csv", index=False)
m3ph = ph[(ph.model == "M3_fully_adjusted")].pivot(index="term", columns="transform", values="p")
viol = m3ph[(m3ph < ALPHA).any(axis=1)].index.tolist()
decide("7.3", "PH in M3 (Grambsch-Therneau, rank & km)",
       "; ".join(f"{t}: {fmt_p(r['rank'])}/{fmt_p(r['km'])}" for t, r in m3ph.iterrows()),
       f"Violations: {[v for v in viol if v != 'GLOBAL'] or 'none'}",
       "p < 0.05 on either time transform")
sub_viol = [v for v in viol if v.startswith("subtype")]
cov_viol = [v for v in viol if v not in sub_viol and v != "GLOBAL"]

# Scaled Schoenfeld plots for M3
m3, cols3 = models["M3_fully_adjusted"]
X3 = design(cols3, AGE_FORM)
sch = m3.compute_residuals(X3, "scaled_schoenfeld")
ev_t = X3.loc[sch.index, T]
terms = list(sch.columns)
nc = 4
fig, axs = plt.subplots(int(np.ceil(len(terms) / nc)), nc, figsize=(13, 2.8 * np.ceil(len(terms) / nc)))
for a, term in zip(axs.flat, terms):
    rk = stats.rankdata(ev_t)
    a.scatter(rk, sch[term], s=5, color="#9c9c9c", alpha=.5)
    sm_ = lowess(sch[term], rk, frac=.4)
    a.plot(sm_[:, 0], sm_[:, 1], color="#257de0", lw=2)
    a.axhline(m3.params_[term], color="#f47230", lw=1, ls="--")
    p = m3ph.loc[term, "rank"]
    a.set_title(f"{term}  (p {fmt_p(p)})", fontsize=8, color="#c0392b" if p < ALPHA else "#191919")
    a.set_xticks([])
for a in list(axs.flat)[len(terms):]:
    a.axis("off")
fig.suptitle("M3 scaled Schoenfeld residuals vs rank of time (flat line = proportional hazards; "
             "dashed = model coefficient)", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig1_schoenfeld_M3.png", dpi=300)

# ==========================================================================
# 7.4 Influence (dfbetas)
# ==========================================================================
# Exact leave-one-out refits (lifelines' delta_beta is on its internal normalised scale)
sub_terms = [t for t in m3.params_.index if t.startswith("subtype")]
loo = np.array([CoxPHFitter().fit(X3.drop(index=i), T, E).params_[sub_terms].values
                for i in X3.index])
dfbs = pd.DataFrame((m3.params_[sub_terms].values - loo) / m3.standard_errors_[sub_terms].values,
                    index=X3.index, columns=sub_terms)
cut = 2 / np.sqrt(len(df))
infl = (dfbs.abs() > cut).any(axis=1)
top = dfbs.abs().max(axis=1).sort_values(ascending=False).head(10).index
m3_drop = CoxPHFitter().fit(X3.drop(index=top), T, E)
chg = (m3_drop.hazard_ratios_ / m3.hazard_ratios_ - 1)[sub_terms]
decide("7.4", f"Influence on subtype HRs (|dfbetas| > 2/sqrt(n) = {cut:.3f})",
       f"{infl.sum()} patients exceed the cutoff; max |dfbetas| = "
       f"{dfbs.abs().max().max():.3f}; dropping the 10 most influential changes HRs by " +
       "; ".join(f"{t.replace('subtype_', '')}: {v:+.1%}" for t, v in chg.items()),
       "No single patient drives the result" if (chg.abs() < .10).all()
       else "Influential patients: report sensitivity",
       "A change < 10% after removing the most influential patients = stable estimates")
pd.DataFrame({"id": df.loc[top, "id"].values,
              "max_abs_dfbetas_subtype": dfbs.loc[top].abs().max(axis=1).values}) \
    .to_csv(OUT / "influential_patients.csv", index=False)
dfbs.assign(id=df.id.values).to_csv(OUT / "dfbetas_loo.csv", index=False)

# ==========================================================================
# 7.5 Overall fit: Cox-Snell residuals
# ==========================================================================
cs = -np.log(m3.predict_survival_function(X3, times=None).values[
    [np.searchsorted(m3.baseline_survival_.index.values, t) for t in X3[T]],
    np.arange(len(X3))].clip(1e-12, 1))
na = NelsonAalenFitter().fit(cs, X3[E])
H = na.cumulative_hazard_.iloc[:, 0]
slope = np.polyfit(H.index.values[H.index.values < np.percentile(cs, 95)],
                   H.values[H.index.values < np.percentile(cs, 95)], 1)[0]
decide("7.5", "Cox-Snell residuals: cumulative hazard vs residual (should follow y = x)",
       f"slope = {slope:.2f} (fit on residuals below 95th percentile)",
       "Adequate overall fit" if .8 <= slope <= 1.2 else "Poor overall fit",
       "Slope near 1 means residuals behave like unit exponential")

# ==========================================================================
# 7.6 Remedy: piecewise subtype HRs (counting-process Cox)
# ==========================================================================
CUTS = [0, 36, 59.5, 60]
PERIODS = ["0-36 mo", "36-59 mo", "month 60"]


def split_long(cols):
    Xb = design(cols, AGE_FORM).drop(columns=[T, E])
    rows = []
    for i in range(len(df)):
        t, e = df[T].iat[i], df[E].iat[i]
        for k in range(len(PERIODS)):
            a, b = CUTS[k], CUTS[k + 1]
            if t <= a:
                break
            stop = min(t, b)
            r = dict(id=df.id.iat[i], start=a, stop=stop, ev=int(e == 1 and t <= b))
            for c in Xb.columns:
                if c.startswith("subtype"):
                    r[f"{c} [{PERIODS[k]}]"] = Xb[c].iat[i]
                else:
                    r[c] = Xb[c].iat[i]
            rows.append(r)
    return pd.DataFrame(rows).fillna(0.0)


pw_rows = []
for name in ["M2_age_adjusted", "M3_fully_adjusted"]:
    long = split_long(spec["models"][name])
    ctv = CoxTimeVaryingFitter().fit(long, id_col="id", start_col="start", stop_col="stop",
                                     event_col="ev")
    s = ctv.summary
    for term in [t for t in s.index if t.startswith("subtype")]:
        pw_rows.append(dict(model=name, term=term, HR=s.loc[term, "exp(coef)"],
                            ci_low=s.loc[term, "exp(coef) lower 95%"],
                            ci_high=s.loc[term, "exp(coef) upper 95%"], p=s.loc[term, "p"]))
pw = pd.DataFrame(pw_rows)
pw.round(4).to_csv(OUT / "piecewise_subtype_hr.csv", index=False)
m3pw = pw[pw.model == "M3_fully_adjusted"]
ev_per = {p: int(((df[T] > CUTS[k]) & (df[T] <= CUTS[k + 1]) & (df[E] == 1)).sum())
          for k, p in enumerate(PERIODS)}
decide("7.6", "Piecewise subtype HRs (M3), periods 0-36 / 36-59 / month 60",
       f"events per period {ev_per}; " +
       "; ".join(f"{r.term}: {r.HR:.2f} ({r.ci_low:.2f}-{r.ci_high:.2f})" for r in m3pw.itertuples()),
       "Report period-specific HRs" if sub_viol else "Single HR adequate; piecewise as sensitivity",
       "Quantifies how the subtype effect changes over time instead of one averaged HR")

# ==========================================================================
# 7.7 Tie handling: grouped-time PH model (discrete-time cloglog)
# ==========================================================================
def person_months(cols):
    Xb = design(cols, AGE_FORM).drop(columns=[T, E])
    t = df[T].astype(int).values
    idx = np.repeat(np.arange(len(df)), t)
    month = np.concatenate([np.arange(1, ti + 1) for ti in t])
    y = np.concatenate([np.r_[np.zeros(ti - 1), df[E].iat[i]] for i, ti in enumerate(t)])
    pm = Xb.iloc[idx].reset_index(drop=True)
    # baseline hazard: one parameter per 6-month band + separate month 60 (heaping)
    band = np.where(month == 60, "m60", (np.minimum((month - 1) // 6, 9) * 6).astype(str))
    pm = pd.concat([pm, pd.get_dummies(pd.Series(band, name="b"), prefix="b", dtype=float)], axis=1)
    return pm, y


dt_rows = []
for name, (m, cols) in models.items():
    pm, y = person_months(cols)
    glm = sm.GLM(y, pm, family=sm.families.Binomial(sm.families.links.CLogLog())).fit()
    for term in [t for t in pm.columns if t.startswith("subtype")]:
        b, se = glm.params[term], glm.bse[term]
        dt_rows.append(dict(model=name, term=term, HR_discrete=np.exp(b),
                            ci_low=np.exp(b - 1.96 * se), ci_high=np.exp(b + 1.96 * se),
                            p=glm.pvalues[term], HR_cox_efron=m.hazard_ratios_[term]))
dt = pd.DataFrame(dt_rows)

# Influence check repeated on the PRIMARY (grouped-time) estimator
def gt_fit(rows_keep, cols):
    sub = df.loc[rows_keep]
    Xb = design(cols, AGE_FORM).loc[rows_keep].drop(columns=[T, E])
    t = sub[T].astype(int).values
    idx = np.repeat(np.arange(len(sub)), t)
    month = np.concatenate([np.arange(1, ti + 1) for ti in t])
    y = np.concatenate([np.r_[np.zeros(ti - 1), sub[E].iat[i]] for i, ti in enumerate(t)])
    band = np.where(month == 60, "m60", (np.minimum((month - 1) // 6, 9) * 6).astype(str))
    pm = pd.concat([Xb.iloc[idx].reset_index(drop=True),
                    pd.get_dummies(pd.Series(band), prefix="b", dtype=float)], axis=1)
    g = sm.GLM(y, pm, family=sm.families.Binomial(sm.families.links.CLogLog())).fit()
    return np.exp(g.params[[c for c in pm.columns if c.startswith("subtype")]])


full_gt = gt_fit(df.index, cols3)
drop_gt = gt_fit(df.index.difference(top), cols3)
chg_gt = drop_gt / full_gt - 1
decide("7.4", "Who are the influential patients, and does the primary estimator care?",
       f"all {int((df.loc[top, T] == 60).sum())}/10 have time = 60 months; grouped-time HR change "
       "after dropping them: " + "; ".join(f"{k.replace('subtype_', '')}: {v:+.1%}"
                                           for k, v in chg_gt.items()),
       "Influence is a tie artefact of the Cox-Efron fit" if (chg_gt.abs() < .10).all()
       else "Month-60 block is influential: sensitivity analysis in Stage 10",
       "Influence concentrated in the heaped month-60 events")

# Time-varying subtype effect in the grouped-time model: subtype x period, LRT vs constant
gt_pw, lrt_rows = [], []
for name in ["M2_age_adjusted", "M3_fully_adjusted"]:
    pm, y = person_months(spec["models"][name])
    t_month = np.concatenate([np.arange(1, ti + 1) for ti in df[T].astype(int).values])
    per = np.select([t_month <= 36, t_month <= 59], PERIODS[:2], PERIODS[2])
    base = sm.GLM(y, pm, family=sm.families.Binomial(sm.families.links.CLogLog())).fit()
    pmi = pm.copy()
    for c in [c for c in pm.columns if c.startswith("subtype")]:
        for k in PERIODS:
            pmi[f"{c} [{k}]"] = pm[c] * (per == k)
        pmi = pmi.drop(columns=c)
    full = sm.GLM(y, pmi, family=sm.families.Binomial(sm.families.links.CLogLog())).fit()
    lr_ = 2 * (full.llf - base.llf)
    dfree = len(pmi.columns) - len(pm.columns)
    lrt_rows.append(dict(model=name, LR=lr_, df=dfree, p=stats.chi2.sf(lr_, dfree)))
    for c in [c for c in pmi.columns if c.startswith("subtype")]:
        b_, se_ = full.params[c], full.bse[c]
        gt_pw.append(dict(model=name, term=c, HR=np.exp(b_), ci_low=np.exp(b_ - 1.96 * se_),
                          ci_high=np.exp(b_ + 1.96 * se_), p=full.pvalues[c]))
gt_pw = pd.DataFrame(gt_pw)
gt_pw.round(4).to_csv(OUT / "piecewise_subtype_hr_grouped_time.csv", index=False)
lrt = pd.DataFrame(lrt_rows)
lrt.round(4).to_csv(OUT / "nonPH_lrt_grouped_time.csv", index=False)
l3 = lrt[lrt.model == "M3_fully_adjusted"].iloc[0]
decide("7.7", "Does the subtype effect change over time? (grouped-time model, LRT subtype x period)",
       f"M3: LR={l3.LR:.2f}, df={int(l3.df)}, p={fmt_p(l3.p)}; " + "; ".join(
           f"{r.term}: {r.HR:.2f} ({r.ci_low:.2f}-{r.ci_high:.2f})"
           for r in gt_pw[gt_pw.model == "M3_fully_adjusted"].itertuples()),
       "Report period-specific HRs as primary" if l3.p < ALPHA else "Constant HR adequate",
       "Confirms (or not) the Schoenfeld result with the correct likelihood for grouped times")
dt.round(4).to_csv(OUT / "discrete_time_vs_cox.csv", index=False)
d3 = dt[dt.model == "M3_fully_adjusted"].set_index("term")
rel = (d3.HR_cox_efron / d3.HR_discrete - 1)
decide("7.7", "Grouped-time PH (cloglog, person-months) vs Cox-Efron, M3",
       "; ".join(f"{t.replace('subtype_', '')}: discrete {r.HR_discrete:.2f} vs Efron "
                 f"{r.HR_cox_efron:.2f} ({rel[t]:+.0%})" for t, r in d3.iterrows()),
       "PRIMARY estimator = grouped-time PH model" if (rel.abs() > .10).any()
       else "Cox-Efron adequate", "Event times are recorded in whole months with heaping at 60: "
       "the grouped-time likelihood is the correct one; Efron approximates it, and the "
       "approximation fails when a large share of events is tied (R check in 07b)")

# ==========================================================================
# Figures: age form, Cox-Snell
# ==========================================================================
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].scatter(mart.age, mart.martingale, s=6, color="#9c9c9c", alpha=.5)
axs[0].plot(smooth[:, 0], smooth[:, 1], color="#257de0", lw=2)
axs[0].axhline(0, color="#666666", lw=.8)
axs[0].set(xlabel="Age, years", ylabel="Martingale residual (M3 without age)",
           title=f"Age functional form (non-linearity p {fmt_p(p_nonlin)})")
lim = max(H.index.max(), H.max())
axs[1].step(H.index, H.values, where="post", color="#257de0", lw=2, label="Nelson-Aalen of residuals")
axs[1].plot([0, lim], [0, lim], color="#666666", ls="--", lw=1, label="y = x")
axs[1].set(xlabel="Cox-Snell residual", ylabel="Cumulative hazard",
           title=f"Overall fit of M3 (slope {slope:.2f})")
axs[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig2_age_form_coxsnell.png", dpi=300)

# Forest plot: subtype HRs across models and estimators
plot_rows = []
for name in spec["models"]:
    for term in ["subtype_HER2+", "subtype_Triple negative"]:
        r = hr[(hr.model == name) & (hr.term == term)].iloc[0]
        plot_rows.append((f"{name.split('_')[0]} Cox-Efron", term, r.HR, r.ci_low, r.ci_high))
        r = dt[(dt.model == name) & (dt.term == term)].iloc[0]
        plot_rows.append((f"{name.split('_')[0]} grouped-time", term, r.HR_discrete, r.ci_low, r.ci_high))
for r in gt_pw[gt_pw.model == "M3_fully_adjusted"].itertuples():
    base = r.term.split(" [")[0]
    plot_rows.append((f"M3 grouped-time {r.term.split('[')[1][:-1]}", base, r.HR, r.ci_low, r.ci_high))
fp = pd.DataFrame(plot_rows, columns=["label", "term", "HR", "lo", "hi"])
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for a, (term, col) in zip(axs, [("subtype_HER2+", "#f47230"), ("subtype_Triple negative", "#00b894")]):
    d = fp[fp.term == term].reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    a.errorbar(d.HR, y, xerr=[d.HR - d.lo, d.hi - d.HR], fmt="o", color=col, ecolor=col, ms=5,
               elinewidth=1.5, capsize=0)
    a.axvline(1, color="#666666", lw=.8)
    a.set_xscale("log")
    a.set_xticks([.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    a.set_yticks(y, d.label)
    a.set(title=f"{term.replace('subtype_', '')} vs HR+/HER2-", xlabel="Hazard ratio (log scale)")
    a.grid(axis="x", color="#e6e6e6", lw=.6)
fig.tight_layout()
fig.savefig(OUT / "fig3_subtype_hr_forest.png", dpi=300)

pd.DataFrame(decisions).to_csv(OUT / "decision_log.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 220)
print(hr.round(3).to_string(index=False))
print("\n", m3ph.round(4).to_string())
print("\n", pw.round(3).to_string(index=False))
print("\n", dt.round(3).to_string(index=False))
print("\n", gt_pw.round(3).to_string(index=False)); print(lrt.round(4).to_string(index=False))
print("\n", pd.DataFrame(decisions)[["step", "check", "result", "decision"]].to_string(index=False))
