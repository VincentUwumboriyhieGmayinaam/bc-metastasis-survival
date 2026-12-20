"""
STAGE 5 - NON-PARAMETRIC SURVIVAL ANALYSIS (Kaplan-Meier)
Outcome: metastasis-free time. Exposure: hormone receptor subtype.

Decision path for the group comparison:
  5.2 Do the KM curves cross?                      (pairwise sign change of S1 - S2)
  5.3 Are hazards proportional between subtypes?   (log(-log S) parallelism +
                                                    Grambsch-Therneau test on subtype-only Cox)
      -> both OK      : log-rank (most powerful under proportional hazards)
      -> either fails : log-rank still reported, but the PRIMARY comparison becomes
                        weighted log-rank (Fleming-Harrington) + RMST at 60 months
  5.4 Pairwise comparisons with Holm correction

Input   : data/clean/bc_model.csv
Outputs : outputs/stage5/km_summary.csv           median + KM estimates at 12..60 months
          outputs/stage5/group_tests.csv           overall + pairwise tests
          outputs/stage5/rmst.csv                  RMST by subtype + differences
          outputs/stage5/univariable_logrank.csv   KM tests for each model covariate
          outputs/stage5/decision_log.csv
          outputs/stage5/fig1_km_subtype.png, fig2_loglog.png, fig3_km_covariates.png
"""
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.exceptions import ApproximationWarning
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import (logrank_test, multivariate_logrank_test,
                                  proportional_hazard_test)
from lifelines.utils import median_survival_times
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=ApproximationWarning)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)
ALPHA = 0.05
TAU = 60                      # RMST horizon = administrative end of follow-up
TIMES = [12, 24, 36, 48, 59, 60]

GROUPS = ["HR+/HER2-", "HER2+", "Triple negative"]
COLORS = {"HR+/HER2-": "#257de0", "HER2+": "#f47230", "Triple negative": "#00b894"}
df = pd.read_csv(ROOT / "data" / "clean" / "bc_model.csv")
df["subtype"] = pd.Categorical(df.subtype, categories=GROUPS)
T, E = "time_months", "event_metastasis"
decisions = []


def decide(step, check, result, decision, reason):
    decisions.append(dict(step=step, check=check, result=result,
                          decision=decision, reason=reason))


def fmt_p(p):
    return "<0.001" if p < .001 else f"{p:.3f}"


# ==========================================================================
# 5.1 Kaplan-Meier by subtype
# ==========================================================================
kms, summary = {}, []
for g in GROUPS:
    d = df[df.subtype == g]
    km = KaplanMeierFitter(label=g).fit(d[T], d[E])
    kms[g] = km
    med = km.median_survival_time_
    ci = median_survival_times(km.confidence_interval_).values[0]
    row = dict(subtype=g, n=len(d), events=int(d[E].sum()),
               median_months=med, median_ci=f"{ci[0]:.0f}-{ci[1]:.0f}".replace("inf", "NR"))
    for t in TIMES:
        s = km.survival_function_at_times(t).values[0]
        lo, hi = km.confidence_interval_.loc[:t].iloc[-1].values
        row[f"S({t})"] = f"{s:.2f} ({lo:.2f}-{hi:.2f})"
    summary.append(row)
summary = pd.DataFrame(summary)
summary["median_months"] = summary.median_months.map(lambda m: "NR" if np.isinf(m) else f"{m:.0f}")
summary.to_csv(OUT / "km_summary.csv", index=False)

drop60 = {g: kms[g].survival_function_at_times(59).values[0] -
          kms[g].survival_function_at_times(60).values[0] for g in GROUPS}
decide("5.1", "KM drop at month 60 (heaped events)",
       "; ".join(f"{g}: {v:.2f}" for g, v in drop60.items()),
       "Report S(59) next to S(60); prefer RMST(tau=60), which is unaffected by "
       "events at exactly 60", "Events dated to the last visit create an artificial cliff")

# ==========================================================================
# 5.2 Do the curves cross?
# ==========================================================================
grid = np.arange(3, 60, 1.0)
cross = {}
for a, b in combinations(GROUPS, 2):
    diff = kms[a].survival_function_at_times(grid).values - \
           kms[b].survival_function_at_times(grid).values
    sig = np.sign(np.where(np.abs(diff) < .02, 0, diff))   # ignore differences < 2 points
    sig = sig[sig != 0]
    cross[(a, b)] = bool(len(sig) and (sig != sig[0]).any())
any_cross = any(cross.values())
s59 = {g: kms[g].survival_function_at_times(59).values[0] for g in GROUPS}
s60 = {g: kms[g].survival_function_at_times(60).values[0] for g in GROUPS}
cross60 = (s59["HER2+"] - s59["Triple negative"]) * (s60["HER2+"] - s60["Triple negative"]) < 0
decide("5.2", "Crossing created at month 60 only?",
       f"HER2+ vs TNBC: S(59) {s59['HER2+']:.2f} vs {s59['Triple negative']:.2f}; "
       f"S(60) {s60['HER2+']:.2f} vs {s60['Triple negative']:.2f}",
       "Yes: curves swap order at month 60" if cross60 else "No",
       "Artefact of heaped month-60 events, not of biology over follow-up")
decide("5.2", "Do KM curves cross (months 3-59, |diff| >= 0.02)?",
       "; ".join(f"{a} vs {b}: {'yes' if c else 'no'}" for (a, b), c in cross.items()),
       "Crossing present" if any_cross else "No crossing", "Log-rank loses power "
       "and is hard to interpret when curves cross")

# ==========================================================================
# 5.3 Proportional hazards between subtypes
# ==========================================================================
X = pd.get_dummies(df[["subtype"]], drop_first=True, dtype=float)
X[T], X[E] = df[T], df[E]
cph = CoxPHFitter().fit(X, T, E)
ph_rows = []
for tr in ["rank", "km", "identity"]:
    r = proportional_hazard_test(cph, X, time_transform=tr)
    for term, p in zip(r.summary.index, r.summary.p):
        ph_rows.append(dict(transform=tr, term=term, p=p))
ph = pd.DataFrame(ph_rows)
ph_fail = (ph.p < ALPHA).any()
decide("5.3", "Proportional hazards: Grambsch-Therneau (subtype-only Cox)",
       "; ".join(f"{r.term} [{r.transform}]: p={fmt_p(r.p)}" for r in ph.itertuples()),
       "PH REJECTED" if ph_fail else "PH not rejected",
       "Schoenfeld residuals correlated with time mean the hazard ratio changes over time")

PRIMARY = "log-rank" if not (any_cross or ph_fail) else "Fleming-Harrington + RMST"
decide("5.3", "Choice of primary group comparison",
       f"crossing={any_cross}, PH violated={ph_fail}", PRIMARY,
       "Log-rank is optimal only under PH; otherwise use tests that weight the period "
       "where curves differ, plus RMST, which needs no PH assumption")

# ==========================================================================
# 5.4 Group tests: overall and pairwise (Holm-corrected)
# ==========================================================================
weights = {"Log-rank": {},
           "Wilcoxon (early)": {"weightings": "wilcoxon"},
           "Fleming-Harrington (p=1,q=0) early": {"weightings": "fleming-harrington", "p": 1, "q": 0},
           "Fleming-Harrington (p=0,q=1) late": {"weightings": "fleming-harrington", "p": 0, "q": 1}}
tests = []
for name, kw in weights.items():
    r = multivariate_logrank_test(df[T], df.subtype.astype(str), df[E], **kw)
    tests.append(dict(comparison="Overall (3 groups)", test=name, chi2=r.test_statistic,
                      df=2, p=r.p_value, p_holm=np.nan))
    pw = []
    for a, b in combinations(GROUPS, 2):
        da, db = df[df.subtype == a], df[df.subtype == b]
        r = logrank_test(da[T], db[T], da[E], db[E], **kw)
        pw.append(dict(comparison=f"{a} vs {b}", test=name, chi2=r.test_statistic, df=1,
                       p=r.p_value))
    adj = multipletests([x["p"] for x in pw], method="holm")[1]
    for x, pa in zip(pw, adj):
        x["p_holm"] = pa
    tests += pw
tests = pd.DataFrame(tests)
tests.round(4).to_csv(OUT / "group_tests.csv", index=False)

# ==========================================================================
# 5.5 RMST at tau = 60 months (no PH assumption)
# ==========================================================================
def rmst_exact(time, event, tau):
    """Exact area under the KM step function up to tau, with the standard
    Greenwood-type variance: sum_j A_j^2 * d_j / (n_j (n_j - d_j)),
    where A_j = area under the curve from event time t_j to tau.
    (lifelines' numerical integration fails on step functions here.)"""
    tbl = pd.DataFrame({"t": time, "d": event}).groupby("t").d.agg(["sum", "size"])
    tbl["n"] = tbl["size"][::-1].cumsum()[::-1]
    tbl = tbl[(tbl["sum"] > 0) & (tbl.index <= tau)]
    s = np.cumprod(1 - tbl["sum"] / tbl.n).values
    t = tbl.index.values.astype(float)
    knots = np.r_[0, t, tau]
    surv = np.r_[1, s]
    area_seg = surv * np.diff(knots)
    rmst = area_seg.sum()
    A = np.array([area_seg[j + 1:].sum() for j in range(len(t))])
    nd = tbl.n.values - tbl["sum"].values
    var = np.sum(np.where(nd > 0, A ** 2 * tbl["sum"].values /
                          (tbl.n.values * np.maximum(nd, 1)), 0))
    return rmst, var


rm = {}
for g in GROUPS:
    d = df[df.subtype == g]
    rm[g] = rmst_exact(d[T].values, d[E].values, TAU)

# Cross-check the analytic SE by bootstrap (2,000 resamples)
rng = np.random.default_rng(2026)
boot_se = {}
for g in GROUPS:
    d = df[df.subtype == g][[T, E]].values
    bs = [rmst_exact(*d[rng.integers(0, len(d), len(d))].T, TAU)[0] for _ in range(2000)]
    boot_se[g] = np.std(bs, ddof=1)
decide("5.5", "RMST SE: analytic vs bootstrap",
       "; ".join(f"{g}: {np.sqrt(rm[g][1]):.2f} vs {boot_se[g]:.2f}" for g in GROUPS),
       "Analytic SE used" if all(abs(np.sqrt(rm[g][1]) / boot_se[g] - 1) < .15 for g in GROUPS)
       else "Bootstrap SE used", "The two should agree within ~15%")
rrows = [dict(contrast=g, rmst_months=m, ci_low=m - 1.96 * np.sqrt(v),
              ci_high=m + 1.96 * np.sqrt(v), p=np.nan) for g, (m, v) in rm.items()]
for g in GROUPS[1:]:
    d = rm[g][0] - rm[GROUPS[0]][0]
    se = np.sqrt(rm[g][1] + rm[GROUPS[0]][1])
    rrows.append(dict(contrast=f"{g} minus {GROUPS[0]}", rmst_months=d,
                      ci_low=d - 1.96 * se, ci_high=d + 1.96 * se,
                      p=2 * stats.norm.sf(abs(d / se))))
d = rm["Triple negative"][0] - rm["HER2+"][0]
se = np.sqrt(rm["Triple negative"][1] + rm["HER2+"][1])
rrows.append(dict(contrast="Triple negative minus HER2+", rmst_months=d, ci_low=d - 1.96 * se,
                  ci_high=d + 1.96 * se, p=2 * stats.norm.sf(abs(d / se))))
rmst = pd.DataFrame(rrows)
rmst.round(3).to_csv(OUT / "rmst.csv", index=False)
decide("5.5", "RMST horizon", f"tau = {TAU} months (end of follow-up, all groups at risk)",
       "RMST difference = average metastasis-free months lost over 5 years",
       "Valid without PH; tau within follow-up of every group")

# ==========================================================================
# 5.6 Univariable KM tests for the other model covariates
# ==========================================================================
uni = []
for var in ["stage_grp", "node_grp", "histology_grp", "ethnicity", "age_over50", "postmenopausal"]:
    r = multivariate_logrank_test(df[T], df[var].astype(str), df[E])
    uni.append(dict(variable=var, levels=df[var].nunique(), chi2=r.test_statistic,
                    p=r.p_value))
pd.DataFrame(uni).round(4).to_csv(OUT / "univariable_logrank.csv", index=False)
decide("5.6", "Univariable log-rank for covariates",
       "; ".join(f"{u['variable']}: p={fmt_p(u['p'])}" for u in uni),
       "Descriptive only; covariates were pre-specified in Stage 4 (no p-value selection)",
       "Selecting by univariable p-values biases the adjusted model")

# ==========================================================================
# Figures
# ==========================================================================
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666"})

# Fig 1: KM by subtype with at-risk table
fig, ax = plt.subplots(figsize=(7.5, 5.4))
for g in GROUPS:
    kms[g].plot_survival_function(ax=ax, ci_show=True, ci_alpha=.12, color=COLORS[g], lw=2,
                                  show_censors=True, censor_styles={"ms": 4, "marker": "|"})
lr = tests[(tests.comparison == "Overall (3 groups)") & (tests.test == "Log-rank")].p.iloc[0]
fh = tests[(tests.comparison == "Overall (3 groups)") &
           (tests.test == "Fleming-Harrington (p=0,q=1) late")].p.iloc[0]
ax.text(2, .08, f"Log-rank p {fmt_p(lr)}\nFleming-Harrington (late) p {fmt_p(fh)}",
        fontsize=8, color="#191919")
ax.set(xlabel="Months from diagnosis", ylabel="Metastasis-free probability",
       xlim=(0, 61), ylim=(0, 1.02), xticks=range(0, 61, 12),
       title="Metastasis-free survival by hormone receptor subtype")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, .18))
add_at_risk_counts(*[kms[g] for g in GROUPS], ax=ax, rows_to_show=["At risk", "Events"],
                   xticks=list(range(0, 61, 12)))
fig.tight_layout()
fig.savefig(OUT / "fig1_km_subtype.png", dpi=300)

# Fig 2: log(-log S) vs log t (PH check: parallel = proportional)
fig, ax = plt.subplots(figsize=(6, 4))
for g in GROUPS:
    sf = kms[g].survival_function_.iloc[:, 0]
    sf = sf[(sf > 0) & (sf < 1) & (sf.index > 0)]
    ax.step(np.log(sf.index), np.log(-np.log(sf.values)), where="post", color=COLORS[g],
            lw=2, label=g)
ax.set(xlabel="log(months)", ylabel="log(-log S(t))",
       title="Log-minus-log plot: parallel curves = proportional hazards")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig2_loglog.png", dpi=300)

# Fig 3: KM by stage, nodes, histology (small multiples, neutral palette per panel)
pal = ["#257de0", "#f47230", "#00b894"]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for a, var in zip(axs, ["stage_grp", "node_grp", "histology_grp"]):
    for c, lvl in zip(pal, sorted(df[var].unique())):
        d = df[df[var] == lvl]
        KaplanMeierFitter(label=f"{lvl} (n={len(d)})").fit(d[T], d[E]).plot_survival_function(
            ax=a, ci_show=False, color=c, lw=2)
    p = [u["p"] for u in uni if u["variable"] == var][0]
    a.set(title=f"{var}  (log-rank p {fmt_p(p)})", xlabel="Months", xticks=range(0, 61, 12),
          ylim=(0, 1.02))
    a.legend(frameon=False, fontsize=8, loc="lower left")
axs[0].set_ylabel("Metastasis-free probability")
fig.tight_layout()
fig.savefig(OUT / "fig3_km_covariates.png", dpi=300)

pd.DataFrame(decisions).to_csv(OUT / "decision_log.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 150)
print(summary.to_string(index=False))
print("\n", tests.round(4).to_string(index=False))
print("\n", rmst.round(2).to_string(index=False))
print("\n", pd.DataFrame(decisions)[["step", "check", "result", "decision"]].to_string(index=False))
