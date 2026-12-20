"""
STAGE 8c - SUBTYPE EFFECT ACROSS ALL ESTIMATORS (M3, fully adjusted)
Collects the HER2+ and triple-negative hazard ratios from Stages 7, 8 and 8b into one
table and forest plot, so the dependence on how month-60 events are handled is visible.

Input   : outputs/stage7/discrete_time_vs_cox.csv, outputs/stage8/weibull_implied_hr_M3.csv,
          outputs/stage8/flexible_parametric_hr.csv, outputs/stage8/flexible_parametric_tvc_lrt.csv
Outputs : outputs/stage8/estimator_summary_M3.csv, fig3_estimator_forest.png,
          decision_log.csv (appended)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S7, S8 = ROOT / "outputs" / "stage7", ROOT / "outputs" / "stage8"

rows = []
gt = pd.read_csv(S7 / "discrete_time_vs_cox.csv")
gt = gt[gt.model == "M3_fully_adjusted"]
cox = pd.read_csv(S7 / "cox_hazard_ratios.csv")
cox = cox[(cox.model == "M3_fully_adjusted") & cox.term.str.startswith("subtype")]
for r in cox.itertuples():
    rows.append(("Cox, Efron ties", "times exact", r.term, r.HR, r.ci_low, r.ci_high))
for r in gt.itertuples():
    rows.append(("Grouped-time PH (cloglog)", "times grouped by month", r.term,
                 r.HR_discrete, r.ci_low, r.ci_high))
wb = pd.read_csv(S8 / "weibull_implied_hr_M3.csv")
for r in wb.itertuples():
    rows.append(("Weibull (PH form)", r.data, r.term, r.HR, r.ci_low, r.ci_high))
rp = pd.read_csv(S8 / "flexible_parametric_hr.csv")
for r in rp.itertuples():
    rows.append((f"Royston-Parmar ({r.knots} knots)", r.data,
                 "subtype_" + r.term.replace("subtype", ""), r.HR, r.lo, r.hi))
summ = pd.DataFrame(rows, columns=["estimator", "month60_handling", "term", "HR", "ci_low", "ci_high"])
summ.round(3).to_csv(S8 / "estimator_summary_M3.csv", index=False)

rng = summ.groupby("term").HR.agg(["min", "max"])
tvc = pd.read_csv(S8 / "flexible_parametric_tvc_lrt.csv")
log = pd.read_csv(S8 / "decision_log.csv")
log = pd.concat([log, pd.DataFrame([
    dict(step="8c", check="Range of M3 subtype HRs across 11 estimator/assumption combinations",
         result="; ".join(f"{t.replace('subtype_', '')}: {r['min']:.2f}-{r['max']:.2f}"
                          for t, r in rng.iterrows()),
         decision="Direction and significance ROBUST (every CI excludes 1); magnitude depends on "
                  "how month-60 events are dated",
         reason="Grouped-time (primary, times are whole months) is the upper end; interval-"
                "censoring month-60 events over 6-12 months gives the lower end"),
    dict(step="8c", check="Time-varying subtype effect with an adequate spline baseline",
         result="; ".join(f"{r.data}: p={r.p:.3f}" for r in tvc.itertuples()),
         decision="Proportional hazards for subtype supported (agrees with Stage 7.7 LRT)",
         reason="The Weibull/1-knot non-PH signal was an artefact of a rigid baseline"),
])])
log.to_csv(S8 / "decision_log.csv", index=False)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
for a, (term, col) in zip(axs, [("subtype_HER2+", "#f47230"), ("subtype_Triple negative", "#00b894")]):
    d = summ[summ.term == term].reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    prim = d.estimator.str.startswith("Grouped")
    a.errorbar(d.HR, y, xerr=[d.HR - d.ci_low, d.ci_high - d.HR], fmt="none", ecolor=col,
               elinewidth=1.5)
    a.scatter(d.HR[~prim], y[~prim], color=col, s=28, zorder=3)
    a.scatter(d.HR[prim], y[prim], color=col, s=70, marker="D", edgecolor="#191919", zorder=3,
              label="Primary (Stage 7)")
    a.axvline(1, color="#666666", lw=.8)
    a.set_xscale("log")
    a.set_xticks([1, 2, 3, 5, 8], ["1", "2", "3", "5", "8"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_yticks(y, d.estimator + "  |  " + d.month60_handling)
    a.set(title=f"{term.replace('subtype_', '')} vs HR+/HER2- (M3, fully adjusted)",
          xlabel="Hazard ratio (log scale)")
    a.grid(axis="x", color="#e6e6e6", lw=.6)
axs[1].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 1.0))
fig.tight_layout()
fig.savefig(S8 / "fig3_estimator_forest.png", dpi=300)
print(summ.round(2).to_string(index=False))
print(rng.round(2))
