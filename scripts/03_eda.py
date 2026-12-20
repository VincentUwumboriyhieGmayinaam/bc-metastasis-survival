"""
STAGE 3 - EXPLORATORY DATA ANALYSIS
Survival analysis of breast cancer metastasis by hormone receptor status.

Each test is chosen by checking its assumptions first (written to decision_log.csv):
  continuous  : Shapiro-Wilk per group + Levene -> ANOVA / Welch ANOVA / Kruskal-Wallis
  categorical : Cochran's rule on expected counts -> chi-square / Monte Carlo exact test
  missing data: amount and pattern -> complete-case analysis or multiple imputation
  follow-up   : reverse Kaplan-Meier for median potential follow-up

Input   : data/clean/bc_analysis.csv
Outputs : outputs/stage3/table1.csv / table1.docx
          outputs/stage3/event_rates.csv      events, person-years, rate per 100 PY
          outputs/stage3/followup_summary.csv
          outputs/stage3/decision_log.csv
          outputs/stage3/fig_*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Pt
from lifelines import KaplanMeierFitter
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "stage3"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 2026
rng = np.random.default_rng(SEED)
ALPHA = 0.05

df = pd.read_csv(ROOT / "data" / "clean" / "bc_analysis.csv")
GROUPS = ["HR+/HER2-", "HER2+", "Triple negative"]
COLORS = {"HR+/HER2-": "#257de0", "HER2+": "#f47230", "Triple negative": "#00b894"}
df["subtype"] = pd.Categorical(df.subtype, categories=GROUPS)

decisions = []


def decide(step, check, result, decision, reason):
    decisions.append(dict(step=step, check=check, result=result,
                          decision=decision, reason=reason))


# Variables that are DETERMINED by the recorded subtype (Stage 1 aliasing):
# a p-value for them against subtype would be meaningless.
ALIASED = {"grade", "brca1"}

# ==========================================================================
# 3.1 Missing data
# ==========================================================================
n_miss = int(df.isna().sum().sum())
decide("3.1", "Missing values (all variables)", f"{n_miss} missing cells",
       "Complete-case analysis; no imputation, no MCAR test needed"
       if n_miss == 0 else "Assess pattern (MCAR) before choosing an approach",
       "Nothing is missing" if n_miss == 0 else "Missing data present")

# ==========================================================================
# 3.2 Continuous variables: assumption checks then test choice
# ==========================================================================
def continuous_test(var):
    samples = [df.loc[df.subtype == g, var].values for g in GROUPS]
    sw = [stats.shapiro(s).pvalue for s in samples]
    normal = all(p > ALPHA for p in sw)
    lev = stats.levene(*samples, center="median").pvalue
    if normal and lev > ALPHA:
        test, p = "One-way ANOVA", stats.f_oneway(*samples).pvalue
        summary = "mean (SD)"
    elif normal:
        test, p = "Welch ANOVA", stats.alexandergovern(*samples).pvalue
        summary = "mean (SD)"
    else:
        test, p = "Kruskal-Wallis", stats.kruskal(*samples).pvalue
        summary = "median [IQR]"
    decide("3.2", f"{var}: normality (Shapiro-Wilk by subtype)",
           ", ".join(f"{g}: p={x:.3g}" for g, x in zip(GROUPS, sw)) +
           f"; Levene p={lev:.3g}",
           f"{test}; summarise as {summary}",
           "Normal in all groups" if normal else "Normality rejected in >= 1 group")
    return test, p, summary


def fmt_cont(x, summary):
    if summary == "mean (SD)":
        return f"{x.mean():.1f} ({x.std():.1f})"
    q = x.quantile([.25, .5, .75])
    return f"{q[.5]:.0f} [{q[.25]:.0f}-{q[.75]:.0f}]"


# ==========================================================================
# 3.3 Categorical variables: expected-count check then test choice
# ==========================================================================
def chi2_stat(table):
    return stats.chi2_contingency(table, correction=False)[0]


def categorical_test(var, n_perm=10000):
    tab = pd.crosstab(df[var], df.subtype)
    exp = stats.contingency.expected_freq(tab.values)
    pct_lt5 = (exp < 5).mean() * 100
    cochran_ok = pct_lt5 <= 20 and exp.min() >= 1
    if cochran_ok:
        chi2, p, dof, _ = stats.chi2_contingency(tab.values, correction=False)
        test = "Chi-square"
    else:
        obs = chi2_stat(tab.values)
        x, g = df[var].values, df.subtype.values
        null = np.array([chi2_stat(pd.crosstab(x, rng.permutation(g)).values)
                         for _ in range(n_perm)])
        p = (np.sum(null >= obs) + 1) / (n_perm + 1)
        test = "Monte Carlo exact (10,000 permutations)"
    decide("3.3", f"{var}: expected cell counts", f"min expected = {exp.min():.1f}; "
           f"{pct_lt5:.0f}% of cells < 5", test,
           "Cochran's rule met" if cochran_ok else "Cochran's rule violated")
    return test, p


# ==========================================================================
# Build Table 1
# ==========================================================================
labels = {
    "age": "Age, years", "postmenopausal": "Postmenopausal",
    "ethnicity": "Ethnicity", "stage": "Stage at diagnosis", "tumor_size_mm": "Tumour size, mm",
    "node_cat": "Lymph node category", "grade": "Histological grade",
    "histology": "Histological type", "brca1": "BRCA1 traces",
    "time_months": "Follow-up time, months", "event_metastasis": "Metastasis (outcome)",
}
orders = {"tumor_size_mm": ["5-10", "11-20", "21-50", "51-60"],  # >60 = stage IV, excluded
          "histology": ["IDC", "ILC", "Other invasive", "In situ"],
          "ethnicity": ["Akan", "Ewe", "Ga/Adangbe", "Other"], "subtype": GROUPS}
continuous = ["age", "time_months"]
binary = ["postmenopausal", "brca1", "event_metastasis"]

ns = df.subtype.value_counts().reindex(GROUPS)
cols = ["Overall"] + GROUPS
rows = [dict(Variable="n", Level="", **{"Overall": str(len(df))},
             **{g: str(ns[g]) for g in GROUPS}, **{"p-value": "", "Test": ""})]


def pct(n, d):
    return f"{n} ({100 * n / d:.1f})"


for var, lab in labels.items():
    if var in continuous:
        test, p, summary = continuous_test(var)
        row = dict(Variable=f"{lab}, {summary}", Level="",
                   Overall=fmt_cont(df[var], summary))
        for g in GROUPS:
            row[g] = fmt_cont(df.loc[df.subtype == g, var], summary)
        row.update({"p-value": f"{p:.3g}" if p >= .001 else "<0.001", "Test": test})
        rows.append(row)
        continue
    if var in ALIASED:
        test, p = "Not tested: determined by recorded subtype", None
        decide("3.3", f"{var}: aliasing with subtype", "Deterministic (Stage 1)",
               "No test reported", "A p-value would only restate the definition")
    else:
        test, p = categorical_test(var)
    levels = [1] if var in binary else orders.get(var, sorted(df[var].unique()))
    for i, lvl in enumerate(levels):
        row = dict(Variable=f"{lab}, n (%)" if i == 0 else "",
                   Level="" if var in binary else str(lvl),
                   Overall=pct((df[var] == lvl).sum(), len(df)))
        for g in GROUPS:
            sub = df[df.subtype == g]
            row[g] = pct((sub[var] == lvl).sum(), len(sub))
        row["p-value"] = ("" if i else ("-" if p is None else
                          f"{p:.3g}" if p >= .001 else "<0.001"))
        row["Test"] = "" if i else test
        rows.append(row)

table1 = pd.DataFrame(rows)[["Variable", "Level"] + cols + ["p-value", "Test"]]
table1.to_csv(OUT / "table1.csv", index=False)

doc = Document()
doc.add_heading("Table 1. Baseline characteristics by hormone receptor subtype", level=2)
t = doc.add_table(rows=1, cols=len(table1.columns))
t.style = "Light Grid Accent 1"
for c, h in zip(t.rows[0].cells, table1.columns):
    c.text = h
for _, r in table1.iterrows():
    for c, v in zip(t.add_row().cells, r.values):
        c.text = str(v)
for row in t.rows:
    for c in row.cells:
        for para in c.paragraphs:
            for run in para.runs:
                run.font.size = Pt(8)
doc.add_paragraph("Continuous variables: test chosen after Shapiro-Wilk and Levene checks. "
                  "Categorical: chi-square when Cochran's rule holds, otherwise Monte Carlo "
                  "exact test. Grade and BRCA1 are fully determined by the recorded subtype "
                  "and are not tested. Stage IV excluded (already metastatic at diagnosis).")
doc.save(OUT / "table1.docx")

# ==========================================================================
# 3.4 Follow-up: reverse Kaplan-Meier (censoring is the 'event')
# ==========================================================================
fu = []
for name, d in [("Overall", df)] + [(g, df[df.subtype == g]) for g in GROUPS]:
    rkm = KaplanMeierFitter().fit(d.time_months, 1 - d.event_metastasis)
    sf = rkm.survival_function_.iloc[:, 0]

    def q(p):  # first time the reverse-KM curve drops to <= p; NaN = not reached
        hit = sf[sf <= p]
        return float(hit.index[0]) if len(hit) else np.nan
    fu.append(dict(group=name, n=len(d), events=int(d.event_metastasis.sum()),
                   median_potential_followup=q(.5), iqr_low=q(.75), iqr_high=q(.25),
                   median_observed_time=d.time_months.median(),
                   person_years=d.time_months.sum() / 12,
                   pct_at_60_months=100 * (d.time_months == 60).mean(),
                   events_at_60=int(((d.time_months == 60) & (d.event_metastasis == 1)).sum())))
fu = pd.DataFrame(fu)
fu["followup_text"] = [f"{m:.0f} [{lo:.0f}-{'NR' if np.isnan(hi) else f'{hi:.0f}'}]"
                       for m, lo, hi in zip(fu.median_potential_followup, fu.iqr_low, fu.iqr_high)]
fu.to_csv(OUT / "followup_summary.csv", index=False)
ev60 = int(fu.loc[0, "events_at_60"])
decide("3.4", "Median follow-up method", "Reverse Kaplan-Meier",
       f"Median potential follow-up = {fu.loc[0, 'median_potential_followup']:.0f} months",
       "Unbiased by early events, unlike median observed time")
decide("3.4", "Events recorded at exactly 60 months (administrative end)",
       f"{ev60} of {int(df.event_metastasis.sum())} events "
       f"({100 * ev60 / df.event_metastasis.sum():.0f}%)",
       "FLAG for Stage 5/7: heaped event times at the end of follow-up",
       "May be events detected at the final visit (interval censoring) or a coding "
       "artefact; affects hazard shape late in follow-up")

# ==========================================================================
# 3.5 Events and incidence rates per covariate level (sparse-cell screen)
# ==========================================================================
def poisson_ci(k, py):
    lo = stats.chi2.ppf(.025, 2 * k) / 2 if k > 0 else 0.0
    hi = stats.chi2.ppf(.975, 2 * (k + 1)) / 2
    return 100 * lo / py, 100 * hi / py


er = []
for var in ["subtype", "age_over50", "postmenopausal", "ethnicity", "stage", "tumor_size_mm",
            "node_cat", "grade", "histology", "brca1"]:
    levels = orders.get(var, sorted(df[var].dropna().unique()))
    for lvl in levels:
        d = df[df[var] == lvl]
        py = d.time_months.sum() / 12
        k = int(d.event_metastasis.sum())
        lo, hi = poisson_ci(k, py)
        er.append(dict(variable=var, level=lvl, n=len(d), events=k,
                       person_years=round(py, 1), rate_per_100py=round(100 * k / py, 2),
                       ci_low=round(lo, 2), ci_high=round(hi, 2),
                       sparse_flag=int(k < 10 or len(d) - k < 10)))
er = pd.DataFrame(er)
er.to_csv(OUT / "event_rates.csv", index=False)
sparse = er[er.sparse_flag == 1]
decide("3.5", "Sparse cells (< 10 events or < 10 non-events per level)",
       "; ".join(f"{r.variable}={r.level} ({r.events}/{r.n})" for r in sparse.itertuples())
       or "none", "Carry to Stage 4: collapse or exclude these levels before modelling",
       "Sparse levels give unstable hazard ratios")

# ==========================================================================
# Figures (static PNG, light background, fixed subtype colours)
# ==========================================================================
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})

# Fig 1: age distribution by subtype + Q-Q plots (evidence for the test choice)
fig, ax = plt.subplots(1, 4, figsize=(12, 3), gridspec_kw={"width_ratios": [1.6, 1, 1, 1]})
bins = np.arange(10, 101, 5)
for g in GROUPS:
    ax[0].hist(df.loc[df.subtype == g, "age"], bins=bins, histtype="step", lw=2,
               color=COLORS[g], label=g)
ax[0].set(xlabel="Age, years", ylabel="Patients", title="Age by subtype")
ax[0].legend(frameon=False, fontsize=8)
for a, g in zip(ax[1:], GROUPS):
    (osm, osr), (slope, icpt, _) = stats.probplot(df.loc[df.subtype == g, "age"])
    a.scatter(osm, osr, s=10, color=COLORS[g], edgecolor="white", lw=.5)
    a.plot(osm, slope * osm + icpt, color="#666666", lw=1)
    a.set(title=f"Q-Q: {g}", xlabel="Theoretical quantiles",
          ylabel="Age" if g == GROUPS[0] else "")
fig.tight_layout()
fig.savefig(OUT / "fig1_age_distribution_qq.png", dpi=300)

# Fig 2: timing of metastasis events and censoring
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
tb = np.arange(0, 63, 3)
for a, (ev, ttl) in zip(ax, [(1, "Metastasis events"), (0, "Censored")]):
    bottom = np.zeros(len(tb) - 1)
    for g in GROUPS:
        h, _ = np.histogram(df.loc[(df.subtype == g) & (df.event_metastasis == ev),
                                   "time_months"], bins=tb)
        a.bar(tb[:-1], h, width=2.6, bottom=bottom, align="edge", color=COLORS[g],
              edgecolor="white", lw=1, label=g)
        bottom += h
    a.set(title=ttl, xlabel="Months from diagnosis (assumed origin)")
ax[0].set_ylabel("Patients")
ax[1].legend(frameon=False, fontsize=8, loc="upper left")
ax[0].annotate(f"{ev60} events at month 60", xy=(58.5, bottom.max() * 0 +
               np.histogram(df.loc[df.event_metastasis == 1, "time_months"], bins=tb)[0][-1]),
               xytext=(30, np.histogram(df.loc[df.event_metastasis == 1, "time_months"],
                                        bins=tb)[0][-1] * .9),
               fontsize=8, color="#191919", arrowprops=dict(arrowstyle="->", color="#666666"))
fig.tight_layout()
fig.savefig(OUT / "fig2_event_timing.png", dpi=300)

# Fig 3: crude incidence rate per 100 person-years with 95% CI, by covariate level
plot = er[er.variable.isin(["subtype", "stage", "node_cat", "tumor_size_mm", "histology",
                            "age_over50", "postmenopausal", "ethnicity"])].copy()
plot["label"] = plot.variable + " = " + plot.level.astype(str)
fig, a = plt.subplots(figsize=(6.5, 7))
y = np.arange(len(plot))[::-1]
a.errorbar(plot.rate_per_100py, y, xerr=[plot.rate_per_100py - plot.ci_low,
           plot.ci_high - plot.rate_per_100py], fmt="o", ms=5, color="#257de0",
           ecolor="#9c9c9c", elinewidth=1.2, capsize=0)
a.set_yticks(y, plot.label)
a.set(xlabel="Metastasis rate per 100 person-years (95% CI)",
      title="Crude metastasis incidence by baseline characteristic")
a.grid(axis="x", color="#e6e6e6", lw=.6)
a.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "fig3_crude_rates.png", dpi=300)

pd.DataFrame(decisions).to_csv(OUT / "decision_log.csv", index=False)

pd.set_option("display.width", 250, "display.max_colwidth", 110)
print(table1.to_string(index=False))
print("\n", fu.round(1).to_string(index=False))
print("\n", er.to_string(index=False))
print("\n", pd.DataFrame(decisions)[["step", "check", "result", "decision"]].to_string(index=False))
