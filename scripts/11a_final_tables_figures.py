"""
STAGE 11a - FINAL (MANUSCRIPT) TABLES AND FIGURES
Collects the results of Stages 2-10 into APA-formatted tables and manuscript-ready figures.
Only two quantities are newly estimated here, both with methods already chosen upstream:
  * the full coefficient table of the primary grouped-time PH models (Stage 7 saved subtype only)
  * unadjusted grouped-time HRs for each covariate (same likelihood as the primary model)
  * Aalen-Johansen CIF curves on the full time grid with bootstrap bands (Stage 6 saved 5 points)

Outputs: outputs/stage11/tables/*.csv, tables.json (for the Word builder), figures/*.png|pdf
"""
import json
import warnings
from pathlib import Path

import matplotlib
import matplotlib.text
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle, FancyBboxPatch
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"
OUT = O / "stage11"
TAB, FIG = OUT / "tables", OUT / "figures"
for p in (TAB, FIG):
    p.mkdir(parents=True, exist_ok=True)
T, E, CR = "time_months", "event_metastasis", "event_cr"
GROUPS = ["HR+/HER2-", "HER2+", "Triple negative"]
LAB = {"HR+/HER2-": "HR+/HER2\u2212", "HER2+": "HER2+", "Triple negative": "Triple negative"}
COL = {"HR+/HER2-": "#257de0", "HER2+": "#f47230", "Triple negative": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
rng = np.random.default_rng(2026)

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK, "text.color": INK, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 600, "pdf.fonttype": 42, "axes.titlelocation": "left",
    "axes.titleweight": "bold"})


FIG_W_MM = 159.2            # A4 text width with 2.54 cm margins = full-width journal figure
MIN_PT = 7.0                # minimum text size at final (100%) print size
FIG_SPECS = []


def save(fig, name):
    """Standardise every figure: exact final width, >= 7 pt text, 600 dpi PNG/TIFF + vector PDF."""
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text() and t.get_fontsize() < MIN_PT:
            t.set_fontsize(MIN_PT)
    target = FIG_W_MM / 25.4
    for _ in range(4):  # rescale canvas until the tight bounding box is exactly the target width
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        w = bb.width + 0.04
        if abs(w - target) < 0.005:
            break
        fw, fh = fig.get_size_inches()
        fig.set_size_inches(fw + (target - w), fh)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    kw = dict(bbox_inches="tight", pad_inches=0.02, facecolor="white")
    fig.savefig(FIG / f"{name}.png", dpi=600, **kw)
    fig.savefig(FIG / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"}, **kw)
    fig.savefig(FIG / f"{name}.pdf", **kw)
    FIG_SPECS.append(dict(figure=name, width_mm=round((bb.width + .04) * 25.4, 1),
                          height_mm=round((bb.height + .04) * 25.4, 1), dpi=600, min_font_pt=MIN_PT))
    plt.close(fig)


# --------------------------------------------------------------------------
# APA number formatting
# --------------------------------------------------------------------------
def f2(x):
    return f"{x:.2f}"


def fp(p):
    """APA: exact p to 3 decimals without leading zero; < .001 below that."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "\u2014"
    if p < .001:
        return "< .001"
    s = f"{p:.3f}"
    return s[1:] if s.startswith("0") else s


def ci(est, lo, hi, d=2):
    return f"{est:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]".replace("-", "\u2212")


tables = {}  # name -> dict(number, title, columns, rows, note, widths)


def add_table(key, number, title, columns, rows, note, widths=None, bold_rows=(), indent_rows=()):
    tables[key] = dict(number=number, title=title, columns=columns, rows=rows, note=note,
                       widths=widths, bold_rows=list(bold_rows), indent_rows=list(indent_rows))
    pd.DataFrame(rows, columns=columns).to_csv(TAB / f"{key}.csv", index=False)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
df = pd.read_csv(ROOT / "data" / "clean" / "bc_model.csv")
allrec = pd.read_csv(ROOT / "data" / "clean" / "bc_clean_all.csv")
LEVELS = {"subtype": GROUPS, "stage_grp": ["0-II", "III"], "node_grp": ["N0-1", "N2", "N3"],
          "histology_grp": ["IDC", "Non-IDC"], "ethnicity": ["Akan", "Ewe", "Ga/Adangbe", "Other"]}
for c, lv in LEVELS.items():
    df[c] = pd.Categorical(df[c], categories=lv)
spec = json.loads((O / "stage4" / "model_specification.json").read_text())
N = len(df)
n_g = df.subtype.value_counts()[GROUPS]

# ==========================================================================
# TABLE 1 - baseline characteristics (tests chosen in Stage 3; statistics recomputed for APA)
# ==========================================================================
def npct(mask, base):
    return f"{int(mask.sum())} ({100 * mask.sum() / len(base):.1f})"


def chi_test(var):
    tab = pd.crosstab(df[var], df.subtype)
    chi2, p, dof, expct = stats.chi2_contingency(tab, correction=False)
    v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
    mc = (expct < 5).mean() > .2
    if mc:  # Monte Carlo exact p (same fallback as Stage 3)
        obs = df[var].values
        sims = []
        for _ in range(5000):
            sims.append(stats.chi2_contingency(pd.crosstab(rng.permutation(obs), df.subtype.values),
                                               correction=False)[0])
        p = (np.sum(np.array(sims) >= chi2) + 1) / (5000 + 1)
    return f"\u03c7\u00b2({dof}) = {chi2:.2f}", fp(p), f"{v:.2f}".replace("0.", ".", 1), mc  # APA: no leading zero (bounded by 1)


def kw_test(var):
    h, p = stats.kruskal(*[df.loc[df.subtype == g, var] for g in GROUPS])
    eps2 = (h - len(GROUPS) + 1) / (N - len(GROUPS))  # epsilon-squared effect size
    return f"H(2) = {h:.2f}", fp(p), f"{eps2:.2f}".replace("0.", ".", 1)


def med_iqr(x):
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    return f"{q2:.0f} ({q1:.0f}\u2013{q3:.0f})"


t1_cols = ["Characteristic", f"Overall (n = {N})"] + [f"{LAB[g]} (n = {n_g[g]})" for g in GROUPS] + \
          ["Test statistic", "p", "Effect size"]
rows, bold, indent = [], [], []


def cont_row(label, var):
    st, p, es = kw_test(var)
    rows.append([label, med_iqr(df[var])] + [med_iqr(df.loc[df.subtype == g, var]) for g in GROUPS] +
                [st, p, f"\u03b5\u00b2 = {es}"])


def cat_block(label, var, order, names=None, test=True):
    rows.append([label] + [""] * 4 + (list(chi_test(var)[:2]) + [f"V = {chi_test(var)[2]}"]
                                      if test else ["Not tested\u1d43", "", ""]))
    bold.append(len(rows) - 1)
    for lv in order:
        nm = names.get(lv, lv) if names else lv
        rows.append([nm, npct(df[var] == lv, df)] +
                    [npct(df.loc[df.subtype == g, var] == lv, df[df.subtype == g]) for g in GROUPS] +
                    ["", "", ""])
        indent.append(len(rows) - 1)


cont_row("Age at diagnosis, years, Mdn (IQR)", "age")
rows.append(["Postmenopausal, n (%)", npct(df.postmenopausal == 1, df)] +
            [npct(df.loc[df.subtype == g, "postmenopausal"] == 1, df[df.subtype == g]) for g in GROUPS] +
            list(chi_test("postmenopausal")[:2]) + [f"V = {chi_test('postmenopausal')[2]}"])
cat_block("Ethnicity, n (%)", "ethnicity", LEVELS["ethnicity"])
cat_block("AJCC stage at diagnosis, n (%)\u1d47", "stage", [0, 1, 2, 3],
          {0: "Stage 0", 1: "Stage I", 2: "Stage II", 3: "Stage III"})
cat_block("Lymph node category, n (%)", "node_cat", [0, 1, 2, 3],
          {0: "N0", 1: "N1", 2: "N2", 3: "N3"})
cat_block("Histological type, n (%)", "histology", ["IDC", "ILC", "Other invasive", "In situ"],
          {"IDC": "Invasive ductal", "ILC": "Invasive lobular", "Other invasive": "Other invasive",
           "In situ": "In situ\u1d9c"})
cat_block("Histological grade, n (%)", "grade", [1, 2, 3], {1: "Grade 1", 2: "Grade 2", 3: "Grade 3"},
          test=False)
rows.append(["BRCA1 trace recorded, n (%)", npct(df.brca1 == 1, df)] +
            [npct(df.loc[df.subtype == g, "brca1"] == 1, df[df.subtype == g]) for g in GROUPS] +
            ["Not tested\u1d43", "", ""])
fu = pd.read_csv(O / "stage3" / "followup_summary.csv").set_index("group")
st, p, es = kw_test(T)
rows.append(["Observed follow-up, months, Mdn (IQR)", med_iqr(df[T])] +
            [med_iqr(df.loc[df.subtype == g, T]) for g in GROUPS] + [st, p, f"\u03b5\u00b2 = {es}"])
rows.append(["Person-years at risk", f"{fu.loc['Overall', 'person_years']:,.0f}"] +
            [f"{fu.loc[g, 'person_years']:,.0f}" for g in GROUPS] + ["", "", ""])
add_table("table1_baseline", 1,
          "Baseline Characteristics of 498 Women With Stage 0\u2013III Breast Cancer, by Receptor-Defined Subtype",
          t1_cols, rows,
          "Values are n (%) unless stated otherwise; percentages are column percentages. Continuous "
          "variables were non-normal (Shapiro\u2013Wilk p < .05) and were compared with the Kruskal\u2013Wallis "
          "test; categorical variables with Pearson\u2019s \u03c7\u00b2 test (Monte Carlo p with 5,000 "
          "permutations where > 20% of expected counts were < 5). Effect sizes are \u03b5\u00b2 (Kruskal\u2013Wallis) "
          "and Cram\u00e9r\u2019s V (\u03c7\u00b2). HR = hormone receptor (oestrogen and/or progesterone receptor "
          "positive); HER2 = human epidermal growth factor receptor 2; IQR = interquartile range; "
          "AJCC = American Joint Committee on Cancer. "
          "\u1d43Not tested because the variable is almost completely determined by subtype in these data "
          "(Cram\u00e9r\u2019s V = .96 for grade and .94 for BRCA1), so a test would "
          "restate the subtype definition. "
          "\u1d47Recorded tumour-size category coincided exactly with stage (Cram\u00e9r\u2019s V = 1.00) and is "
          "therefore not shown separately. Women with stage IV disease at diagnosis (n = 60) were excluded "
          "because they had metastasis at baseline. "
          "\u1d9cSeven women recorded as stage 0 or in situ had a subsequent metastasis recorded; these records "
          "were retained, flagged and excluded in a sensitivity analysis (Table 7).",
          bold_rows=bold, indent_rows=indent)

# ==========================================================================
# TABLE 2 - occurrence of metastasis: rates, KM, CIF, RMST
# ==========================================================================
rates = pd.read_csv(O / "stage3" / "event_rates.csv")
rates = rates[rates.variable == "subtype"].set_index("level")
km = pd.read_csv(O / "stage5" / "km_summary.csv").set_index("subtype")
cif = pd.read_csv(O / "stage6" / "cif_estimates.csv")
rmst = pd.read_csv(O / "stage5" / "rmst.csv").set_index("contrast")
cnt = pd.crosstab(df.subtype, df[CR])


from lifelines import KaplanMeierFitter
_km = {g: KaplanMeierFitter().fit(df.loc[df.subtype == g, T], df.loc[df.subtype == g, E]) for g in GROUPS}


def km_cell(g, m):  # cumulative incidence 1 - KM with exponential-Greenwood CI, in %
    kmf = _km[g]
    sf = kmf.survival_function_at_times(m).iloc[0]
    cil = kmf.confidence_interval_survival_function_
    row = cil[cil.index <= m].iloc[-1]
    return f"{100 * (1 - sf):.1f} [{100 * (1 - row.iloc[1]):.1f}, {100 * (1 - row.iloc[0]):.1f}]"


def cif_cell(g, m):
    r = cif[(cif.subtype == g) & (cif.month == m)].iloc[0]
    return f"{100 * r.cif_metastasis:.1f} [{100 * r.ci_low:.1f}, {100 * r.ci_high:.1f}]"


t2_cols = ["Measure"] + [LAB[g] for g in GROUPS]
r2 = [
    ["Women, n"] + [str(n_g[g]) for g in GROUPS],
    ["Metastasis events (any record), n"] + [str(int(df.loc[df.subtype == g, E].sum())) for g in GROUPS],
    ["Classified as distant metastasis\u1d43, n"] + [str(cnt.loc[g, 1]) for g in GROUPS],
    ["Classified as other-cause death\u1d43, n"] + [str(cnt.loc[g, 2]) for g in GROUPS],
    ["Events recorded at month 60, n (%)"] +
    [f"{int(((df.subtype == g) & (df[E] == 1) & (df[T] == 60)).sum())} "
     f"({100 * ((df.subtype == g) & (df[E] == 1) & (df[T] == 60)).sum() / df.loc[df.subtype == g, E].sum():.1f})"
     for g in GROUPS],
    ["Person-years"] + [f"{rates.loc[g, 'person_years']:,.1f}" for g in GROUPS],
    ["Incidence rate per 100 person-years [95% CI]\u1d47"] +
    [ci(rates.loc[g, "rate_per_100py"], rates.loc[g, "ci_low"], rates.loc[g, "ci_high"], 1) for g in GROUPS],
    ["Cumulative incidence (1 \u2212 KM), % [95% CI]", "", "", ""],
    ["At 36 months"] + [km_cell(g, 36) for g in GROUPS],
    ["At 48 months"] + [km_cell(g, 48) for g in GROUPS],
    ["At 59 months\u1d9c"] + [km_cell(g, 59) for g in GROUPS],
    ["Cumulative incidence accounting for competing death (Aalen\u2013Johansen), % [95% CI]\u1d48", "", "", ""],
    ["At 36 months"] + [cif_cell(g, 36) for g in GROUPS],
    ["At 59 months\u1d9c"] + [cif_cell(g, 59) for g in GROUPS],
    ["Median metastasis-free time, months [95% CI]"] +
    [("Not reached" if km.loc[g, "median_months"] == "NR" else
      f"{km.loc[g, 'median_months']} [{km.loc[g, 'median_ci'].replace('-', ', ')}]") for g in GROUPS],
    ["RMST over 60 months, months [95% CI]\u1d49"] +
    [ci(rmst.loc[g, "rmst_months"], rmst.loc[g, "ci_low"], rmst.loc[g, "ci_high"], 1) for g in GROUPS],
    ["RMST difference vs HR+/HER2\u2212, months [95% CI]", "Reference",
     ci(*rmst.loc["HER2+ minus HR+/HER2-", ["rmst_months", "ci_low", "ci_high"]], 1),
     ci(*rmst.loc["Triple negative minus HR+/HER2-", ["rmst_months", "ci_low", "ci_high"]], 1)],
]
gt = pd.read_csv(O / "stage5" / "group_tests.csv")
lr = gt[(gt.test == "Log-rank") & (gt.comparison == "Overall (3 groups)")].iloc[0]
lr23 = gt[(gt.test == "Log-rank") & (gt.comparison == "HER2+ vs Triple negative")].iloc[0]
crt = pd.read_csv(O / "stage6" / "cr_tests.csv").set_index("test").p
add_table("table2_incidence", 2,
          "Occurrence of Metastasis Over 60 Months of Follow-Up, by Receptor-Defined Subtype",
          t2_cols, r2,
          f"Overall log-rank test: \u03c7\u00b2(2) = {lr.chi2:.2f}, p < .001; HER2+ vs triple negative: "
          f"\u03c7\u00b2(1) = {lr23.chi2:.2f}, p = {fp(lr23.p)} (Holm-adjusted). Equality of the Aalen\u2013Johansen "
          f"cumulative incidence curves (permutation test, 2,000 permutations): p < .001 across the three "
          f"groups; HER2+ vs triple negative p = {fp(crt.iloc[3])}. KM = Kaplan\u2013Meier; RMST = restricted mean "
          "survival (metastasis-free) time; CI = confidence interval. "
          "\u1d43From the dataset\u2019s competing-risk variable; the primary outcome counts every recorded "
          "metastasis event. \u1d47Exact Poisson CI. \u1d9cReported at 59 months because 95 of 223 events "
          "(42.6%) were recorded at exactly 60 months, the end of scheduled follow-up (see Figure 4). "
          "\u1d48Bootstrap percentile CI (1,000 resamples); estimates agreed with R cmprsk::cuminc to five "
          "decimals. \u1d49Exact area under the KM curve with Greenwood-type variance, validated against 2,000 "
          "bootstrap resamples.")

# ==========================================================================
# Grouped-time PH model (primary estimator, Stage 7.7) - full coefficient tables
# ==========================================================================
def person_months(d, cols):
    cat = [c for c in cols if c != "age"]
    X = (pd.get_dummies(d[cat], drop_first=True, dtype=float) if cat
         else pd.DataFrame(index=d.index))
    if "age" in cols:
        X["age10"] = d.age.astype(float).values / 10.0  # HR per 10 years
    t = d[T].astype(int).values
    idx = np.repeat(np.arange(len(d)), t)
    month = np.concatenate([np.arange(1, ti + 1) for ti in t])
    y = np.concatenate([np.r_[np.zeros(ti - 1), d[E].iat[i]] for i, ti in enumerate(t)])
    band = np.where(month == 60, "m60", (np.minimum((month - 1) // 6, 9) * 6).astype(str))
    Z = pd.concat([X.iloc[idx].reset_index(drop=True),
                   pd.get_dummies(pd.Series(band), prefix="b", dtype=float)], axis=1)
    return Z, y, list(X.columns)


def gt_fit(cols, d=df):
    Z, y, xcols = person_months(d, cols)
    g = sm.GLM(y, Z, family=sm.families.Binomial(sm.families.links.CLogLog())).fit()
    return g, xcols


def coef_table(g, xcols):
    out = {}
    for c in xcols:
        b, se = g.params[c], g.bse[c]
        out[c] = (np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), g.pvalues[c])
    return out


def joint_p(g, xcols, prefix):
    terms = [c for c in xcols if c.startswith(prefix)]
    if len(terms) < 2:
        return None
    R = np.zeros((len(terms), len(g.params)))
    for i, t in enumerate(terms):
        R[i, list(g.params.index).index(t)] = 1
    w = g.wald_test(R, scalar=True)
    return float(w.statistic), len(terms), float(w.pvalue)


models = {k: gt_fit(v) for k, v in spec["models"].items()}
coefs = {k: coef_table(*v) for k, v in models.items()}
g3, x3 = models["M3_fully_adjusted"]

# unadjusted grouped-time HR for each M3 covariate
uni = {}
for var in spec["models"]["M3_fully_adjusted"]:
    g, xc = gt_fit([var])
    uni.update(coef_table(g, xc))
    if len(xc) > 1:
        uni["__joint_" + var] = joint_p(g, xc, var)

pretty = [("Subtype", "subtype", [("HR+/HER2-", None), ("HER2+", "subtype_HER2+"),
                                  ("Triple negative", "subtype_Triple negative")]),
          ("Age at diagnosis, per 10 years", "age", [(None, "age10")]),
          ("AJCC stage", "stage_grp", [("0\u2013II", None), ("III", "stage_grp_III")]),
          ("Lymph node category", "node_grp", [("N0\u2013N1", None), ("N2", "node_grp_N2"),
                                                ("N3", "node_grp_N3")]),
          ("Histological type", "histology_grp", [("Invasive ductal", None),
                                                  ("Other (non-ductal)", "histology_grp_Non-IDC")]),
          ("Ethnicity", "ethnicity", [("Akan", None), ("Ewe", "ethnicity_Ewe"),
                                      ("Ga/Adangbe", "ethnicity_Ga/Adangbe"),
                                      ("Other", "ethnicity_Other")])]


def ev_n(var, lv):
    m = df[var] == lv
    return f"{int(df.loc[m, E].sum())}/{int(m.sum())}"


t3_cols = ["Variable", "Events/n", "Unadjusted HR [95% CI]", "p", "Adjusted HR [95% CI]\u1d43", "p"]
r3, b3, i3 = [], [], []
forest_rows = []
for head, var, levels in pretty:
    if var == "age":
        u, a = uni["age10"], coefs["M3_fully_adjusted"]["age10"]
        r3.append([head, f"{int(df[E].sum())}/{N}", ci(*u[:3]), fp(u[3]), ci(*a[:3]), fp(a[3])])
        b3.append(len(r3) - 1)
        forest_rows.append(("head", head, None, None))
        forest_rows.append(("row", "Per 10 years", a, "#4d4d4d"))
        continue
    jp_u = uni.get("__joint_" + var)
    jp_a = joint_p(g3, x3, var)
    r3.append([head, "", "", fp(jp_u[2]) if jp_u else "", "", fp(jp_a[2]) if jp_a else ""])
    b3.append(len(r3) - 1)
    forest_rows.append(("head", head, None, None))
    for lv, term in levels:
        raw = {"0\u2013II": "0-II", "N0\u2013N1": "N0-1", "Invasive ductal": "IDC",
               "Other (non-ductal)": "Non-IDC"}.get(lv, lv)
        label = LAB.get(lv, lv)
        if term is None:
            r3.append([label, ev_n(var, raw), "1.00 (reference)", "", "1.00 (reference)", ""])
            forest_rows.append(("ref", label, None, COL.get(lv, "#4d4d4d")))
        else:
            u, a = uni[term], coefs["M3_fully_adjusted"][term]
            r3.append([label, ev_n(var, raw), ci(*u[:3]), fp(u[3]), ci(*a[:3]), fp(a[3])])
            forest_rows.append(("row", label, a, COL.get(lv, "#4d4d4d")))
        i3.append(len(r3) - 1)
m2 = coefs["M2_age_adjusted"]
jp3 = joint_p(g3, x3, "subtype")
add_table("table3_hazard_ratios", 3,
          "Unadjusted and Adjusted Hazard Ratios for Metastasis From the Grouped-Time Proportional Hazards Model",
          t3_cols, r3,
          "N = 498 women, 223 metastasis events, 1,978 person-years. HRs were estimated with a grouped-time "
          "(discrete-time complementary log\u2013log) proportional hazards model fitted to person-months, with "
          "the baseline hazard modelled in 6-month bands and a separate parameter for month 60. This model was "
          "chosen because 95 events were tied at month 60 and recorded times are whole months, which made "
          "the Efron and Breslow approximations of the Cox likelihood unreliable (Supplementary Table S1). "
          "p values on header rows are joint Wald tests for the variable. "
          f"The joint test for subtype in the adjusted model was \u03c7\u00b2({jp3[1]}) = {jp3[0]:.2f}, p < .001. "
          f"Age-adjusted subtype HRs (model M2) were {ci(*m2['subtype_HER2+'][:3])} for HER2+ and "
          f"{ci(*m2['subtype_Triple negative'][:3])} for triple negative. HR = hazard ratio; CI = confidence interval. "
          "\u1d43Mutually adjusted for every variable in the table (model M3; 10 regression parameters, 22 events per "
          "parameter). Grade, BRCA1 and tumour size were not entered because they were determined by subtype "
          "or stage (Table 1). Associations are not causal effects.",
          bold_rows=b3, indent_rows=i3)
pd.DataFrame([dict(model=m, term=t, HR=v[0], lo=v[1], hi=v[2], p=v[3]) for m, c in coefs.items()
              for t, v in c.items()]).to_csv(TAB / "grouped_time_all_coefficients.csv", index=False)

# ==========================================================================
# TABLE 4 - competing risks
# ==========================================================================
crm = pd.read_csv(O / "stage6" / "cr_models.csv")
t4_cols = ["Model and outcome", "HER2+ HR [95% CI]", "p", "Triple negative HR [95% CI]", "p"]
r4, b4, i4 = [], [], []
for adj, adjlab in [("crude", "Unadjusted"), ("age-adjusted", "Adjusted for age")]:
    r4.append([adjlab, "", "", "", ""]); b4.append(len(r4) - 1)
    for mod, lab in [("Cause-specific HR (metastasis)", "Cause-specific hazard: distant metastasis"),
                     ("Fine-Gray subdistribution HR (metastasis)", "Subdistribution hazard (Fine\u2013Gray): distant metastasis"),
                     ("Cause-specific HR (competing death)", "Cause-specific hazard: other-cause death")]:
        s = crm[(crm.adjustment == adj) & (crm.model == mod)].set_index("term")
        r4.append([lab, ci(*s.loc["HER2+", ["HR", "ci_low", "ci_high"]]), fp(s.loc["HER2+", "p"]),
                   ci(*s.loc["Triple negative", ["HR", "ci_low", "ci_high"]]), fp(s.loc["Triple negative", "p"])])
        i4.append(len(r4) - 1)
gray = pd.read_csv(O / "stage6" / "r_gray_test.csv")
add_table("table4_competing_risks", 4,
          "Cause-Specific and Subdistribution Hazard Ratios for Distant Metastasis and Other-Cause Death, by Subtype",
          t4_cols, r4,
          "Reference group: HR+/HER2\u2212. In these models, distant metastasis (n = 185) and other-cause death "
          "without metastasis (n = 38) were treated as competing events, using the dataset\u2019s competing-risk "
          "classification. Cause-specific hazard ratios describe the rate of each event among women still free "
          "of both events (aetiological question); subdistribution hazard ratios describe differences in the "
          "cumulative incidence of metastasis (prognostic question). Fine\u2013Gray models were fitted by the "
          "weighted counting-process expansion and matched R survival::finegray and cmprsk::crr (largest HR "
          "difference 0.002). Gray\u2019s test for equality of cumulative incidence: metastasis p < .001; "
          "other-cause death p = .004. HR = hazard ratio; CI = confidence interval.",
          bold_rows=b4, indent_rows=i4)

# ==========================================================================
# TABLE 5 - time-varying subtype HR (piecewise, grouped-time)
# ==========================================================================
pw = pd.read_csv(O / "stage7" / "piecewise_subtype_hr_grouped_time.csv")
lrt = pd.read_csv(O / "stage7" / "nonPH_lrt_grouped_time.csv").set_index("model")
pw["sub"] = np.where(pw.term.str.contains("HER2"), "HER2+", "Triple negative")
pw["period"] = pw.term.str.extract(r"\[(.*)\]")[0]
periods = ["0-36 mo", "36-59 mo", "month 60"]
plab = {"0-36 mo": "Months 0\u201336", "36-59 mo": "Months 37\u201359", "month 60": "Month 60"}
ev_period = {}
for per in periods:
    m = (df[T] <= 36) if per == "0-36 mo" else ((df[T] > 36) & (df[T] < 60)) if per == "36-59 mo" else (df[T] == 60)
    ev_period[per] = [int(((df.subtype == g) & m & (df[E] == 1)).sum()) for g in GROUPS]
t5_cols = ["Period", "Events (HR+/HER2\u2212 / HER2+ / TN)", "Model", "HER2+ HR [95% CI]", "p",
           "Triple negative HR [95% CI]", "p"]
r5 = []
for per in periods:
    for mdl, ml in [("M2_age_adjusted", "Age-adjusted"), ("M3_fully_adjusted", "Fully adjusted")]:
        a = pw[(pw.model == mdl) & (pw.period == per) & (pw["sub"] == "HER2+")].iloc[0]
        b = pw[(pw.model == mdl) & (pw.period == per) & (pw["sub"] == "Triple negative")].iloc[0]
        r5.append([plab[per] if mdl.startswith("M2") else "",
                   " / ".join(map(str, ev_period[per])) if mdl.startswith("M2") else "", ml,
                   ci(a.HR, a.ci_low, a.ci_high), fp(a.p), ci(b.HR, b.ci_low, b.ci_high), fp(b.p)])
add_table("table5_time_varying", 5,
          "Period-Specific Hazard Ratios for Metastasis by Subtype (Reference: HR+/HER2\u2212)",
          t5_cols, r5,
          "Estimates from grouped-time proportional hazards models with a subtype \u00d7 period interaction. "
          "Likelihood-ratio test of the interaction (4 df): age-adjusted model "
          f"\u03c7\u00b2(4) = {lrt.loc['M2_age_adjusted', 'LR']:.2f}, p = {fp(lrt.loc['M2_age_adjusted', 'p'])}; "
          f"fully adjusted model \u03c7\u00b2(4) = {lrt.loc['M3_fully_adjusted', 'LR']:.2f}, "
          f"p = {fp(lrt.loc['M3_fully_adjusted', 'p'])}. Fully adjusted models add stage, nodal category, histology "
          "and ethnicity. Month 60 is shown separately because events at the final scheduled assessment are "
          "detected rather than incident in that month. In Royston\u2013Parmar models with a time-varying "
          "subtype term, proportional hazards was not rejected (p = .89, .055 and .50 under three ways of "
          "handling month-60 events). TN = triple negative; HR = hazard ratio; CI = confidence interval.")

# ==========================================================================
# TABLE 6 - predictive performance
# ==========================================================================
perf = pd.read_csv(O / "stage9" / "performance.csv")
metrics = [("Harrell_C", "Harrell\u2019s C"), ("Uno_C_tau59", "Uno\u2019s C (\u03c4 = 59 months)"),
           ("AUC_36", "Time-dependent AUC, 36 months"), ("AUC_48", "Time-dependent AUC, 48 months"),
           ("AUC_59", "Time-dependent AUC, 59 months"), ("IBS_24_59", "Integrated Brier score, 24\u201359 months\u1d43"),
           ("calibration_slope", "Calibration slope\u1d47")]
mnames = [("M1_crude", "M1: Subtype only"), ("M2_age_adjusted", "M2: + Age"),
          ("M3_fully_adjusted", "M3: + Stage, nodes, histology, ethnicity")]
t6_cols = ["Metric"] + [f"{l} apparent" for _, l in mnames[:0]] + [l for _, l in mnames]
r6 = []
for key, lab in metrics:
    row = [lab]
    for mk, _ in mnames:
        s = perf[(perf.model == mk) & (perf.metric == key)].iloc[0]
        row.append(f"{s.corrected:.3f} ({s.apparent:.3f})")
    r6.append(row)
add_table("table6_performance", 6,
          "Discrimination, Overall Accuracy and Calibration of the Grouped-Time Models",
          t6_cols, r6,
          "Values are optimism-corrected estimates (Harrell bootstrap, 200 resamples, all resamples "
          "converged), with apparent estimates in parentheses. Inverse-probability-of-censoring weighted "
          "metrics were truncated at 59.5 months because the censoring distribution reaches zero at 60 "
          "months. \u1d43Lower is better; Kaplan\u2013Meier (null) model = 0.135. \u1d47Ideal value 1; values below 1 "
          "indicate predictions that are slightly too extreme. AUC = area under the receiver operating "
          "characteristic curve. The models were built to estimate associations, not to guide individual "
          "decisions; these metrics show how much of the variation in timing of metastasis the measured "
          "characteristics capture, and would need external validation before any clinical use.")

# ==========================================================================
# TABLE 7 - sensitivity analyses
# ==========================================================================
sens = pd.read_csv(O / "stage10" / "sensitivity_results.csv")
sens["scenario"] = sens.scenario.str.replace("msubtype", "subtype")
snames = {"S0": "S0 Primary analysis",
          "S1": "S1 Stage IV at diagnosis included",
          "S2": "S2 40 records without original ID excluded",
          "S3": "S3 One of each identical-profile pair dropped",
          "S4": "S4 Implausible ages and clinical inconsistencies excluded",
          "S5": "S5 In situ histology excluded",
          "S6": "S6 Other-cause deaths censored (cause-specific)",
          "S7": "S7 Month-60 events censored",
          "S8": "S8 Menopausal status in place of age",
          "S9": "S9 Subtype as originally recorded"}
t7_cols = ["Scenario", "n", "Events", "HER2+ HR [95% CI]", "Triple negative HR [95% CI]", "Conclusion"]
r7 = []
for k, lab in snames.items():
    s = sens[sens.scenario.str.startswith(k + " ")]
    a = s[s.subtype == "HER2+"].iloc[0]
    b = s[s.subtype == "Triple negative"].iloc[0]
    concl = "\u2014" if k == "S0" else ("Same direction; larger" if a.changes_conclusion else "Unchanged")
    r7.append([lab, str(a.n), str(a.events), ci(a.HR_M3, a.M3_low, a.M3_high),
               ci(b.HR_M3, b.M3_low, b.M3_high), concl])
s4 = pd.read_csv(O / "stage10" / "subtype4_M3.csv").set_index("subtype")
add_table("table7_sensitivity", 7,
          "Sensitivity of the Adjusted Subtype Hazard Ratios to Analytic Decisions",
          t7_cols, r7,
          "All scenarios refit the primary grouped-time model with the full adjustment set (model M3); "
          "reference group HR+/HER2\u2212. Pre-specified rule: a scenario changes the conclusion if a 95% CI "
          "includes 1 (direction) or a hazard ratio differs from the primary estimate by more than 25% "
          "(magnitude). No scenario changed the direction. Only S7 exceeded the magnitude threshold, and in "
          "the direction of a stronger association. With the original four-group classification, "
          f"HR+/HER2+ HR = {ci(*s4.loc['HR+/HER2+', ['HR_M3', 'M3_low', 'M3_high']])} and HR\u2212/HER2+ "
          f"HR = {ci(*s4.loc['HR-/HER2+', ['HR_M3', 'M3_low', 'M3_high']])} (4 events in 8 women). "
          "HR = hazard ratio; CI = confidence interval.")

# ==========================================================================
# SUPPLEMENTARY TABLE S1 - estimator comparison
# ==========================================================================
est = pd.read_csv(O / "stage8" / "estimator_summary_M3.csv")
rS1 = []
for (e, h), s in est.groupby(["estimator", "month60_handling"], sort=False):
    a = s[s.term.str.contains("HER2")].iloc[0]
    b = s[s.term.str.contains("Triple")].iloc[0]
    e = e.replace("Royston-Parmar", "Royston\u2013Parmar").replace("(1 knots)", "(1 knot)")
    h = h.replace(",60]", ", 60]")
    rS1.append([e, h, ci(a.HR, a.ci_low, a.ci_high), ci(b.HR, b.ci_low, b.ci_high)])
rS1.insert(2, ["Cox, Breslow ties (R)", "times exact", "2.86", "2.07"])
rS1.insert(3, ["Cox, exact (discrete) likelihood (R)\u1d43", "times exact", "5.05", "3.74"])
add_table("tableS1_estimators", "S1",
          "Adjusted Subtype Hazard Ratios (Model M3) Under Alternative Estimators and Treatments of Month-60 Events",
          ["Estimator", "Month-60 events", "HER2+ HR [95% CI]", "Triple negative HR [95% CI]"], rS1,
          "The grouped-time model (in bold) is the primary estimator. Breslow and exact estimates are "
          "from R survival::coxph (point estimates shown). \u1d43The exact partial likelihood treats tied times "
          "as truly simultaneous and estimates a conditional odds ratio, which exceeds the hazard ratio when "
          "events are common within a month. Weibull and flexible parametric models smooth the baseline "
          "hazard and cannot follow the step at month 60, which attenuates their hazard ratios. Interval-"
          "censored variants assume that month-60 events occurred in (54, 60] or (48, 60] months. Every 95% CI "
          "excluded 1.", bold_rows=[1])

(OUT / "tables.json").write_text(json.dumps(tables, indent=1, ensure_ascii=False))
print("tables written:", list(tables))

# ==========================================================================
# FIGURES
# ==========================================================================
# ---------- Figure 1: STROBE flow diagram ----------
def box(ax, x, y, w, h, text="", fc="white", ec=INK2, fs=8, weight="normal", ha="center"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.8))
    if text:
        ax.text(x if ha == "center" else x - w / 2 + 0.015, y, text, ha=ha, va="center", fontsize=fs,
                weight=weight, linespacing=1.4)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK2,
                                                        shrinkA=0, shrinkB=0, mutation_scale=8))


cnt = pd.crosstab(df.subtype, df[CR])
fig, ax = plt.subplots(figsize=(6.27, 5.3))
ax.set_xlim(0, 1); ax.set_ylim(0.04, 1); ax.axis("off")
box(ax, .30, .94, .50, .08, "Records in the breast cancer dataset\nn = 558 women", weight="bold", fs=8.5)
box(ax, .785, .795, .41, .15,
    "Retained but flagged (sensitivity analyses)\n"
    "\u2022 40 without an original ID (36 in the cohort)\n"
    "\u2022 18 identical to another record except for ID\n"
    "\u2022 25 subtype re-derived from ER, PR and HER2\n"
    "\u2022 7 implausible ages; 9 stage 0/in situ with metastasis", fs=7, ha="left", fc="#fafafa")
box(ax, .785, .625, .41, .065, "Excluded: stage IV at diagnosis\n(metastatic at baseline), n = 60", fs=7.5)
arrow(ax, .30, .90, .30, .5925)
ax.plot([.30, .58], [.795, .795], color=INK2, lw=0.8, ls=(0, (2, 2)))
arrow(ax, .30, .625, .58, .625)
box(ax, .30, .54, .52, .105,
    f"Analytic cohort: stage 0\u2013III at diagnosis\nn = {N} women \u00b7 {int(df[E].sum())} metastasis events\n"
    f"{fu.loc['Overall', 'person_years']:,.0f} person-years of follow-up", weight="bold", fs=8.5)
xs = [.17, .50, .83]
ax.plot([xs[0], xs[-1]], [.46, .46], color=INK2, lw=0.8)
ax.plot([.30, .30], [.4875, .46], color=INK2, lw=0.8)
for x, g in zip(xs, GROUPS):
    arrow(ax, x, .46, x, .405)
    sub = df[df.subtype == g]
    box(ax, x, .28, .29, .25)
    ax.add_patch(Rectangle((x - .145, .399), .29, .006, color=COL[g], lw=0, zorder=3))
    ax.text(x, .375, LAB[g], ha="center", va="center", fontsize=8.5, weight="bold")
    ax.text(x, .348, f"n = {len(sub)}", ha="center", va="center", fontsize=8)
    lines = [("Metastasis events", int(sub[E].sum()), True),
             ("distant metastasis", cnt.loc[g, 1], False),
             ("other-cause death", cnt.loc[g, 2], False),
             ("Recorded at month 60", int(((sub[E] == 1) & (sub[T] == 60)).sum()), True),
             ("Censored (event-free)", int((sub[E] == 0).sum()), True)]
    for j, (lab, v, top) in enumerate(lines):
        yy = .315 - j * .029
        ax.text(x - .125 + (0 if top else .015), yy, lab, ha="left", va="center", fontsize=7.4,
                color=INK if top else INK2)
        ax.text(x + .125, yy, f"{v}", ha="right", va="center", fontsize=7.4, color=INK if top else INK2)
ax.text(.5, .15, "Subtype from immunohistochemistry: HR+ = oestrogen and/or progesterone receptor positive. "
        "HER2+ combines HR+/HER2+ (n = 115)\nand HR\u2212/HER2+ (n = 8). Follow-up ended at 60 months; "
        "\u2018other-cause death\u2019 follows the dataset\u2019s competing-risk classification.",
        ha="center", va="top", fontsize=6.8, color=INK2, linespacing=1.4)
save(fig, "figure1_flow")

# ---------- Figure 2: cumulative incidence (Aalen-Johansen) ----------
def aj_exact(time, status, cause):
    time, status = np.asarray(time, float), np.asarray(status)
    ut = np.unique(time)
    n_at = np.array([(time >= t).sum() for t in ut])
    d_all = np.array([((time == t) & (status > 0)).sum() for t in ut])
    d_k = np.array([((time == t) & (status == cause)).sum() for t in ut])
    S = np.cumprod(1 - d_all / n_at)
    cif_ = np.cumsum(np.r_[1, S[:-1]] * d_k / n_at)
    return pd.Series(cif_, index=ut)


grid = np.arange(0, 61)


def on_grid(c):
    return np.array([c[c.index <= t].iloc[-1] if (c.index <= t).any() else 0.0 for t in grid])


def cif_bands(t, s, cause, B=500):
    e0 = on_grid(aj_exact(t, s, cause))
    bs = np.empty((B, len(grid)))
    for b in range(B):
        i = rng.integers(0, len(t), len(t))
        bs[b] = on_grid(aj_exact(t[i], s[i], cause))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return e0, lo, hi


curves = {}
for g in GROUPS:
    d = df[df.subtype == g]
    for cause in (1, 2):
        curves[(g, cause)] = cif_bands(d[T].values, d[CR].values, cause)
pd.DataFrame({f"{g}|{c}|{k}": v for (g, c), arr in curves.items() for k, v in zip(["est", "lo", "hi"], arr)},
             index=grid).to_csv(TAB / "figure2_cif_curves.csv")

fig = plt.figure(figsize=(6.27, 4.6))
gs = fig.add_gridspec(2, 2, height_ratios=[4.0, 1.05], width_ratios=[1.85, 1], hspace=0.40, wspace=0.62,
                      left=0.20, right=0.92)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axR = fig.add_subplot(gs[1, 0])
for ax, cause, ttl, ymax in [(axA, 1, "A  Distant metastasis", .9),
                             (axB, 2, "B  Other-cause death without metastasis", .3)]:
    ax.axvspan(59, 60.6, color="#f0f0f0", lw=0, zorder=0)
    for g in GROUPS:
        cest, lo, hi = curves[(g, cause)]
        ax.fill_between(grid, lo, hi, step="post", color=COL[g], alpha=.12, lw=0)
        ax.step(grid, cest, where="post", color=COL[g], lw=1.8, solid_joinstyle="round")
        ax.plot(60, cest[-1], "o", ms=5.5, color=COL[g], mec="white", mew=1.2, zorder=4, clip_on=False)
    ax.set_xlim(0, 60.6); ax.set_ylim(0, ymax)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(12))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(ttl, fontsize=9, pad=8)
    ax.set_xlabel("Months since diagnosis")
axA.set_ylabel("Cumulative incidence")
for g in GROUPS:
    y = curves[(g, 1)][0][-1]
    axA.annotate(f"{LAB[g]}\n{100 * y:.0f}% at 60 mo", (60.6, y), xytext=(7, 0), textcoords="offset points",
                 va="center", fontsize=7.4, color=INK, annotation_clip=False, linespacing=1.2)
axA.text(59.8, 1.01, "Month-60\nassessment", transform=axA.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK2)
v59 = {g: 100 * curves[(g, 1)][0][59] for g in GROUPS}
axA.text(1.5, .86, "At 59 months", fontsize=7.2, color=INK, va="top", weight="bold")
for i, g in enumerate(GROUPS):
    axA.plot([1.5, 4.5], [.80 - i * .055] * 2, color=COL[g], lw=2)
    axA.text(5.5, .80 - i * .055, f"{LAB[g]}  {v59[g]:.0f}%", fontsize=7.2, va="center", color=INK)
for g in GROUPS:
    y = curves[(g, 2)][0][-1]
    axB.annotate(f"{100 * y:.0f}%", (60.6, y), xytext=(6, 0), textcoords="offset points", va="center",
                 fontsize=7.3, color=INK, annotation_clip=False)
for i, g in enumerate(GROUPS):
    axB.plot([3, 9], [.278 - i * .024] * 2, color=COL[g], lw=2)
    axB.text(10.5, .278 - i * .024, LAB[g], va="center", fontsize=7.4)
# numbers at risk (aligned to panel A x-axis)
axR.set_xlim(axA.get_xlim()); axR.set_ylim(-.4, 3.0); axR.axis("off")
from matplotlib.transforms import blended_transform_factory
tr = blended_transform_factory(fig.transFigure, axR.transData)
axR.text(0.0, 2.75, "Number at risk", transform=tr, fontsize=7.5, weight="bold", ha="left", va="center")
for i, g in enumerate(GROUPS):
    y = 1.85 - i * .85
    axR.plot([0.0, 0.035], [y, y], transform=tr, color=COL[g], lw=2.2, clip_on=False)
    axR.text(0.045, y, LAB[g], transform=tr, fontsize=7.2, va="center", ha="left")
    tt = df.loc[df.subtype == g, T].values
    for m in range(0, 61, 12):
        axR.text(m, y, f"{(tt >= m).sum()}", ha="center", va="center", fontsize=7.2, color=INK)
save(fig, "figure2_cumulative_incidence")

# ---------- Figure 3: forest plot of adjusted HRs ----------
pr = forest_rows
fig, ax = plt.subplots(figsize=(6.27, 4.9))
ypos = np.arange(len(pr))[::-1]
ax.set_xscale("log"); ax.set_xlim(0.3, 30)
ax.axvline(1, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1)
for y, (kind, lab, val, colr) in zip(ypos, pr):
    if kind == "head":
        ax.text(0.012, y, lab, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8,
                weight="bold")
        continue
    ax.text(0.03, y, lab, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8)
    if kind == "ref":
        ax.plot(1, y, marker="D", ms=4.5, mfc="white", mec=colr, mew=1.2, zorder=3)
        ax.text(1.04, y, "Reference", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=7.6, color=INK2)
        continue
    hr, lo, hi, p = val
    ax.hlines(y, lo, hi, color=colr, lw=1.6, zorder=2)
    ax.plot(hr, y, "o", ms=6.5, color=colr, mec="white", mew=1.2, zorder=3)
    ax.text(1.04, y, f"{hr:.2f} ({lo:.2f}\u2013{hi:.2f})", transform=ax.get_yaxis_transform(), ha="left",
            va="center", fontsize=7.6)
    ax.text(1.36, y, fp(p), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.6)
ax.text(1.04, len(pr) - .1, "HR (95% CI)", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
        fontsize=7.8, weight="bold")
ax.text(1.36, len(pr) - .1, "p", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
        fontsize=7.8, weight="bold", style="italic")
ax.set_ylim(-0.8, len(pr) - .1)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
ax.grid(axis="x", color=GRID, lw=0.6, which="major"); ax.set_axisbelow(True)
ax.set_xlabel("Adjusted hazard ratio for metastasis (log scale)")
ax.text(0.95, len(pr) - .1, "\u2190 Lower hazard", ha="right", va="bottom", fontsize=7, color=INK2)
ax.text(1.05, len(pr) - .1, "Higher hazard \u2192", ha="left", va="bottom", fontsize=7, color=INK2)
fig.subplots_adjust(left=0.27, right=0.70)
ax.set_position([0.27, 0.13, 0.43, 0.83])
# move labels into the left margin: labels were placed in axes coords (0.012/0.03) -> shift
for t in ax.texts:
    x, y = t.get_position()
    if t.get_transform() == ax.get_yaxis_transform() and x < 0.1:
        t.set_x(x - 0.62)
save(fig, "figure3_forest_adjusted")

# ---------- Figure 4: time-varying subtype HR ----------
fig, axs = plt.subplots(1, 2, figsize=(6.27, 3.2), sharey=True)
xp = np.arange(3)
for ax, mdl, ttl in [(axs[0], "M2_age_adjusted", "A  Adjusted for age"),
                     (axs[1], "M3_fully_adjusted", "B  Fully adjusted")]:
    ax.set_yscale("log")
    ax.axhline(1, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1)
    for off, g in [(-.12, "HER2+"), (.12, "Triple negative")]:
        s = pw[(pw.model == mdl) & (pw["sub"] == g)].set_index("period").loc[periods]
        ax.vlines(xp + off, s.ci_low, s.ci_high, color=COL[g], lw=1.6)
        ax.plot(xp + off, s.HR, "o", ms=7, color=COL[g], mec="white", mew=1.2, zorder=3)
        for x, h in zip(xp + off, s.HR):
            ax.text(x + (-.07 if off < 0 else .07), h, f"{h:.1f}", ha="right" if off < 0 else "left",
                    va="center", fontsize=7, color=INK)
    ax.set_xticks(xp, ["0\u201336", "37\u201359", "60"])
    ax.set_xlim(-.55, 2.55)
    ax.set_xlabel("Months since diagnosis")
    ax.set_title(ttl, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=.6, which="major"); ax.set_axisbelow(True)
    ax.text(.98, .03, f"Interaction LRT: \u03c7\u00b2(4) = {lrt.loc[mdl, 'LR']:.1f}, p = {fp(lrt.loc[mdl, 'p'])}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK2, style="normal")
axs[0].set_ylim(0.6, 90)
axs[0].set_yticks([1, 2, 5, 10, 20, 50]); axs[0].yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
axs[0].yaxis.set_minor_formatter(mticker.NullFormatter())
axs[0].set_ylabel("Hazard ratio vs HR+/HER2\u2212 (log scale)")
for i, g in enumerate(["HER2+", "Triple negative"]):
    axs[0].plot([.05 + i * .3], [.93], "o", ms=6, color=COL[g], mec="white", mew=1, transform=axs[0].transAxes)
    axs[0].text(.075 + i * .3, .93, LAB[g], transform=axs[0].transAxes, va="center", fontsize=7.6)
fig.subplots_adjust(wspace=0.08)
save(fig, "figure4_time_varying_hr")

# ---------- Figure 5: robustness (sensitivity + estimators) ----------
fig = plt.figure(figsize=(6.27, 7.0))
gsr = fig.add_gridspec(2, 2, height_ratios=[10, 8], hspace=0.30, wspace=0.08, left=0.42, right=0.98, bottom=0.1)
prim = {g: sens[(sens.scenario.str.startswith("S0")) & (sens.subtype == g)].iloc[0].HR_M3
        for g in ["HER2+", "Triple negative"]}
sc_lab = [v[3:] if k != "S0" else "Primary analysis" for k, v in snames.items()]
est_rows = list(est.groupby(["estimator", "month60_handling"], sort=False))
est_lab = [f"{e.replace(' (PH form)', '').replace('Grouped-time PH (cloglog)', 'Grouped-time PH (primary)')}; "
           f"{h.replace('times grouped by month', 'monthly').replace('times exact', 'exact times')}" for (e, h), _ in est_rows]
for col, g in enumerate(["HER2+", "Triple negative"]):
    for row, (labels, getter, ttl) in enumerate([
        (sc_lab, lambda k: sens[(sens.scenario.str.startswith(k + " ")) & (sens.subtype == g)].iloc[0][
            ["HR_M3", "M3_low", "M3_high"]].values, "Data and definition scenarios"),
        (est_lab, None, "Estimators")]):
        ax = fig.add_subplot(gsr[row, col])
        ax.set_xscale("log"); ax.set_xlim(0.9, 16)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.axvspan(prim[g] / 1.25, prim[g] * 1.25, color=COL[g], alpha=.10, lw=0)
        ax.axvline(prim[g], color=COL[g], lw=1, alpha=.8)
        ax.axvline(1, color=INK2, lw=1, ls=(0, (6, 4)))
        if row == 0:
            vals = [getter(k) for k in snames]
        else:
            vals = []
            for (e, h), s in est_rows:
                r = s[s.term.str.contains("HER2" if g == "HER2+" else "Triple")].iloc[0]
                vals.append([r.HR, r.ci_low, r.ci_high])
        yy = np.arange(len(vals))[::-1]
        for y, (h, lo, hi), lab in zip(yy, vals, labels):
            primary = (row == 0 and lab == "Primary analysis") or (row == 1 and lab.startswith("Grouped"))
            ax.hlines(y, lo, hi, color=COL[g] if primary else "#4d4d4d", lw=1.5)
            ax.plot(h, y, "D" if primary else "o", ms=6 if primary else 5.5,
                    color=COL[g] if primary else "#4d4d4d", mec="white", mew=1)
        ax.set_ylim(-.7, len(vals) - .3)
        ax.set_yticks(yy, labels if col == 0 else [""] * len(labels), fontsize=7.4)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([1, 2, 4, 8, 16]); ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
        if row == 0:
            ax.set_title(f"{'AB'[col]}  {LAB[g]}: data scenarios", fontsize=8.5)
        else:
            ax.set_title(f"{'CD'[col]}  {LAB[g]}: estimators", fontsize=8.5)
        if col == 0:
            ax.spines["left"].set_visible(False)
        else:
            ax.spines["left"].set_visible(False)
fig.text(0.70, 0.045, "Adjusted hazard ratio vs HR+/HER2\u2212 (log scale)", ha="center", fontsize=8.5)
fig.text(0.70, 0.005, "Shaded band: primary estimate \u00b125% (pre-specified threshold).\n"
         "Dashed line: hazard ratio of 1. Diamond: primary analysis.", ha="center", fontsize=7, color=INK2)
save(fig, "figure5_robustness")

# ---------- Supplementary Figure S1: calibration and discrimination ----------
cal = pd.read_csv(O / "stage9" / "calibration_M3.csv")
fig, axs = plt.subplots(1, 3, figsize=(6.27, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1], wspace=.7))
for ax, m, ttl in [(axs[0], 36, "A  Calibration at 36 months"), (axs[1], 59, "B  Calibration at 59 months")]:
    s = cal[cal.month == m]
    pr_, ob, lo, hi = 1 - s.predicted_S, 1 - s.observed_S, 1 - s.obs_ci_high, 1 - s.obs_ci_low
    lim = .85
    ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls=(0, (6, 4)))
    ax.vlines(pr_, lo, hi, color="#257de0", lw=1.4)
    ax.plot(pr_, ob, "o", ms=6, color="#257de0", mec="white", mew=1.1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1, 0)); ax.yaxis.set_major_formatter(mticker.PercentFormatter(1, 0))
    ax.set_xlabel("Predicted risk"); ax.set_title(ttl, fontsize=8.6)
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_aspect("equal")
axs[0].set_ylabel("Observed risk (KM)")
ax = axs[2]
mets = [("Uno_C_tau59", "Uno's C"), ("AUC_36", "AUC 36 mo"), ("AUC_48", "AUC 48 mo"), ("AUC_59", "AUC 59 mo")]
shade = {"M1_crude": "#b3cdf3", "M2_age_adjusted": "#6fa3ea", "M3_fully_adjusted": "#1a5fb4"}
for j, (mk, ml) in enumerate(mets):
    for i, (mod, _) in enumerate(mnames):
        v = perf[(perf.model == mod) & (perf.metric == mk)].iloc[0].corrected
        ax.plot(v, j + (i - 1) * .22, "o", ms=6, color=shade[mod], mec="white", mew=1)
ax.set_yticks(range(len(mets)), [m[1] for m in mets])
ax.set_xlim(.5, .9); ax.set_ylim(3.6, -1.6)
ax.set_xlabel("Optimism-corrected value"); ax.set_title("C  Discrimination", fontsize=8.6)
ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
for i, (mod, lab) in enumerate([("M1_crude", "M1 subtype"), ("M2_age_adjusted", "M2 + age"),
                                ("M3_fully_adjusted", "M3 full")]):
    ax.plot([.52], [3.75 + i * .0], "o", alpha=0)
ax.legend(handles=[plt.Line2D([], [], ls="", marker="o", ms=6, color=shade[m], mec="white", label=l)
                   for m, l in [("M1_crude", "M1: subtype"), ("M2_age_adjusted", "M2: + age"),
                                ("M3_fully_adjusted", "M3: full")]],
          loc="upper left", bbox_to_anchor=(-.02, 1.0), ncol=1, fontsize=6.8, handletextpad=.2, columnspacing=.8)
save(fig, "figureS1_performance")
pd.DataFrame(FIG_SPECS).to_csv(FIG / "figure_specifications.csv", index=False)
print(pd.DataFrame(FIG_SPECS))
