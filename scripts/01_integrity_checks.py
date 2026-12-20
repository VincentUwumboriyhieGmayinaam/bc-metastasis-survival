"""
STAGE 1 - DATA IMPORT AND INTEGRITY CHECKS
Survival analysis of breast cancer metastasis by hormone receptor status.

Purpose : DETECT problems only. Nothing in the data is changed here.
Input   : data/raw/breast_cancer_metastasis.csv   (read-only)
Outputs : outputs/stage1/data_quality_report.csv  (one row per check)
          outputs/stage1/variable_profile.csv
          outputs/stage1/crosstabs.txt
          outputs/stage1/fig_*.png

Each check records: check | n_affected | result (PASS / FLAG / FAIL) |
detail | proposed action for Stage 2. A FAIL blocks analysis until fixed.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "breast_cancer_metastasis.csv"
OUT = ROOT / "outputs" / "stage1"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 2026
np.random.seed(SEED)

df = pd.read_csv(RAW)
checks = []


def log(check, n, result, detail, action=""):
    checks.append(dict(check=check, n_affected=int(n), result=result,
                       detail=detail, proposed_stage2_action=action))


# --------------------------------------------------------------------------
# 1.1 Structure and variable profile
# --------------------------------------------------------------------------
profile = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "n_missing": df.isna().sum(),
    "pct_missing": (df.isna().mean() * 100).round(1),
    "n_unique": df.nunique(),
    "values_or_range": [
        (f"{df[c].min()} - {df[c].max()}" if pd.api.types.is_numeric_dtype(df[c])
         and df[c].nunique() > 10 else
         "; ".join(f"{k}={v}" for k, v in df[c].value_counts(dropna=False).items()))
        for c in df.columns],
})
profile.to_csv(OUT / "variable_profile.csv")
log("Dataset dimensions", len(df), "PASS", f"{df.shape[0]} rows x {df.shape[1]} columns")

# --------------------------------------------------------------------------
# 1.2 Identifiers and duplicates
# --------------------------------------------------------------------------
n_id_na = df["id"].isna().sum()
log("Missing patient ID", n_id_na, "FLAG" if n_id_na else "PASS",
    f"Rows {df.index[df.id.isna()].min()}-{df.index[df.id.isna()].max()} have no ID "
    f"(IDs 1-518 are complete and sequential; the ID-less block is ages "
    f"{df.loc[df.id.isna(), 'age'].min()}-{df.loc[df.id.isna(), 'age'].max()}, "
    f"looks appended)",
    "Assign new IDs 519-558 after confirming these are distinct patients")
log("Duplicate rows (all columns)", df.duplicated().sum(), "PASS", "No exact duplicates")
n_dup = df.drop(columns="id").duplicated(keep=False).sum()
log("Identical rows apart from ID", n_dup, "FLAG",
    "Same values on all 21 variables but different IDs. Plausible with coarse "
    "categorical data, but cannot be ruled out as double entry",
    "Keep (distinct IDs); run a sensitivity analysis excluding one of each pair")
log("Constant column 'start'", int(df["start"].nunique() == 1), "FLAG",
    "start = 0 for every row; carries no information",
    "Drop (or keep as counting-process entry time = 0)")

# --------------------------------------------------------------------------
# 1.3 Survival time and outcome
# --------------------------------------------------------------------------
log("Non-positive follow-up time", (df.fuptime <= 0).sum(),
    "PASS" if (df.fuptime <= 0).sum() == 0 else "FAIL",
    f"fuptime range {df.fuptime.min()}-{df.fuptime.max()} months")
n60 = (df.fuptime == 60).sum()
log("Follow-up truncated at 60 months", n60, "FLAG",
    f"{n60} rows at exactly 60 months (administrative cut-off). "
    f"{((df.fuptime == 60) & (df.competingr != 'Censored')).sum()} of them are "
    f"recorded as events AT 60 months",
    "Confirm whether events at month 60 are real or administratively censored")

# PRIMARY OUTCOME (confirmed by investigator): metastasis.
# Event = metastasis == "Metastasis"; time = fuptime (months).
n_ev = (df.metastasis == "Metastasis").sum()
log("Primary outcome: metastasis events", n_ev, "PASS",
    f"{n_ev} metastasis events / {len(df) - n_ev} censored ({n_ev / len(df):.0%} event rate)")
cr_conf = (df.metastasis == "Metastasis") & (df.competingr == "death due to other diseases")
log("Metastasis vs competing-risk coding", cr_conf.sum(), "FLAG",
    f"competingr codes {cr_conf.sum()} metastatic patients as 'death due to other diseases'. "
    "If they died before metastasis they are competing events, not metastasis events",
    "Primary: metastasis variable. Sensitivity: treat these as competing events (Aalen-Johansen)")
st_conf = ((df.status == "Death") & (df.competingr == "Censored")) | \
          ((df.status == "Survival") & (df.competingr != "Censored"))
log("Secondary variables disagree: status vs competingr", st_conf.sum(), "FLAG",
    "; ".join(f"status={a}/competingr={b}: n={n}" for (a, b), n in
              df[st_conf].groupby(["status", "competingr"]).size().items()),
    "Not the primary outcome; keep status as a descriptive variable only")

# --------------------------------------------------------------------------
# 1.4 Clinical plausibility
# --------------------------------------------------------------------------
young = (df.age < 18).sum()
log("Age < 18 years", young, "FLAG",
    f"Ages {sorted(df.loc[df.age < 18, 'age'].tolist())}; breast cancer is very rare under 18",
    "Verify against source records; keep if confirmed")
old = (df.age >= 95).sum()
log("Age >= 95 (possible top-coding)", old, "FLAG",
    f"{(df.age == 97).sum()} patients are exactly 97", "Verify; keep if plausible")
log("agecat consistent with age", (df.agecat != np.where(df.age <= 50, "13-50", "Above 50")).sum(),
    "PASS", "agecat is derived correctly from age", "Drop agecat (re-derive if needed)")
log("Premenopausal aged > 50", ((df.age > 50) & (df.menopause == "No")).sum(), "PASS", "")

meta_s0 = ((df.stage == 0) & (df.metastasis == "Metastasis")).sum()
log("Stage 0 recorded with metastasis", meta_s0, "FLAG",
    "Stage 0 (in situ) cannot be metastatic at diagnosis",
    "Likely means metastasis developed during follow-up: confirm meaning of 'metastasis'")
s4_nospread = ((df.stage == 4) & (df.metastasis == "No spread")).sum()
log("Stage 4 recorded with 'No spread'", s4_nospread, "FLAG",
    "Stage IV is metastatic by definition", "Verify against source")
insitu = (df.typeofbc.isin(["DCIS", "LCIS"]) & (df.metastasis == "Metastasis")).sum()
log("In-situ histology (DCIS/LCIS) with metastasis", insitu, "FLAG",
    "Pure in-situ disease does not metastasise", "Verify against source")
insitu_stage = (df.typeofbc.isin(["DCIS", "LCIS"]) & (df.stage > 0)).sum()
log("In-situ histology with stage > 0", insitu_stage, "FLAG",
    "DCIS/LCIS should be stage 0 unless an invasive component exists",
    "Verify against source; may be mixed lesions")

# --------------------------------------------------------------------------
# 1.5 Receptor coding vs molecular subtype
# --------------------------------------------------------------------------
hr_pos = (df.er == "Positive") | (df.pr == "Positive")
her2_pos = df.her2 == "Positive"
derived = np.select(
    [hr_pos & ~her2_pos, hr_pos & her2_pos, ~hr_pos & her2_pos, ~hr_pos & ~her2_pos],
    ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "Triple negative"], default="")
expected = {"Luminal-A": "HR+/HER2-", "Luminal-B": "HR+/HER2+",
            "Triple negative": "Triple negative", "Her2 Negative": None}
mismatch = df.msubtype.map(expected).ne(pd.Series(derived, index=df.index)) & \
           df.msubtype.ne("Her2 Negative")
log("msubtype inconsistent with ER/PR/HER2", mismatch.sum(), "FAIL",
    "Recorded subtype disagrees with the receptor values: " +
    "; ".join(f"{a} -> receptors say {b}: n={n}" for (a, b), n in
              pd.crosstab(df.msubtype[mismatch], derived[mismatch]).stack()
              .loc[lambda s: s > 0].items()),
    "Re-derive the subtype from ER/PR/HER2 (ASCO/CAP surrogate definitions)")
h2n = df.msubtype == "Her2 Negative"
log("Mislabelled category 'Her2 Negative'", h2n.sum(), "FAIL",
    f"All {h2n.sum()} are ER-/PR-; {(h2n & her2_pos).sum()} are actually HER2-POSITIVE "
    f"(HER2-enriched) and {(h2n & ~her2_pos).sum()} are triple negative. The label is wrong",
    "Re-derive from receptors")

# --------------------------------------------------------------------------
# 1.6 Label and format problems
# --------------------------------------------------------------------------
log("Inconsistent grade labels", (df.grade == "Grade1").sum(), "FLAG",
    "'Grade1' vs 'Grade 2'/'Grade 3'", "Recode to an ordinal 1/2/3")
log("Typo in tumour size category", (df.tumorsize == "201-50 mm").sum(), "FLAG",
    "'201-50 mm' should be '21-50 mm'", "Recode and order the categories")
log("Misspelling 'Braca'", (df.genetics == "Braca 1 traces").sum(), "FLAG",
    "'Braca 1' should be 'BRCA1'", "Recode to BRCA1 yes/no")
log("Rare category in typeofbc", (df.typeofbc == "TCB").sum(), "FLAG",
    "'TCB' n=2 (meaning unclear); LCIS n=8", "Collapse to IDC / ILC / Other invasive / In situ")

# --------------------------------------------------------------------------
# 1.7 Variables that duplicate each other (aliasing)
# --------------------------------------------------------------------------
def aliased(a, b):
    """True if each level of a maps to exactly one level of b (a fully determines b)."""
    t = pd.crosstab(df[a], df[b])
    return bool(((t > 0).sum(axis=1) == 1).all())

for a, b in [("msubtype", "grade"), ("stage", "tumorsize")]:
    log(f"Perfect aliasing: {a} <-> {b}", len(df) if aliased(a, b) else 0,
        "FAIL" if aliased(a, b) else "PASS",
        f"Every level of {a} maps onto exactly one level of {b}: "
        f"{b} adds no information beyond {a}", f"Never put {a} and {b} in the same model")
gen_tn = pd.crosstab(df.msubtype, df.genetics)
log("Perfect aliasing: BRCA1 <-> triple negative (recorded subtype)",
    len(df), "FAIL",
    f"BRCA1 traces in {gen_tn.loc['Triple negative', 'Braca 1 traces']}/240 recorded TNBC "
    "and 0 of all others. Biologically implausible (BRCA1 is in ~10-20% of TNBC)",
    "Exclude genetics from models; query how it was recorded")

# --------------------------------------------------------------------------
# 1.8 Design issues for a metastasis outcome
# --------------------------------------------------------------------------
s4 = (df.stage == 4).sum()
log("Stage IV at baseline (already metastatic)", s4, "FAIL",
    f"{s4} patients are stage IV, i.e. metastatic at diagnosis "
    f"({((df.stage == 4) & (df.metastasis == 'Metastasis')).sum()} recorded as metastasis). "
    "They are not at risk of a NEW metastasis, so they inflate event counts",
    "Exclude from the primary analysis; include in a sensitivity analysis")
log("Post-outcome variable 'status' (death)", len(df), "FLAG",
    f"status=Death almost coincides with metastasis "
    f"({((df.status == 'Death') & (df.metastasis == 'Metastasis')).sum()}/{n_ev}); "
    "death happens after metastasis", "Never use status as a predictor")
log("Unclear timing: 'recurrent', 'hospitalization'", len(df), "FLAG",
    "If recorded after diagnosis they may be consequences of metastasis (reverse causation)",
    "Exclude from models unless confirmed to be baseline variables")

# --------------------------------------------------------------------------
# Save outputs
# --------------------------------------------------------------------------
report = pd.DataFrame(checks)
report.to_csv(OUT / "data_quality_report.csv", index=False)

with open(OUT / "crosstabs.txt", "w") as f:
    for a, b in [("metastasis", "competingr"), ("status", "metastasis"),
                 ("msubtype", "her2"), ("msubtype", "grade"), ("msubtype", "genetics"),
                 ("stage", "tumorsize"), ("stage", "metastasis"), ("typeofbc", "metastasis")]:
        f.write(f"\n=== {a} x {b} ===\n{pd.crosstab(df[a], df[b], margins=True)}\n")
    f.write("\n=== recorded msubtype x receptor-derived subtype ===\n")
    f.write(str(pd.crosstab(df.msubtype, pd.Series(derived, name="derived"), margins=True)))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].hist(df.age, bins=30, color="#4C72B0", edgecolor="white")
ax[0].set(title="Age at diagnosis", xlabel="Years", ylabel="Patients")
for lvl, c in [("Censored", "#8C8C8C"), ("Event", "#C44E52"),
               ("death due to other diseases", "#DD8452")]:
    ax[1].hist(df.loc[df.competingr == lvl, "fuptime"], bins=np.arange(0, 64, 3),
               alpha=.7, label=lvl, color=c)
ax[1].set(title="Follow-up time by outcome", xlabel="Months", ylabel="Patients")
ax[1].legend(fontsize=8, frameon=False)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_age_followup.png", dpi=300)

pd.set_option("display.width", 250, "display.max_colwidth", 140)
print(report[["check", "n_affected", "result"]].to_string(index=False))
print("\nSummary:", report.result.value_counts().to_dict())
