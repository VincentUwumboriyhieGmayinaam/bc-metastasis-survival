"""
STAGE 2 - DATA CLEANING
Survival analysis of breast cancer metastasis by hormone receptor status.

Fixes the problems found in Stage 1 and records every change.
The raw file is never modified.

PRIMARY OUTCOME : metastasis (event = 1), time = fuptime in months.
Time origin     : ASSUMED to be breast cancer diagnosis (to be confirmed).

Input   : data/raw/breast_cancer_metastasis.csv
Outputs : data/clean/bc_clean_all.csv        all 558 records, cleaned + flags
          data/clean/bc_analysis.csv         analysis cohort after eligibility
          outputs/stage2/cleaning_log.csv     every change: step, n affected, reason
          outputs/stage2/data_dictionary.csv
          outputs/stage2/flow_diagram.png     participant flow (STROBE)
          outputs/stage2/post_cleaning_checks.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==========================================================================
# DECISIONS: change here and re-run. Each one is written to the cleaning log.
# ==========================================================================
CONFIG = {
    # Stage IV at diagnosis = already metastatic, so not at risk of the outcome.
    "exclude_stage_iv": True,
    # Patients aged < 18: keep unless the source records show an entry error.
    "exclude_age_under_18": False,
    # Rows identical apart from ID: keep (distinct IDs); flagged for sensitivity.
    "drop_identical_profiles": False,
    # Primary subtype has 3 groups: HR-/HER2+ is too small (n=8), so it merges with HR+/HER2+.
    "subtype_reference": "HR+/HER2-",
}

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "breast_cancer_metastasis.csv"
OUT = ROOT / "outputs" / "stage2"
CLEAN = ROOT / "data" / "clean"
OUT.mkdir(parents=True, exist_ok=True)
CLEAN.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(RAW)
df = raw.copy()
log = []


def record(step, variable, n, change, reason):
    log.append(dict(step=step, variable=variable, n_affected=int(n),
                    change=change, reason=reason))


record("0", "-", 0, "CONFIG: " + "; ".join(f"{k}={v}" for k, v in CONFIG.items()),
       "Analyst decisions for this run")

# --------------------------------------------------------------------------
# 2.1 Identifiers
# --------------------------------------------------------------------------
no_id = df["id"].isna()
df["flag_no_original_id"] = no_id.astype(int)
df.loc[no_id, "id"] = np.arange(df["id"].max() + 1, df["id"].max() + 1 + no_id.sum())
df["id"] = df["id"].astype(int)
record("2.1", "id", no_id.sum(), "Assigned new IDs 519-558",
       "Rows had no ID; assumed distinct patients (flag_no_original_id = 1)")

ident = df.drop(columns=["id", "flag_no_original_id"]).duplicated(keep=False)
df["flag_identical_profile"] = ident.astype(int)
record("2.1", "flag_identical_profile", ident.sum(), "Flagged (kept)",
       "Identical on all variables except ID; excluded in a sensitivity analysis")

# --------------------------------------------------------------------------
# 2.2 Outcome and time
# --------------------------------------------------------------------------
df["time_months"] = df["fuptime"].astype(float)
df["event_metastasis"] = (df["metastasis"] == "Metastasis").astype(int)
record("2.2", "event_metastasis", df.event_metastasis.sum(),
       "1 = Metastasis, 0 = No spread (censored)", "PRIMARY outcome")

# Competing-risk version (sensitivity): 1 = metastasis, 2 = death from other disease
df["event_cr"] = np.select(
    [df.competingr == "death due to other diseases", df.event_metastasis == 1],
    [2, 1], default=0)
record("2.2", "event_cr", (df.event_cr == 2).sum(),
       "0 censored / 1 metastasis / 2 other-cause death",
       "SENSITIVITY outcome: competingr says these died of other diseases")
df["death"] = (df["status"] == "Death").astype(int)
record("2.2", "death", df.death.sum(), "Kept as descriptive only",
       "Death follows metastasis (post-outcome): never a predictor")

# --------------------------------------------------------------------------
# 2.3 Hormone receptors and molecular subtype (re-derived)
# --------------------------------------------------------------------------
for v in ["er", "pr", "her2"]:
    df[f"{v}_pos"] = (df[v] == "Positive").astype(int)
df["hr_pos"] = ((df.er_pos == 1) | (df.pr_pos == 1)).astype(int)

df["subtype4"] = np.select(
    [(df.hr_pos == 1) & (df.her2_pos == 0), (df.hr_pos == 1) & (df.her2_pos == 1),
     (df.hr_pos == 0) & (df.her2_pos == 1)],
    ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+"], default="Triple negative")
df["subtype"] = df["subtype4"].replace({"HR+/HER2+": "HER2+", "HR-/HER2+": "HER2+"})
lvl3 = [CONFIG["subtype_reference"], "HER2+", "Triple negative"]
df["subtype"] = pd.Categorical(df["subtype"], categories=lvl3)
df["subtype4"] = pd.Categorical(
    df["subtype4"], categories=["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "Triple negative"])

recorded_map = {"Luminal-A": "HR+/HER2-", "Luminal-B": "HR+/HER2+",
                "Triple negative": "Triple negative", "Her2 Negative": "?"}
changed = df.msubtype.map(recorded_map).astype(str).ne(df.subtype4.astype(str))
df["flag_subtype_reclassified"] = changed.astype(int)
df = df.rename(columns={"msubtype": "subtype_recorded"})
record("2.3", "subtype", changed.sum(),
       "Re-derived from ER/PR/HER2 (HR+ = ER+ or PR+)",
       "Recorded msubtype contradicted the receptors; 'Her2 Negative' was mislabelled")
record("2.3", "subtype", (df.subtype4 == "HR-/HER2+").sum(),
       "HR-/HER2+ merged with HR+/HER2+ into 'HER2+' (subtype)",
       "Too few patients for a separate group; the 4-group version is kept as subtype4")

# --------------------------------------------------------------------------
# 2.4 Recode labels, fix typos, order categories
# --------------------------------------------------------------------------
df["grade"] = df["grade"].str.replace(" ", "").str.replace("Grade", "").astype(int)
record("2.4", "grade", (raw.grade == "Grade1").sum(), "'Grade1' etc. -> integer 1/2/3",
       "Inconsistent labels")

size_map = {"5-10 mm": "5-10", "11-20 mm": "11-20", "201-50 mm": "21-50",
            "51-60 mm": "51-60", "Above 60 mm": ">60"}
df["tumor_size_mm"] = pd.Categorical(df.tumorsize.map(size_map),
                                     categories=list(size_map.values()), ordered=True)
record("2.4", "tumor_size_mm", (raw.tumorsize == "201-50 mm").sum(),
       "'201-50 mm' -> '21-50'; ordered", "Typo")

df["brca1"] = (df.genetics == "Braca 1 traces").astype(int)
record("2.4", "brca1", df.brca1.sum(), "'Braca 1 traces' -> brca1 = 1", "Misspelling")

hist_map = {"IDC": "IDC", "ILC": "ILC", "IBC": "Other invasive", "MBC": "Other invasive",
            "TCB": "Other invasive", "DCIS": "In situ", "LCIS": "In situ"}
df["histology"] = pd.Categorical(df.typeofbc.map(hist_map),
                                 categories=["IDC", "ILC", "Other invasive", "In situ"])
record("2.4", "histology", raw.typeofbc.isin(["IBC", "MBC", "TCB", "DCIS", "LCIS"]).sum(),
       "7 types -> IDC / ILC / Other invasive / In situ", "Sparse categories (TCB n=2, LCIS n=8)")

df["stage"] = df["stage"].astype(int)
df["node_cat"] = df["lymphnode"].astype(int)
df["age_over50"] = (df.age > 50).astype(int)
df["postmenopausal"] = (df.menopause == "Yes").astype(int)
for v in ["recurrent", "hospitalization"]:
    df[v] = (df[v] == "Yes").astype(int)
df["ethnicity"] = pd.Categorical(df.ethnicity, categories=["Akan", "Ewe", "Ga/Adangbe", "Other"])
record("2.4", "binary variables", len(df),
       "Yes/No -> 1/0 (postmenopausal, recurrent, hospitalization); ethnicity reference = Akan",
       "Model-ready coding")

# --------------------------------------------------------------------------
# 2.5 Plausibility flags (kept, to be verified against source records)
# --------------------------------------------------------------------------
df["flag_age_check"] = ((df.age < 18) | (df.age >= 95)).astype(int)
df["flag_clinical_inconsistency"] = (
    ((df.stage == 0) & (df.event_metastasis == 1)) |
    ((df.histology == "In situ") & (df.event_metastasis == 1))).astype(int)
record("2.5", "flag_age_check", df.flag_age_check.sum(), "Flagged (kept)",
       "Age 13, 15 and 97 (x5): verify")
record("2.5", "flag_clinical_inconsistency", df.flag_clinical_inconsistency.sum(),
       "Flagged (kept)", "Stage 0 / in-situ disease with metastasis: verify")

# --------------------------------------------------------------------------
# 2.6 Drop redundant columns
# --------------------------------------------------------------------------
drop = ["start", "agecat", "fuptime", "metastasis", "competingr", "status",
        "er", "pr", "her2", "tumorsize", "genetics", "typeofbc", "lymphnode", "menopause"]
df = df.drop(columns=drop)
record("2.6", ", ".join(drop), len(drop),
       "Dropped (replaced by recoded variables; 'start' constant)", "Avoid duplicate columns")

# --------------------------------------------------------------------------
# 2.7 Eligibility and participant flow
# --------------------------------------------------------------------------
flow = [("Records in dataset", len(df))]
cohort = df.copy()
excl = []
if CONFIG["exclude_stage_iv"]:
    m = cohort.stage == 4
    excl.append(("Stage IV at diagnosis (already metastatic)", int(m.sum())))
    cohort = cohort[~m]
if CONFIG["exclude_age_under_18"]:
    m = cohort.age < 18
    excl.append(("Age < 18 years", int(m.sum())))
    cohort = cohort[~m]
if CONFIG["drop_identical_profiles"]:
    m = cohort.drop(columns="id").duplicated()
    excl.append(("Duplicate profile", int(m.sum())))
    cohort = cohort[~m]
for reason, n in excl:
    record("2.7", "eligibility", n, f"Excluded: {reason}", "Inclusion criteria")
flow.append(("Analysis cohort", len(cohort)))

# --------------------------------------------------------------------------
# 2.8 Re-run checks after cleaning: each must PASS
# --------------------------------------------------------------------------
pc = []


def chk(name, ok, detail=""):
    pc.append(dict(check=name, result="PASS" if ok else "FAIL", detail=detail))


chk("IDs unique and complete", df.id.is_unique and df.id.notna().all())
chk("No missing values in analysis variables", cohort.isna().sum().sum() == 0,
    f"{cohort.isna().sum().sum()} missing")
chk("time_months > 0", (cohort.time_months > 0).all())
chk("event_metastasis is 0/1", set(cohort.event_metastasis.unique()) <= {0, 1})
chk("Subtype consistent with receptors",
    ((cohort.subtype == "Triple negative") == ((cohort.hr_pos == 0) & (cohort.her2_pos == 0))).all())
chk("No stage IV in cohort", (cohort.stage < 4).all() or not CONFIG["exclude_stage_iv"])
chk("No label typos left", cohort.tumor_size_mm.notna().all() and cohort.histology.notna().all())
ev = cohort.groupby("subtype", observed=True).event_metastasis.agg(["size", "sum"])
chk("Every subtype has >= 10 events", (ev["sum"] >= 10).all(),
    "; ".join(f"{k}: {r['sum']}/{r['size']}" for k, r in ev.iterrows()))
post = pd.DataFrame(pc)
assert (post.result == "PASS").all(), post[post.result == "FAIL"]

# --------------------------------------------------------------------------
# 2.9 Data dictionary
# --------------------------------------------------------------------------
desc = {
    "id": "Patient ID (519-558 newly assigned)",
    "age": "Age at diagnosis, years", "age_over50": "1 = age > 50",
    "time_months": "Follow-up time, months (max 60)",
    "event_metastasis": "PRIMARY outcome: 1 = metastasis, 0 = censored",
    "event_cr": "Competing-risk outcome: 0 censored, 1 metastasis, 2 other-cause death",
    "death": "1 = died (descriptive only; post-outcome)",
    "er_pos": "1 = ER positive", "pr_pos": "1 = PR positive", "her2_pos": "1 = HER2 positive",
    "hr_pos": "1 = ER+ or PR+",
    "subtype": "EXPOSURE: HR+/HER2- (ref), HER2+, Triple negative (re-derived)",
    "subtype4": "4-group subtype (HR-/HER2+ kept separate)",
    "subtype_recorded": "Original msubtype (not used; inconsistent)",
    "grade": "Histological grade 1-3 (fully determined by recorded subtype)",
    "stage": "Stage at diagnosis 0-4",
    "tumor_size_mm": "Tumour size category (fully determined by stage)",
    "node_cat": "Lymph node category 0-3",
    "histology": "IDC / ILC / Other invasive / In situ",
    "postmenopausal": "1 = postmenopausal", "ethnicity": "Akan (ref), Ewe, Ga/Adangbe, Other",
    "brca1": "1 = BRCA1 traces (identical to recorded triple negative)",
    "recurrent": "1 = recurrence (timing unclear; not a baseline predictor)",
    "hospitalization": "1 = hospitalised (timing unclear; not a baseline predictor)",
}
dd = pd.DataFrame({"variable": df.columns, "dtype": df.dtypes.astype(str).values,
                   "values": [", ".join(map(str, sorted(df[c].dropna().unique())))
                              if df[c].nunique() <= 6 else f"{df[c].min()}-{df[c].max()}"
                              for c in df.columns],
                   "description": [desc.get(c, "Quality flag (1 = flagged)" if c.startswith("flag")
                                            else "") for c in df.columns]})

# --------------------------------------------------------------------------
# Save outputs
# --------------------------------------------------------------------------
df.to_csv(CLEAN / "bc_clean_all.csv", index=False)
cohort.to_csv(CLEAN / "bc_analysis.csv", index=False)
pd.DataFrame(log).to_csv(OUT / "cleaning_log.csv", index=False)
dd.to_csv(OUT / "data_dictionary.csv", index=False)
post.to_csv(OUT / "post_cleaning_checks.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.axis("off")
box = dict(boxstyle="round,pad=0.5", fc="white", ec="#333333")
ax.text(0.3, 0.88, f"Records in dataset\nn = {flow[0][1]}", ha="center", va="center", bbox=box)
ax.text(0.3, 0.15, f"Analysis cohort\nn = {len(cohort)}\n"
        f"metastasis events = {int(cohort.event_metastasis.sum())}",
        ha="center", va="center", bbox=box)
ax.annotate("", xy=(0.3, 0.30), xytext=(0.3, 0.76), arrowprops=dict(arrowstyle="->"))
if excl:
    ax.text(0.58, 0.52, "Excluded:\n" + "\n".join(f"{r}: n = {n}" for r, n in excl),
            ha="left", va="center", bbox=box, fontsize=9)
    ax.annotate("", xy=(0.56, 0.52), xytext=(0.3, 0.52), arrowprops=dict(arrowstyle="->"))
fig.savefig(OUT / "flow_diagram.png", dpi=300, bbox_inches="tight")

pd.set_option("display.width", 250, "display.max_colwidth", 120)
print(pd.DataFrame(log)[["step", "variable", "n_affected", "change"]].to_string(index=False))
print("\n", post.to_string(index=False))
print(f"\nCohort: {len(cohort)} patients, {cohort.event_metastasis.sum()} metastasis events")
print(pd.crosstab(cohort.subtype, cohort.event_metastasis, margins=True))
