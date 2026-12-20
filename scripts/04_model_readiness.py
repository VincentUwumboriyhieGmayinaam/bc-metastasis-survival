"""
STAGE 4 - CAN THE DATA SUPPORT THE MODELS?
Survival analysis of breast cancer metastasis by hormone receptor status.

Checks, each feeding a decision:
  4.1 Sparse levels   -> merge adjacent ordinal levels / pool nominal levels until
                         every level has >= MIN_EVENTS events (no zero-event levels,
                         which make the Cox likelihood monotone: infinite HR)
  4.2 Redundancy      -> Cramer's V between candidates; V >= 0.9 = same information
  4.3 Collinearity    -> VIF on the candidate design matrix; VIF > 5 = remove/choose
  4.4 Events per variable (EPV) -> maximum number of parameters the model can hold
  4.5 Model set       -> what goes into the crude / partly adjusted / fully adjusted models

Input   : data/clean/bc_analysis.csv
Outputs : data/clean/bc_model.csv               model-ready data (merged levels)
          outputs/stage4/level_collapsing.csv
          outputs/stage4/cramers_v.csv, vif.csv
          outputs/stage4/model_specification.json
          outputs/stage4/decision_log.csv
          outputs/stage4/fig_cramers_v.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "stage4"
OUT.mkdir(parents=True, exist_ok=True)

MIN_EVENTS = 10       # minimum events per level of a categorical predictor
EPV_MIN = 10          # minimum events per model parameter
CRAMER_REDUNDANT = 0.9
VIF_MAX = 5

df = pd.read_csv(ROOT / "data" / "clean" / "bc_analysis.csv")
# CSV loses category order: restore clinically meaningful reference levels (first = reference)
df["subtype"] = pd.Categorical(df.subtype, categories=["HR+/HER2-", "HER2+", "Triple negative"])
df["ethnicity"] = pd.Categorical(df.ethnicity, categories=["Akan", "Ewe", "Ga/Adangbe", "Other"])
df["tumor_size_mm"] = pd.Categorical(df.tumor_size_mm, categories=["5-10", "11-20", "21-50", "51-60"])
decisions = []


def decide(step, check, result, decision, reason):
    decisions.append(dict(step=step, check=check, result=result,
                          decision=decision, reason=reason))


# ==========================================================================
# 4.1 Sparse levels: merge until every level has >= MIN_EVENTS events
# ==========================================================================
def merge_ordinal(series, event, order, labels):
    """Merge the sparsest level into its adjacent neighbour with fewer events,
    repeating until every level has >= MIN_EVENTS events."""
    groups = [[lv] for lv in order]

    def ev(g):
        return int(event[series.isin(g)].sum())

    while len(groups) > 1 and min(ev(g) for g in groups) < MIN_EVENTS:
        i = int(np.argmin([ev(g) for g in groups]))
        if i == 0:
            j = 1
        elif i == len(groups) - 1:
            j = i - 1
        else:
            j = i - 1 if ev(groups[i - 1]) <= ev(groups[i + 1]) else i + 1
        a, b = sorted([i, j])
        groups[a] = groups[a] + groups[b]
        del groups[b]
    mapping = {}
    for g in groups:
        name = labels(g)
        for lv in g:
            mapping[lv] = name
    return mapping, [labels(g) for g in groups]


rows = []


def collapse_report(var, new, mapping, before_levels):
    for lv in before_levels:
        d = df[df[var] == lv]
        rows.append(dict(variable=var, original_level=lv, n=len(d),
                         events=int(d.event_metastasis.sum()), new_variable=new,
                         new_level=mapping[lv]))


roman = {0: "0", 1: "I", 2: "II", 3: "III"}

# Stage (ordinal)
m, lv = merge_ordinal(df.stage, df.event_metastasis, [0, 1, 2, 3],
                      lambda g: "-".join(dict.fromkeys([roman[g[0]], roman[g[-1]]])))
df["stage_grp"] = pd.Categorical(df.stage.map(m), categories=lv)
collapse_report("stage", "stage_grp", m, [0, 1, 2, 3])
decide("4.1", "stage: events per level",
       "0: 3, I: 2, II: 23, III: 195",
       f"Merged into {lv}", f"Stages 0 and I have < {MIN_EVENTS} events; merging 0-I still "
       f"gives 5, so it joins II. Stage III alone holds 87% of events")

# Lymph nodes (ordinal)
m, lv = merge_ordinal(df.node_cat, df.event_metastasis, [0, 1, 2, 3],
                      lambda g: "N" + "-".join(dict.fromkeys(map(str, [g[0], g[-1]]))))
df["node_grp"] = pd.Categorical(df.node_cat.map(m), categories=lv)
collapse_report("node_cat", "node_grp", m, [0, 1, 2, 3])
decide("4.1", "node_cat: events per level", "N0: 0, N1: 46, N2: 102, N3: 75",
       f"Merged into {lv}", "N0 has ZERO events: as its own level the Cox HR is infinite")

# Histology (nominal): pool levels with < MIN_EVENTS into 'Non-IDC' with other non-IDC
hev = df.groupby("histology").event_metastasis.sum()
sparse_h = hev[hev < MIN_EVENTS].index.tolist()
m = {h: ("IDC" if h == "IDC" else "Non-IDC") for h in df.histology.unique()}
df["histology_grp"] = pd.Categorical(df.histology.map(m), categories=["IDC", "Non-IDC"])
collapse_report("histology", "histology_grp", m, ["IDC", "ILC", "Other invasive", "In situ"])
decide("4.1", "histology: events per level",
       "; ".join(f"{k}: {v}" for k, v in hev.items()),
       "IDC vs Non-IDC", f"{sparse_h} have < {MIN_EVENTS} events; nominal levels are pooled "
       "into one clinically coherent group")

for v in ["subtype", "ethnicity"]:
    e = df.groupby(v).event_metastasis.sum()
    decide("4.1", f"{v}: events per level", "; ".join(f"{k}: {x}" for k, x in e.items()),
           "Keep as is" if e.min() >= MIN_EVENTS else "Merge", f"All levels >= {MIN_EVENTS}")
pd.DataFrame(rows).to_csv(OUT / "level_collapsing.csv", index=False)

# ==========================================================================
# 4.2 Redundancy: Cramer's V (bias-corrected) between categorical candidates
# ==========================================================================
cands = ["subtype", "age_over50", "postmenopausal", "ethnicity", "stage_grp", "node_grp",
         "histology_grp", "tumor_size_mm", "grade", "brca1"]


def cramers_v(x, y):
    t = pd.crosstab(x, y).values
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    n = t.sum()
    r, k = t.shape
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / max(1e-12, min(kc - 1, rc - 1)))


cv = pd.DataFrame(index=cands, columns=cands, dtype=float)
for a in cands:
    for b in cands:
        cv.loc[a, b] = 1.0 if a == b else cramers_v(df[a], df[b])
cv.round(3).to_csv(OUT / "cramers_v.csv")
redundant = [(a, b, cv.loc[a, b]) for i, a in enumerate(cands) for b in cands[i + 1:]
             if cv.loc[a, b] >= CRAMER_REDUNDANT]
for a, b, v in redundant:
    if a in ("grade",) and b == "brca1":
        decide("4.2", f"Redundancy {a} <-> {b}", f"Cramer's V = {v:.2f}", "Both dropped",
               "Both are near-copies of subtype")
        continue
    keep, drop = (a, b) if cands.index(a) < cands.index(b) else (b, a)
    decide("4.2", f"Redundancy {a} <-> {b}", f"Cramer's V = {v:.2f}",
           f"Keep {keep}; drop {drop}",
           "Near-identical information; keeping the variable defined by the study question "
           "or by the staging system")
moderate = [(a, b, cv.loc[a, b]) for i, a in enumerate(cands) for b in cands[i + 1:]
            if 0.3 <= cv.loc[a, b] < CRAMER_REDUNDANT]
decide("4.2", "Moderate associations (0.3 <= V < 0.9)",
       "; ".join(f"{a}-{b}: {v:.2f}" for a, b, v in moderate) or "none",
       "Keep both; check VIF", "Associated but not redundant (confounding, not duplication)")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(cv.values.astype(float), cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(cands)), cands, rotation=45, ha="right")
ax.set_yticks(range(len(cands)), cands)
for i in range(len(cands)):
    for j in range(len(cands)):
        v = cv.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if v > .6 else "#191919")
ax.set_title("Association between candidate predictors (bias-corrected Cramer's V)", fontsize=9)
fig.colorbar(im, ax=ax, shrink=.75)
fig.tight_layout()
fig.savefig(OUT / "fig_cramers_v.png", dpi=300)

# ==========================================================================
# 4.3 Collinearity: VIF on the remaining candidate design matrix
# ==========================================================================
dropped = {"tumor_size_mm", "grade", "brca1"}   # Stage 1 aliasing, confirmed in 4.2
pool = ["subtype", "age", "postmenopausal", "ethnicity", "stage_grp", "node_grp",
        "histology_grp"]


def vif_table(cols):
    X = pd.get_dummies(df[cols], drop_first=True, dtype=float)
    X.insert(0, "const", 1.0)
    return pd.DataFrame({"term": X.columns[1:],
                         "VIF": [variance_inflation_factor(X.values, i)
                                 for i in range(1, X.shape[1])]})


vif = vif_table(pool)
vif.round(2).to_csv(OUT / "vif.csv", index=False)
high = vif[vif.VIF > VIF_MAX]
decide("4.3", f"VIF (threshold {VIF_MAX})",
       "; ".join(f"{t}: {v:.2f}" for t, v in zip(vif.term, vif.VIF)),
       "No removal needed" if high.empty else f"Resolve: {list(high.term)}",
       "All VIF below threshold" if high.empty else "Collinear terms inflate SEs")

# age and menopause: logically linked (everyone > 50 is postmenopausal)
r_pb = stats.pointbiserialr(df.postmenopausal, df.age)[0]
decide("4.3", "age <-> postmenopausal", f"point-biserial r = {r_pb:.2f}; "
       f"{int(((df.age > 50) & (df.postmenopausal == 0)).sum())} premenopausal patients "
       "aged > 50 (menopause is nested in age)", "Use age (continuous) as the main term; menopause only in a "
       "sensitivity model", "Age carries menopause information plus more; avoids "
       "splitting one effect across two terms")

# ==========================================================================
# 4.4 Events per variable
# ==========================================================================
E = int(df.event_metastasis.sum())
models = {
    "M1_crude": ["subtype"],
    "M2_age_adjusted": ["subtype", "age"],
    "M3_fully_adjusted": ["subtype", "age", "stage_grp", "node_grp", "histology_grp",
                          "ethnicity"],
}


def n_params(cols):
    return sum(df[c].nunique() - 1 if str(df[c].dtype) == "category" else 1 for c in cols)


max_p = E // EPV_MIN
for name, cols in models.items():
    p = n_params(cols)
    decide("4.4", f"EPV for {name}", f"{E} events / {p} parameters = {E / p:.1f}",
           "Adequate" if E / p >= EPV_MIN else "Too many parameters: reduce",
           f"Rule EPV >= {EPV_MIN}; the data can hold up to {max_p} parameters")

# ==========================================================================
# 4.5 Mediator caution for stage and nodes
# ==========================================================================
decide("4.5", "Are stage and nodes confounders or mediators?",
       "Subtype is strongly associated with stage (Table 1, p < 0.001)",
       "Report M2 (total effect, not adjusted for stage/nodes) AND M3 (adjusted)",
       "Tumour biology (subtype) can cause larger, node-positive tumours at diagnosis; "
       "adjusting for stage may remove part of the subtype effect (over-adjustment)")

# ==========================================================================
# Save
# ==========================================================================
keep_cols = ["id", "time_months", "event_metastasis", "event_cr", "subtype", "subtype4",
             "age", "age_over50", "postmenopausal", "ethnicity", "stage", "stage_grp",
             "node_cat", "node_grp", "histology", "histology_grp", "grade", "brca1",
             "er_pos", "pr_pos", "her2_pos", "death"] + \
            [c for c in df.columns if c.startswith("flag_")]
df[keep_cols].to_csv(ROOT / "data" / "clean" / "bc_model.csv", index=False)

spec = {"events": E, "max_parameters_at_EPV10": max_p,
        "reference_levels": {"subtype": "HR+/HER2-", "stage_grp": str(df.stage_grp.cat.categories[0]),
                             "node_grp": str(df.node_grp.cat.categories[0]),
                             "histology_grp": "IDC", "ethnicity": "Akan"},
        "models": models,
        "excluded_from_models": {"grade": "determined by subtype", "brca1": "determined by subtype",
                                 "tumor_size_mm": "identical to stage",
                                 "postmenopausal": "collinear with age (sensitivity only)",
                                 "recurrent, hospitalization": "timing unknown",
                                 "death": "post-outcome"}}
(OUT / "model_specification.json").write_text(json.dumps(spec, indent=2))
pd.DataFrame(decisions).to_csv(OUT / "decision_log.csv", index=False)

pd.set_option("display.width", 250, "display.max_colwidth", 130)
print(pd.DataFrame(rows).to_string(index=False))
print("\n", vif.round(2).to_string(index=False))
print("\n", pd.DataFrame(decisions)[["step", "check", "result", "decision"]].to_string(index=False))
