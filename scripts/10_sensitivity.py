"""
STAGE 10 - SENSITIVITY ANALYSES
Every scenario refits the PRIMARY model (grouped-time PH, M3 covariates) and the total-effect
model (M2), and recomputes the crude RMST difference at 59 months (no PH assumption).
Each scenario answers one concern raised by an earlier stage.

Robustness rule (pre-specified): a scenario CHANGES the conclusion if a subtype HR's 95% CI
includes 1, or the HR moves by more than 25% (|log ratio| > log 1.25) from the primary.

Input   : data/clean/bc_model.csv (analysis cohort), data/clean/bc_clean_all.csv (incl. stage IV)
Outputs : outputs/stage10/sensitivity_results.csv, decision_log.csv, fig1_sensitivity_forest.png
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "stage10"
OUT.mkdir(parents=True, exist_ok=True)
T, E = "time_months", "event_metastasis"
spec = json.loads((ROOT / "outputs" / "stage4" / "model_specification.json").read_text())
M2, M3 = spec["models"]["M2_age_adjusted"], spec["models"]["M3_fully_adjusted"]
SUBTYPES = ["HR+/HER2-", "HER2+", "Triple negative"]
TOL = np.log(1.25)

base = pd.read_csv(ROOT / "data" / "clean" / "bc_model.csv")
allrec = pd.read_csv(ROOT / "data" / "clean" / "bc_clean_all.csv")
base = base.merge(allrec[["id", "subtype_recorded"]], on="id", how="left")


def add_groups(d):
    """Same groupings as Stage 4 (stage IV kept as its own level when present)."""
    d = d.copy()
    d["stage_grp"] = np.select([d.stage <= 2, d.stage == 3], ["0-II", "III"], "IV")
    d["node_grp"] = np.select([d.node_cat <= 1, d.node_cat == 2], ["N0-1", "N2"], "N3")
    d["histology_grp"] = np.where(d.histology == "IDC", "IDC", "Non-IDC")
    return d


def prep(d, subtype_col="subtype", subtype_levels=SUBTYPES):
    d = d.copy()
    d["subtype"] = pd.Categorical(d[subtype_col], categories=subtype_levels)
    for c, lv in {"stage_grp": ["0-II", "III", "IV"], "node_grp": ["N0-1", "N2", "N3"],
                  "histology_grp": ["IDC", "Non-IDC"],
                  "ethnicity": ["Akan", "Ewe", "Ga/Adangbe", "Other"]}.items():
        d[c] = pd.Categorical(d[c], categories=[x for x in lv if x in set(d[c])])
    return d.reset_index(drop=True)


def band_of(month):
    return np.where(month == 60, 10, np.minimum((month - 1) // 6, 9))


def grouped_time(d, cols, event=E):
    X = pd.get_dummies(d[[c for c in cols if c not in ("age",)]], drop_first=True, dtype=float)
    if "age" in cols:
        X["age"] = d.age.astype(float).values
    t = d[T].astype(int).values
    idx = np.repeat(np.arange(len(d)), t)
    month = np.concatenate([np.arange(1, ti + 1) for ti in t])
    y = np.concatenate([np.r_[np.zeros(ti - 1), ev] for ti, ev in zip(t, d[event].values)])
    bands = pd.get_dummies(pd.Categorical(band_of(month), categories=range(11)), prefix="b", dtype=float)
    bands = bands.loc[:, (bands.mul(y, axis=0).sum() > 0)]   # bands with >= 1 event
    has = bands.sum(axis=1) > 0
    Z = pd.concat([X.iloc[idx].reset_index(drop=True), bands], axis=1)[has.values]
    g = sm.GLM(y[has.values], Z, family=sm.families.Binomial(sm.families.links.CLogLog())).fit()
    res = {}
    for term in [c for c in X.columns if c.startswith("subtype_")]:
        b, se = g.params[term], g.bse[term]
        res[term.replace("subtype_", "")] = (np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se))
    return res


def rmst59(time, event):
    tbl = pd.DataFrame({"t": time, "d": event}).groupby("t").d.agg(["sum", "size"])
    tbl["n"] = tbl["size"][::-1].cumsum()[::-1]
    tbl = tbl[(tbl["sum"] > 0) & (tbl.index <= 59)]
    s = np.cumprod(1 - tbl["sum"] / tbl.n).values
    knots = np.r_[0, tbl.index.values.astype(float), 59]
    return float((np.r_[1, s] * np.diff(knots)).sum())


# --------------------------------------------------------------------------
# Scenarios: (label, concern addressed, data, extra options)
# --------------------------------------------------------------------------
recorded_map = {"Luminal-A": "HR+/HER2-", "Luminal-B": "HER2+", "Triple negative": "Triple negative",
                "Her2 Negative": "Triple negative"}
b = add_groups(base)
scen = [
    ("S0 Primary analysis", "-", prep(b), {}),
    ("S1 Include stage IV at diagnosis", "Stage 2 exclusion", prep(add_groups(allrec)), {}),
    ("S2 Exclude 40 rows without original ID", "Stage 1/6: appended block",
     prep(b[b.flag_no_original_id == 0]), {}),
    ("S3 Drop one of each identical-profile pair", "Stage 1: possible double entry",
     prep(b.loc[~b.drop(columns=["id"]).duplicated()]), {}),
    ("S4 Exclude implausible age / clinical inconsistencies", "Stage 1 flags",
     prep(b[(b.flag_age_check == 0) & (b.flag_clinical_inconsistency == 0)]), {}),
    ("S5 Exclude in-situ histology", "Non-invasive disease",
     prep(b[b.histology != "In situ"]), {}),
    ("S6 Competing deaths censored (cause-specific)", "Stage 6: other-cause deaths",
     prep(b.assign(ev_cs=(b.event_cr == 1).astype(int))), {"event": "ev_cs"}),
    ("S7 Month-60 events censored (follow-up ends at 59)", "Stage 3/7/8: heaped events",
     prep(b.assign(**{E: np.where(b[T] == 60, 0, b[E]),
                      T: np.where(b[T] == 60, 59, b[T])})), {}),
    ("S8 Menopause instead of age", "Stage 4: age/menopause",
     prep(b), {"swap_age": "postmenopausal"}),
    ("S9 Recorded msubtype (before re-derivation)", "Stage 2: subtype re-derivation",
     prep(b.assign(sub_rec=b.subtype_recorded.map(recorded_map)), "sub_rec"), {}),
]

rows, decisions = [], []
for label, concern, d, opt in scen:
    ev = opt.get("event", E)
    m3 = [c if c != "age" else opt.get("swap_age", "age") for c in M3]
    m2 = [c if c != "age" else opt.get("swap_age", "age") for c in M2]
    if "IV" not in set(d.stage_grp):
        d["stage_grp"] = d.stage_grp.cat.remove_unused_categories()
    r3, r2 = grouped_time(d, m3, ev), grouped_time(d, m2, ev)
    ref = rmst59(d.loc[d.subtype == SUBTYPES[0], T].values, d.loc[d.subtype == SUBTYPES[0], ev].values)
    for s in SUBTYPES[1:]:
        dd = d[d.subtype == s]
        rows.append(dict(scenario=label, concern=concern, n=len(d), events=int(d[ev].sum()),
                         subtype=s,
                         HR_M3=r3[s][0], M3_low=r3[s][1], M3_high=r3[s][2],
                         HR_M2=r2[s][0], M2_low=r2[s][1], M2_high=r2[s][2],
                         RMST59_diff=rmst59(dd[T].values, dd[ev].values) - ref))
res = pd.DataFrame(rows)

# 4-group subtype as an additional scenario (reported separately: HR-/HER2+ has 8 patients)
d4 = prep(b, "subtype4", ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "Triple negative"])
r4 = grouped_time(d4, M3)
sub4 = pd.DataFrame([dict(subtype=k, HR_M3=v[0], M3_low=v[1], M3_high=v[2],
                          n=int((d4.subtype == k).sum()),
                          events=int(d4.loc[d4.subtype == k, E].sum())) for k, v in r4.items()])
sub4.round(3).to_csv(OUT / "subtype4_M3.csv", index=False)

prim = res[res.scenario.str.startswith("S0")].set_index("subtype")
res["log_ratio_vs_primary"] = [np.log(r.HR_M3 / prim.loc[r.subtype, "HR_M3"]) for r in res.itertuples()]
res["CI_excludes_1"] = res.M3_low > 1
res["changes_conclusion"] = (~res.CI_excludes_1) | (res.log_ratio_vs_primary.abs() > TOL)
res.round(3).to_csv(OUT / "sensitivity_results.csv", index=False)

for sc, g in res.groupby("scenario", sort=False):
    if sc.startswith("S0"):
        continue
    decisions.append(dict(step="10", check=sc, result="; ".join(
        f"{r.subtype}: HR {r.HR_M3:.2f} ({r.M3_low:.2f}-{r.M3_high:.2f}), "
        f"{np.exp(r.log_ratio_vs_primary) - 1:+.0%} vs primary; RMST diff {r.RMST59_diff:+.1f} mo"
        for r in g.itertuples()) + f" [n={g.n.iloc[0]}, events={g.events.iloc[0]}]",
        decision=("DIRECTION CHANGES: CI includes 1" if (~g.CI_excludes_1).any() else
                  "Direction robust; magnitude outside +/-25% (" +
                  ("stronger" if (g.log_ratio_vs_primary > 0).all() else "weaker") + " effect)"
                  if g.changes_conclusion.any() else "Robust"),
        reason=g.concern.iloc[0]))
decisions.append(dict(step="10", check="S10 Four-group subtype (HR-/HER2+ separate), M3",
                      result="; ".join(f"{r.subtype}: {r.HR_M3:.2f} ({r.M3_low:.2f}-{r.M3_high:.2f}), "
                                       f"{r.events}/{r.n}" for r in sub4.itertuples()),
                      decision="HR-/HER2+ too small to estimate reliably (see width of CI)",
                      reason="Stage 4 merged it into HER2+"))
sens = res[~res.scenario.str.startswith("S0")]
n_dir = sens.groupby("scenario").CI_excludes_1.all().eq(False).sum()
n_mag = sens.groupby("scenario").changes_conclusion.any().sum() - n_dir
k = sens.scenario.nunique()
decisions.append(dict(step="10", check="Overall robustness",
                      result=f"significance lost in {n_dir}/{k} scenarios; magnitude outside "
                             f"+/-25% in {n_mag}/{k}; HR range HER2+ "
                             f"{sens[sens.subtype == 'HER2+'].HR_M3.min():.2f}-{sens[sens.subtype == 'HER2+'].HR_M3.max():.2f}, "
                             f"TNBC {sens[sens.subtype == 'Triple negative'].HR_M3.min():.2f}-"
                             f"{sens[sens.subtype == 'Triple negative'].HR_M3.max():.2f}",
                      decision="DIRECTION AND SIGNIFICANCE ROBUST" if n_dir == 0 else "Not robust",
                      reason="Pre-specified rule: CI excludes 1 (direction) and HR within +/-25% "
                             "of primary (magnitude)"))
pd.DataFrame(decisions).to_csv(OUT / "decision_log.csv", index=False)

# --------------------------------------------------------------------------
# Forest plot
# --------------------------------------------------------------------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
labels = list(dict.fromkeys(res.scenario))
fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
for a, (s, col) in zip(axs, [("HER2+", "#f47230"), ("Triple negative", "#00b894")]):
    d = res[res.subtype == s].set_index("scenario").loc[labels]
    y = np.arange(len(d))[::-1]
    p = d.HR_M3.iloc[0]
    a.axvspan(p / 1.25, p * 1.25, color="#e6e6e6", lw=0, label="Primary HR +/- 25%")
    a.errorbar(d.HR_M3, y, xerr=[d.HR_M3 - d.M3_low, d.M3_high - d.HR_M3], fmt="o", color=col,
               ecolor=col, ms=6, elinewidth=1.5)
    flag = d.changes_conclusion.values
    a.scatter(d.HR_M3[flag], y[flag], s=90, facecolor="none", edgecolor="#191919", lw=1.2,
              label="Outside robustness rule", zorder=4)
    a.axvline(1, color="#666666", lw=.8)
    a.set_xscale("log")
    a.set_xticks([1, 2, 3, 5, 8], ["1", "2", "3", "5", "8"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_yticks(y, labels)
    a.set(title=f"{s} vs HR+/HER2- (M3, grouped-time)", xlabel="Hazard ratio (log scale)")
h, l = axs[1].get_legend_handles_labels()
fig.tight_layout(rect=(0, .05, 1, 1))
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2)
fig.savefig(OUT / "fig1_sensitivity_forest.png", dpi=300)

pd.set_option("display.width", 250, "display.max_colwidth", 60)
print(res[["scenario", "n", "events", "subtype", "HR_M3", "M3_low", "M3_high", "HR_M2",
           "RMST59_diff", "changes_conclusion"]].round(2).to_string(index=False))
print("\n", sub4.round(2).to_string(index=False))
print("\n", decisions[-1])
