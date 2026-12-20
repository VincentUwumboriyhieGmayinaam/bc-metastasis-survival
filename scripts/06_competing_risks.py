"""
STAGE 6 - COMPETING RISKS
Event of interest: metastasis. Competing event: death from other diseases (event_cr = 2),
which removes a patient from risk of metastasis. 1 - KM overstates the metastasis
probability when competing events are common.

Decision path:
  6.1 How common are competing events, overall and by subtype?
  6.2 Bias check: 1 - KM vs Aalen-Johansen cumulative incidence (CIF)
  6.3 Do CIFs differ by subtype?  Permutation test of CIF equality (Python has no
      Gray's test; permuting subtype labels gives an exact-type test of the same null)
  6.4 Regression on BOTH scales:
        cause-specific Cox  (aetiology: rate of metastasis among those still alive)
        Fine-Gray           (prognosis: effect on the cumulative incidence) - fitted with
                             the Geskus weighted, left-truncated data expansion, robust SE
  6.5 Decide: does accounting for competing risks change the subtype conclusion?

Input   : data/clean/bc_model.csv
Outputs : outputs/stage6/cif_estimates.csv, cr_tests.csv, cr_models.csv,
          outputs/stage6/decision_log.csv, fig1_cif.png, fig2_km_vs_cif.png
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "stage6"
OUT.mkdir(parents=True, exist_ok=True)
SEED, N_PERM, ALPHA = 2026, 2000, 0.05
rng = np.random.default_rng(SEED)
TIMES = [24, 36, 48, 59, 60]
GROUPS = ["HR+/HER2-", "HER2+", "Triple negative"]
COLORS = {"HR+/HER2-": "#257de0", "HER2+": "#f47230", "Triple negative": "#00b894"}

df = pd.read_csv(ROOT / "data" / "clean" / "bc_model.csv")
df["subtype"] = pd.Categorical(df.subtype, categories=GROUPS)
T, CR = "time_months", "event_cr"
decisions = []


def decide(step, check, result, decision, reason):
    decisions.append(dict(step=step, check=check, result=result,
                          decision=decision, reason=reason))


def fmt_p(p):
    return "<0.001" if p < .001 else f"{p:.3f}"


# ==========================================================================
# Exact Aalen-Johansen estimator.
# lifelines.AalenJohansenFitter randomly JITTERS tied times; with 215 records tied at
# month 60 this reorders events/censorings and gives impossible results (CIF > 1-KM).
# Here ties are handled exactly: all events at t_j use S(t_j-), censorings at t_j leave after.
# ==========================================================================
def aj_exact(time, status, cause):
    """Return DataFrame indexed by distinct times: CIF for `cause`, overall KM S(t)."""
    time, status = np.asarray(time, float), np.asarray(status)
    ut = np.unique(time)
    n_at = np.array([(time >= t).sum() for t in ut])
    d_all = np.array([((time == t) & (status > 0)).sum() for t in ut])
    d_k = np.array([((time == t) & (status == cause)).sum() for t in ut])
    S = np.cumprod(1 - d_all / n_at)
    S_minus = np.r_[1, S[:-1]]
    cif = np.cumsum(S_minus * d_k / n_at)
    return pd.DataFrame({"cif": cif, "S": S}, index=ut)


def cif_at(curve, t):
    c = curve.cif[curve.index <= t]
    return float(c.iloc[-1]) if len(c) else 0.0


def boot_ci(time, status, cause, times, B=1000):
    time, status = np.asarray(time, float), np.asarray(status)
    out = np.empty((B, len(times)))
    for b in range(B):
        i = rng.integers(0, len(time), len(time))
        c = aj_exact(time[i], status[i], cause)
        out[b] = [cif_at(c, t) for t in times]
    return np.percentile(out, [2.5, 97.5], axis=0)


# ==========================================================================
# 6.1 Frequency of competing events
# ==========================================================================
tab = pd.crosstab(df.subtype, df[CR])
share = tab[2] / (tab[1] + tab[2])
overall_share = (df[CR] == 2).sum() / (df[CR] > 0).sum()
decide("6.1", "Competing deaths as share of all events",
       f"overall {(df[CR] == 2).sum()}/{(df[CR] > 0).sum()} = {overall_share:.0%}; " +
       "; ".join(f"{g}: {tab.loc[g, 2]}/{tab.loc[g, 1] + tab.loc[g, 2]} = {share[g]:.0%}"
                 for g in GROUPS),
       "Competing-risk analysis REQUIRED" if overall_share >= .10 else "Minor; sensitivity only",
       ">= 10% of events, and unequal across subtypes, can bias 1-KM and the HR")
n_block = int(((df[CR] == 2) & (df.flag_no_original_id == 1)).sum())
decide("6.1", "Where do competing deaths come from?",
       f"{n_block}/{(df[CR] == 2).sum()} are in the 40 appended rows without original ID "
       f"(ages {df[df.flag_no_original_id == 1].age.min()}-{df[df.flag_no_original_id == 1].age.max()})",
       "Sensitivity analysis excluding the appended block in Stage 10",
       "Competing deaths cluster in one data-entry block")

# ==========================================================================
# 6.2 Aalen-Johansen CIF vs 1 - KM
# ==========================================================================
cif_rows, ajs, kms_naive, cis = [], {}, {}, {}
for g in GROUPS:
    d = df[df.subtype == g]
    c1, c2 = aj_exact(d[T], d[CR], 1), aj_exact(d[T], d[CR], 2)
    km = KaplanMeierFitter().fit(d[T], (d[CR] == 1).astype(int))     # competing = censored (naive)
    ajs[g], kms_naive[g] = (c1, c2), km
    lo, hi = boot_ci(d[T].values, d[CR].values, 1, TIMES)
    cis[g] = (lo, hi)
    for k, t in enumerate(TIMES):
        cif_rows.append(dict(subtype=g, month=t, cif_metastasis=cif_at(c1, t),
                             ci_low=lo[k], ci_high=hi[k],
                             one_minus_km=1 - km.survival_function_at_times(t).values[0],
                             cif_competing_death=cif_at(c2, t)))
cif = pd.DataFrame(cif_rows)
cif["overestimate_by_1mKM"] = cif.one_minus_km - cif.cif_metastasis
cif.round(4).to_csv(OUT / "cif_estimates.csv", index=False)
b59 = cif[cif.month == 59].set_index("subtype").overestimate_by_1mKM
decide("6.2", "1-KM minus CIF at month 59 (bias of ignoring competing deaths)",
       "; ".join(f"{g}: {b59[g]:+.3f}" for g in GROUPS),
       "Report CIF, not 1-KM, for the metastasis probability in the CR analysis",
       "1-KM treats dead patients as if they could still metastasise")

# ==========================================================================
# 6.3 Test of CIF equality (permutation) + cause-specific log-rank
# ==========================================================================
grid = np.arange(1, 61)


def cif_on_grid(t, e):
    c = aj_exact(t, e, 1)
    pos = np.searchsorted(c.index.values, grid, side="right") - 1   # exact step function
    return np.where(pos >= 0, c.cif.values[np.maximum(pos, 0)], 0.0)


def cif_stat(labels):
    curves = np.array([cif_on_grid(df[T][labels == g], df[CR][labels == g]) for g in GROUPS])
    w = np.array([(labels == g).mean() for g in GROUPS])[:, None]
    pooled = (w * curves).sum(0)
    return float((w * (curves - pooled) ** 2).sum())   # weighted between-group variance, integrated


lab = df.subtype.astype(str).values
obs = cif_stat(lab)
null = np.array([cif_stat(rng.permutation(lab)) for _ in range(N_PERM)])
p_perm = (np.sum(null >= obs) + 1) / (N_PERM + 1)

pair_p = {}
for a, b in [("HR+/HER2-", "HER2+"), ("HR+/HER2-", "Triple negative"), ("HER2+", "Triple negative")]:
    m = df.subtype.isin([a, b]).values
    sub, l = df[m], lab[m]

    def stat2(labels):
        c = [cif_on_grid(sub[T][labels == g], sub[CR][labels == g]) for g in (a, b)]
        return float(((c[0] - c[1]) ** 2).sum())
    o = stat2(l)
    nl = np.array([stat2(rng.permutation(l)) for _ in range(N_PERM)])
    pair_p[f"{a} vs {b}"] = (np.sum(nl >= o) + 1) / (N_PERM + 1)

cs_met = multivariate_logrank_test(df[T], lab, (df[CR] == 1).astype(int))
cs_dth = multivariate_logrank_test(df[T], lab, (df[CR] == 2).astype(int))
tests = pd.DataFrame(
    [dict(test="CIF equality, permutation (Gray-type), 3 groups", p=p_perm)] +
    [dict(test=f"CIF equality, permutation: {k}", p=v) for k, v in pair_p.items()] +
    [dict(test="Cause-specific log-rank: metastasis", p=cs_met.p_value),
     dict(test="Cause-specific log-rank: competing death", p=cs_dth.p_value)])
tests.to_csv(OUT / "cr_tests.csv", index=False)
decide("6.3", "Do metastasis CIFs differ by subtype?",
       f"permutation p={fmt_p(p_perm)} ({N_PERM} permutations); pairwise: " +
       "; ".join(f"{k} p={fmt_p(v)}" for k, v in pair_p.items()),
       "Subtype difference holds on the cumulative-incidence scale" if p_perm < ALPHA
       else "No CIF difference", "Gray's test is not available in Python")
decide("6.3", "Does subtype affect the competing event itself?",
       f"cause-specific log-rank for other-cause death p={fmt_p(cs_dth.p_value)}",
       "Yes: competing risk is NOT uniform across subtypes" if cs_dth.p_value < ALPHA
       else "No evidence", "If subtype changes the competing hazard, Fine-Gray and "
       "cause-specific HRs will diverge")

# ==========================================================================
# 6.4 Cause-specific Cox and Fine-Gray (crude and age-adjusted)
# ==========================================================================
def design(cols):
    X = pd.get_dummies(df[cols], drop_first=True, dtype=float)
    return X


def cause_specific(cols, cause):
    X = design(cols)
    X[T], X["e"] = df[T].values, (df[CR] == cause).astype(int).values
    return CoxPHFitter().fit(X, T, "e")


def censoring_km():
    """KM of the censoring distribution, G(t). Censoring (event_cr == 0) is the event."""
    km = KaplanMeierFitter().fit(df[T], (df[CR] == 0).astype(int))
    return km.survival_function_.iloc[:, 0]


def G_at(G, t, left=False):
    """G(t) (right-continuous) or G(t-) (left limit)."""
    idx = G.index.values
    pos = np.searchsorted(idx, t, side="left" if left else "right") - 1
    return G.values[max(pos, 0)]


def fine_gray(cols):
    """Fine-Gray via the Geskus (2011) expansion: subjects with a competing event stay in
    the risk set after their death, with time-varying weight G(t-)/G(T_i-); fitted as a
    weighted Cox model with left truncation (entry) and robust (sandwich) SE clustered by id."""
    G = censoring_km()
    cut = np.unique(df.loc[df[CR] == 0, T].values)       # censoring times = where G jumps
    tmax = df[T].max()
    X = design(cols)
    rows = []
    for i, r in df.reset_index(drop=True).iterrows():
        base = X.iloc[i].to_dict()
        if r[CR] != 2:
            rows.append(dict(id=r.id, start=0.0, stop=r[T], ev=int(r[CR] == 1), w=1.0, **base))
            continue
        Ti = r[T]
        rows.append(dict(id=r.id, start=0.0, stop=Ti, ev=0, w=1.0, **base))
        g_ti = G_at(G, Ti, left=True)
        knots = np.r_[Ti, cut[cut > Ti], tmax] if Ti < tmax else np.r_[Ti]
        knots = np.unique(knots)
        for k in range(len(knots) - 1):
            w = G_at(G, knots[k + 1], left=True) / g_ti     # G(t-) on (knots[k], knots[k+1]]
            if w > 0:
                rows.append(dict(id=r.id, start=knots[k], stop=knots[k + 1], ev=0, w=w, **base))
    long = pd.DataFrame(rows)
    long.loc[long.stop <= long.start, "stop"] = long.start + 1e-6
    cph = CoxPHFitter()
    cph.fit(long, duration_col="stop", event_col="ev", entry_col="start", weights_col="w",
            cluster_col="id", robust=True)
    return cph


res = []
for label, cols in [("crude", ["subtype"]), ("age-adjusted", ["subtype", "age"])]:
    fits = {"Cause-specific HR (metastasis)": cause_specific(cols, 1),
            "Cause-specific HR (competing death)": cause_specific(cols, 2),
            "Fine-Gray subdistribution HR (metastasis)": fine_gray(cols)}
    for model, f in fits.items():
        s = f.summary
        for term in [c for c in s.index if c.startswith("subtype")]:
            res.append(dict(adjustment=label, model=model, term=term.replace("subtype_", ""),
                            HR=s.loc[term, "exp(coef)"],
                            ci_low=s.loc[term, "exp(coef) lower 95%"],
                            ci_high=s.loc[term, "exp(coef) upper 95%"], p=s.loc[term, "p"]))
res = pd.DataFrame(res)
res.round(4).to_csv(OUT / "cr_models.csv", index=False)

# ==========================================================================
# 6.5 Does the competing-risk view change the conclusion?
# ==========================================================================
cr = res[res.adjustment == "age-adjusted"].pivot(index="term", columns="model", values="HR")
cs, fg = cr["Cause-specific HR (metastasis)"], cr["Fine-Gray subdistribution HR (metastasis)"]
ratio = (fg / cs)
decide("6.5", "Fine-Gray vs cause-specific HR (age-adjusted)",
       "; ".join(f"{t}: csHR {cs[t]:.2f} vs sHR {fg[t]:.2f}" for t in cr.index),
       "Conclusion unchanged in direction" if ((cs > 1) == (fg > 1)).all()
       else "Direction changes: report both",
       "Different HRs answer different questions (rate vs cumulative risk); "
       "agreement in direction means competing deaths do not drive the subtype effect")

# ==========================================================================
# Figures
# ==========================================================================
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666"})
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for g in GROUPS:
    c1, c2 = ajs[g]
    axs[0].step(np.r_[0, c1.index], np.r_[0, c1.cif], where="post", color=COLORS[g], lw=2, label=g)
    axs[0].errorbar(np.array(TIMES[:-1]) + GROUPS.index(g) * .6 - .6,
                    [cif_at(c1, t) for t in TIMES[:-1]],
                    yerr=[[cif_at(c1, t) - l for t, l in zip(TIMES[:-1], cis[g][0][:-1])],
                          [h - cif_at(c1, t) for t, h in zip(TIMES[:-1], cis[g][1][:-1])]],
                    fmt="none", ecolor=COLORS[g], elinewidth=1.2, capsize=0, alpha=.8)
    axs[1].step(np.r_[0, c2.index], np.r_[0, c2.cif], where="post", color=COLORS[g], lw=2, label=g)
axs[0].set(title=f"Metastasis (CIF, 95% bootstrap CI; permutation p {fmt_p(p_perm)})",
           xlabel="Months",
           ylabel="Cumulative incidence", xticks=range(0, 61, 12), ylim=(0, 1))
axs[1].set(title=f"Competing death from other disease (log-rank p {fmt_p(cs_dth.p_value)})",
           xlabel="Months", xticks=range(0, 61, 12))
axs[0].legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fig1_cif.png", dpi=300)

fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for a, g in zip(axs, GROUPS):
    cd = ajs[g][0].cif
    km = 1 - kms_naive[g].survival_function_.iloc[:, 0]
    a.step(km.index, km.values, where="post", color="#9c9c9c", lw=2, ls="--",
           label="1 - KM (competing = censored)")
    a.step(cd.index, cd.values, where="post", color=COLORS[g], lw=2, label="Aalen-Johansen CIF")
    a.set(title=g, xlabel="Months", xticks=range(0, 61, 12), ylim=(0, 1))
    a.legend(frameon=False, fontsize=8, loc="upper left")
axs[0].set_ylabel("Probability of metastasis")
fig.tight_layout()
fig.savefig(OUT / "fig2_km_vs_cif.png", dpi=300)

pd.DataFrame(decisions).to_csv(OUT / "decision_log.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 160)
print(cif.round(3).to_string(index=False))
print("\n", tests.to_string(index=False))
print("\n", res.round(3).to_string(index=False))
print("\n", pd.DataFrame(decisions)[["step", "check", "result", "decision"]].to_string(index=False))
