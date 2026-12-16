"""Revision analyses R5 (docs/research_design.md, 2026-12-13) on existing outputs. Writes paper/revision/*.csv.

(a) paired mean differences with 95% bootstrap CI and TOST equivalence (paired t, margins fixed a priori:
    +-0.03 for adherence / progress / sharpness; NLL: seed-level Welch TOST, margin +-0.01 nats)
(b) transitions by attribute and by size of the target-bin jump
(c) censoring-aware timing: cumulative fraction of transitions realised by bar b+k (lag <= k)
(d) sensitivity: cases whose title occurs in the training split excluded
(e) frequency of section-to-section density changes of >= 4 bins (as in the contrast plans) in training data
"""
import glob, json, pickle, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

P = Path(__file__).resolve().parent; R = P.parent
OUT = P / "revision"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(P)); sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from make_figures import load  # noqa: E402
from analyze import rank_biserial  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

case = load(R / "outputs" / "eval")
T = lambda c: "transformer_" + c


def pair(A, B, s, m, cs=case, cases=None):
    a = cs[(cs.set == s) & (cs.cfg == A)].set_index("case")[m]
    b = cs[(cs.set == s) & (cs.cfg == B)].set_index("case")[m]
    d = (a - b).dropna().round(12)  # float-noise tie fix (docs/research_design.md, NUMERICAL FIX)
    if cases is not None:
        d = d[d.index.isin(cases)]
    return d


def boot(d, n=10000, seed=0):
    x = d.values; rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(bs, [2.5, 97.5])


def tost(d, margin):
    x = d.values; n = len(x); se = x.std(ddof=1) / np.sqrt(n); m = x.mean()
    p_lo = 1 - stats.t.cdf((m + margin) / se, n - 1)   # H0: mean <= -margin
    p_hi = stats.t.cdf((m - margin) / se, n - 1)       # H0: mean >= +margin
    return max(p_lo, p_hi)


# (a) null / small-difference claims
claims = [("lookahead", "section", "real", "tr_sharp"), ("lookahead", "section", "swap", "tr_sharp"),
          ("lookahead", "section", "real", "den_acc1"), ("lookahead", "section", "swap", "den_acc1"),
          ("btc", "section", "real", "tr_sharp"), ("btc", "section", "real", "den_acc1"),
          ("lookahead", "btc", "real", "tr_sharp"), ("lookahead", "section", "real", "tr_post"),
          ("gated", "lookahead", "real", "entry_early")]
rows = []
for A, B, s, m in claims:
    d = pair(T(A), T(B), s, m)
    lo, hi = boot(d)
    rows.append(dict(A=A, B=B, set=s, metric=m, n=len(d), diff=d.mean(), ci_lo=lo, ci_hi=hi,
                     p_tost_margin_0_03=tost(d, 0.03)))
# NLL (seed level)
nll = {}
for f in glob.glob(str(R / "outputs" / "nll" / "*.json")):
    j = json.load(open(f)); c = re.sub(r"_s\d+$", "", j["run"]); nll.setdefault(c, []).append(j["summary"]["all"]["nll"])
for A, B in [("lookahead", "section"), ("lookahead", "static"), ("section", "static"), ("btc", "section")]:
    a, b = np.array(nll[T(A)]), np.array(nll[T(B)])
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    dfw = se ** 4 / ((a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1) + (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1))
    tq = stats.t.ppf(0.975, dfw)
    p_t = 2 * (1 - stats.t.cdf(abs(diff) / se, dfw))
    p_tost = max(1 - stats.t.cdf((diff + 0.01) / se, dfw), stats.t.cdf((diff - 0.01) / se, dfw))
    rows.append(dict(A=A, B=B, set="test-split", metric="NLL (seed level)", n=len(a), diff=diff,
                     ci_lo=diff - tq * se, ci_hi=diff + tq * se, p_welch=p_t, p_tost_margin_0_01=p_tost))
pd.DataFrame(rows).to_csv(OUT / "a_differences_tost.csv", index=False)

# (b)+(c) transition records pooled over seeds
tr = []
for d in sorted((R / "outputs" / "eval").iterdir()):
    m = re.match(r"transformer_(static|section|btc|lookahead|gated|fullplan|lookaheadcfg)_s(\d+)(_w2)?$", d.name)
    if d.name == "real_reference":
        cfg = "real"
    elif m:
        cfg = m.group(1) + (m.group(3) or "")
    else:
        continue
    t = pd.read_csv(d / "transitions.csv"); t["cfg"] = cfg; tr.append(t)
tr = pd.concat(tr, ignore_index=True)
num = tr[tr.attr.isin(["den", "poly", "reg"])].copy()
num["absjump"] = num.jump.abs().clip(upper=3)
num["sharp"] = num.post - num.pre
b = num.groupby(["set", "cfg", "attr"])[["pre", "post", "sharp"]].mean().round(3)
b.to_csv(OUT / "b_transitions_by_attribute.csv")
bj = num.groupby(["set", "cfg", "absjump"]).agg(pre=("pre", "mean"), post=("post", "mean"), sharp=("sharp", "mean"),
                                                n=("pre", "size")).round(3)
bj.to_csv(OUT / "b_transitions_by_jump.csv")
cum = []
for (s, c), g in num.groupby(["set", "cfg"]):
    r = dict(set=s, cfg=c, n=len(g))
    for k in range(-2, 4):
        r[f"by_b{k:+d}"] = (g.lag <= k).mean()
    r["never_in_window"] = (g.lag == 4).mean()
    cum.append(r)
pd.DataFrame(cum).round(3).to_csv(OUT / "c_cumulative_realisation.csv", index=False)

# (d) title-overlap sensitivity
flags = json.load(open(R.parent / "data" / "dataset" / "leakage_audit.json"))["case_flags"]
clean = [f["case"] for f in flags if not f["title_in_train"]]
rows = []
for A, B, s, m in [("section", "static", "real", "den_acc1"), ("section", "static", "swap", "den_acc1"),
                   ("lookahead", "section", "real", "eos_suppressed"), ("lookahead", "section", "swap", "eos_suppressed"),
                   ("lookahead", "section", "real", "entry_early"), ("lookahead", "section", "real", "tr_sharp"),
                   ("lookahead", "section", "real", "reg_acc1"), ("lookaheadcfg_w2", "lookahead", "contrast", "den_acc1")]:
    for subset, cs in [("all", None), ("no_title_overlap", clean)]:
        d = pair(T(A), T(B), s, m, cases=cs)
        st = wilcoxon(d.values)
        rows.append(dict(A=A, B=B, set=s, metric=m, subset=subset, n=len(d), diff=d.mean(),
                         rank_biserial=rank_biserial(d.values), p=st.pvalue))
pd.DataFrame(rows).to_csv(OUT / "d_title_overlap_sensitivity.csv", index=False)

# (e) density-change frequency in training sections
pcs = pickle.load(open(R.parent / "data" / "dataset" / "pieces_train.pkl", "rb"))
jumps = []
for p in pcs:
    s = p["sections"]
    for i in range(1, len(s)):
        jumps.append((s[i - 1]["den"], s[i]["den"]))
del pcs
j = np.array(jumps); dd = np.abs(j[:, 1] - j[:, 0])
e = {"n_section_changes": int(len(j)), "frac_den_change_ge4": float((dd >= 4).mean()),
     "frac_den_2_6_or_6_2": float((((j[:, 0] == 2) & (j[:, 1] == 6)) | ((j[:, 0] == 6) & (j[:, 1] == 2))).mean()),
     "frac_den_change_ge1": float((dd >= 1).mean()),
     "dist_abs_den_change": {int(k): float(v) for k, v in zip(*np.unique(dd, return_counts=True))}}
json.dump(e, open(OUT / "e_density_change_frequency.json", "w"), indent=2)
print("done")
