"""Revision R6 + R7 (docs/research_design.md, 2026-12-13). Secondary / descriptive.
R6: C2 - C1 (lookahead - section) paired differences on 5-seed case averages (seeds 0-2 RTX 3060 + seeds 3-4
    Kaggle T4) with 95% bootstrap CI and TOST (paired t, margin +-0.03), next to the 3-seed result; NLL C2 - C1
    on 5 seeds (Welch, TOST margin +-0.01). Also seeds 0-2 vs 3-4 per-seed means.
R7: T4 minus RTX 3060 for the same seed (0) of section, lookahead, gated: per-seed mean difference per metric,
    next to the SD over seeds 0-2 of the RTX 3060 runs (hardware + run-to-run noise vs seed noise).
Writes paper/revision/r6_*.csv, r7_hardware.csv.
"""
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

P = Path(__file__).resolve().parent; R = P.parent
OUT = P / "revision"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from analyze import case_transition_table  # noqa: E402

M = ["den_acc1", "poly_acc1", "reg_acc1", "inst_f1", "inst_forbidden", "tr_pre", "tr_post", "tr_sharp",
     "entry_early", "eos_suppressed", "grammar_errors"]


def load_runs(eval_dir, variants, hw):
    rows = []
    for d in sorted(Path(eval_dir).iterdir()):
        m = re.match(r"transformer_([a-z0-9]+)_s(\d+)$", d.name)
        if not m or m.group(1) not in variants or not (d / "pieces.csv").exists():
            continue
        p = pd.read_csv(d / "pieces.csv"); p["cfg"] = m.group(1); p["seed"] = int(m.group(2)); p["hw"] = hw
        t = d / "transitions.csv"
        if t.exists() and t.stat().st_size > 2:
            p = p.merge(case_transition_table(pd.read_csv(t)), on=["set", "case"], how="left")
        rows.append(p)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def boot(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(x[rng.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


def tost(x, margin):
    n = len(x); se = x.std(ddof=1) / np.sqrt(n); m = x.mean()
    return max(1 - stats.t.cdf((m + margin) / se, n - 1), stats.t.cdf((m - margin) / se, n - 1))


pd.set_option("display.width", 250)
base = load_runs(R / "outputs" / "eval", {"section", "lookahead", "gated"}, "3060")
extra = load_runs("E:/music/tahc/outputs/revision/eval", {"section", "lookahead"}, "T4")
extra = extra[extra.seed.isin([3, 4])] if len(extra) else extra

# ---------------- R6
if len(extra) and extra.groupby("cfg").seed.nunique().reindex(["section", "lookahead"]).eq(2).all():
    allc = pd.concat([base[base.cfg.isin(["section", "lookahead"])], extra], ignore_index=True)
    mets = [m for m in M if m in allc.columns]
    rows = []
    for label, seeds in [("3 seeds (0-2)", [0, 1, 2]), ("5 seeds (0-4)", [0, 1, 2, 3, 4]), ("2 seeds (3-4, T4)", [3, 4])]:
        c = allc[allc.seed.isin(seeds)].groupby(["set", "cfg", "case"])[mets].mean().reset_index()
        for s in ["real", "swap", "contrast"]:
            a = c[(c.set == s) & (c.cfg == "lookahead")].set_index("case")
            b = c[(c.set == s) & (c.cfg == "section")].set_index("case")
            for m in ["tr_sharp", "den_acc1", "tr_post", "entry_early", "eos_suppressed", "reg_acc1"]:
                d = (a[m] - b[m]).dropna().round(12).values
                if len(d) < 10:
                    continue
                lo, hi = boot(d)
                rows.append(dict(seeds=label, set=s, metric=m, n=len(d), diff=d.mean(), ci_lo=lo, ci_hi=hi,
                                 p_tost_0_03=tost(d, 0.03)))
    r6 = pd.DataFrame(rows); r6.round(4).to_csv(OUT / "r6_c2_minus_c1.csv", index=False)
    print(r6.round(4).to_string(index=False))
    per_seed = allc.groupby(["set", "cfg", "seed", "hw"])[mets].mean().reset_index()
    per_seed.round(4).to_csv(OUT / "r6_per_seed.csv", index=False)
    print(per_seed[per_seed.set == "real"][["cfg", "seed", "hw", "den_acc1", "tr_sharp", "entry_early", "eos_suppressed"]].round(3).to_string(index=False))
    nll = {}
    for f in glob.glob(str(R / "outputs" / "nll" / "transformer_*.json")) + glob.glob("E:/music/tahc/outputs/revision/nll/transformer_*.json"):
        j = json.load(open(f)); mm = re.match(r"transformer_([a-z0-9]+)_s(\d+)$", j["run"])
        if mm and mm.group(1) in ("section", "lookahead"):
            nll[(mm.group(1), int(mm.group(2)))] = j["summary"]["all"]["nll"]
    nr = []
    for label, seeds in [("3 seeds", [0, 1, 2]), ("5 seeds", [0, 1, 2, 3, 4])]:
        a = np.array([nll[("lookahead", s)] for s in seeds]); b = np.array([nll[("section", s)] for s in seeds])
        diff = a.mean() - b.mean(); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = np.sqrt(va + vb)
        dfw = se ** 4 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); tq = stats.t.ppf(0.975, dfw)
        nr.append(dict(seeds=label, diff=diff, ci_lo=diff - tq * se, ci_hi=diff + tq * se,
                       p_welch=2 * (1 - stats.t.cdf(abs(diff) / se, dfw)),
                       p_tost_0_01=max(1 - stats.t.cdf((diff + 0.01) / se, dfw), stats.t.cdf((diff - 0.01) / se, dfw)),
                       nll_section=list(np.round(b, 4)), nll_lookahead=list(np.round(a, 4))))
    pd.DataFrame(nr).to_csv(OUT / "r6_nll.csv", index=False); print(pd.DataFrame(nr).round(4).to_string(index=False))
else:
    print("R6: seed 3/4 evaluations not complete yet")

# ---------------- R7
t4 = load_runs("E:/music/tahc/outputs/revision/eval_t4", {"section", "lookahead", "gated"}, "T4") if Path("E:/music/tahc/outputs/revision/eval_t4").exists() else pd.DataFrame()
if len(t4):
    mets = [m for m in M if m in t4.columns]
    rows = []
    for cfg in sorted(t4.cfg.unique()):
        for s in ["real", "swap", "contrast"]:
            a = t4[(t4.cfg == cfg) & (t4.set == s)][mets].mean()
            g = base[(base.cfg == cfg) & (base.set == s)]
            b = g[g.seed == 0][mets].mean()
            sd = g.groupby("seed")[mets].mean().std(ddof=1)
            for m in mets:
                rows.append(dict(cfg=cfg, set=s, metric=m, t4_s0=a[m], rtx_s0=b[m], diff=a[m] - b[m],
                                 rtx_seed_sd=sd[m], ratio=abs(a[m] - b[m]) / sd[m] if sd[m] > 0 else np.nan))
    r7 = pd.DataFrame(rows); r7.round(4).to_csv(OUT / "r7_hardware.csv", index=False)
    print(r7[r7.metric.isin(["den_acc1", "tr_sharp", "entry_early", "eos_suppressed", "tr_pre"])].round(3).to_string(index=False))
    print("median |diff|/seedSD:", r7.ratio.median().round(2), " share > 2 SD:", (r7.ratio > 2).mean().round(2))
    nl = []
    for f in glob.glob("E:/music/tahc/outputs/revision/nll_t4/transformer_*.json"):
        j = json.load(open(f)); o = json.load(open(R / "outputs" / "nll" / Path(f).name))
        nl.append(dict(run=j["run"], nll_t4=j["summary"]["all"]["nll"], nll_rtx=o["summary"]["all"]["nll"]))
    if nl:
        nl = pd.DataFrame(nl); nl["diff"] = nl.nll_t4 - nl.nll_rtx; nl.round(5).to_csv(OUT / "r7_nll.csv", index=False)
        print(nl.round(5).to_string(index=False))
else:
    print("R7: no T4 evaluations yet")
