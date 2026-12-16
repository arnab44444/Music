"""Revision R1 (docs/research_design.md, 2026-12-13): END-only control `btcend`.

HR1 btcend < btc,       real  eos_suppressed     HR2 btcend < btc,       swap eos_suppressed
HR3 btcend < lookahead, real  entry_early        HR4 btcend < lookahead, swap entry_early
One-sided Wilcoxon signed-rank on seed-averaged case values (seeds 0-2), Holm over the four,
matched-pairs rank-biserial. Also: btcend - lookahead difference in eos_suppressed with a 95% bootstrap CI
(no test), and descriptive means of btcend next to btc / lookahead / section.
Writes paper/revision/r1_btcend_tests.csv and r1_btcend_means.csv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

P = Path(__file__).resolve().parent; R = P.parent
OUT = P / "revision"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(P)); sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from make_figures import load  # noqa: E402
from analyze import rank_biserial  # noqa: E402


def boot(d, n=10000, seed=0):  # same as revision_analyses.boot
    x = d.values; rng = np.random.default_rng(seed)
    return np.percentile(x[rng.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); k = len(p); adj = np.empty(k); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (k - i) * p[j])); adj[j] = run
    return adj


old = load(R / "outputs" / "eval")
new = load(Path("E:/music/tahc/outputs/revision/eval"))
case = pd.concat([old[old.cfg.isin(["transformer_btc", "transformer_lookahead", "transformer_section"])],
                  new[new.cfg == "transformer_btcend"]], ignore_index=True)
seeds_ok = sorted(p.name for p in Path("E:/music/tahc/outputs/revision/eval").glob("transformer_btcend_s*") if (p / "pieces.csv").exists())
assert seeds_ok == [f"transformer_btcend_s{s}" for s in range(3)], seeds_ok


def diff(A, B, s, m):
    a = case[(case.set == s) & (case.cfg == A)].set_index("case")[m]
    b = case[(case.set == s) & (case.cfg == B)].set_index("case")[m]
    return (a - b).dropna().round(12)  # float noise (~1e-16) must not break exact ties


hyps = [("HR1", "transformer_btc", "real", "eos_suppressed"), ("HR2", "transformer_btc", "swap", "eos_suppressed"),
        ("HR3", "transformer_lookahead", "real", "entry_early"), ("HR4", "transformer_lookahead", "swap", "entry_early")]
rows = []
for h, B, s, m in hyps:
    d = diff("transformer_btcend", B, s, m)
    p = wilcoxon(d, alternative="less", zero_method="wilcox").pvalue if (d != 0).any() else 1.0
    lo, hi = boot(d)
    rows.append(dict(hyp=h, A="btcend", B=B.replace("transformer_", ""), set=s, metric=m, n=len(d),
                     mean_A=case[(case.set == s) & (case.cfg == "transformer_btcend")][m].mean(),
                     mean_B=case[(case.set == s) & (case.cfg == B)][m].mean(),
                     diff=d.mean(), ci_lo=lo, ci_hi=hi, p_one_sided=p, r_rb=rank_biserial(d)))
t = pd.DataFrame(rows)
t["p_holm"] = holm(t.p_one_sided.values)
t["supported"] = t.p_holm < 0.05
for s in ["real", "swap"]:
    d = diff("transformer_btcend", "transformer_lookahead", s, "eos_suppressed")
    lo, hi = boot(d)
    t.loc[len(t)] = dict(hyp="descr", A="btcend", B="lookahead", set=s, metric="eos_suppressed", n=len(d),
                         mean_A=case[(case.set == s) & (case.cfg == "transformer_btcend")]["eos_suppressed"].mean(),
                         mean_B=case[(case.set == s) & (case.cfg == "transformer_lookahead")]["eos_suppressed"].mean(),
                         diff=d.mean(), ci_lo=lo, ci_hi=hi)
t.to_csv(OUT / "r1_btcend_tests.csv", index=False)
mets = ["den_acc1", "poly_acc1", "reg_acc1", "inst_f1", "eos_suppressed", "grammar_errors",
        "tr_pre", "tr_post", "tr_sharp", "entry_early", "exit_late"]
mets = [m for m in mets if m in case.columns]
means = case.groupby(["set", "cfg"])[mets].mean().round(4)
means.to_csv(OUT / "r1_btcend_means.csv")
pd.set_option("display.width", 220)
print(t.round(4).to_string())
print(means.to_string())
