"""Revision R8 (docs/research_design.md, 2026-12-13): confirmation of R1 / R2 on cases_confirm.pkl.
HC1 btcend < btc, real eos_suppressed        HC2 btcend < btc, swap eos_suppressed
HC3 btcend < lookahead, real entry_early     HC4 btcend < lookahead, swap entry_early
HC5 gated1 < gated4, real entry_early        HC6 gated1 < gated4, real tr_pre
One-sided Wilcoxon on seed-averaged case values (differences rounded to 1e-12), Holm over the six, rank-biserial.
Writes paper/revision/r8_confirm_tests.csv and r8_confirm_means.csv.
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

P = Path(__file__).resolve().parent; R = P.parent
OUT = P / "revision"
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from analyze import case_transition_table, rank_biserial, holm  # noqa: E402


def load_runs(eval_dir, variants):
    rows = []
    for d in sorted(Path(eval_dir).iterdir()):
        m = re.match(r"transformer_([a-z0-9]+)_s(\d+)$", d.name)
        if not m or m.group(1) not in variants or not (d / "pieces.csv").exists():
            continue
        p = pd.read_csv(d / "pieces.csv"); p["cfg"] = m.group(1); p["seed"] = int(m.group(2))
        t = d / "transitions.csv"
        if t.exists() and t.stat().st_size > 2:
            p = p.merge(case_transition_table(pd.read_csv(t)), on=["set", "case"], how="left")
        rows.append(p)
    return pd.concat(rows, ignore_index=True)


df = pd.concat([load_runs(R / "outputs" / "eval_confirm", {"section", "lookahead", "gated"}),
                load_runs("E:/music/tahc/outputs/revision/eval_confirm", {"btc", "btcend", "gated1", "gated4"})], ignore_index=True)
ns = df.groupby("cfg").seed.nunique()
assert len(ns) == 7 and (ns == 3).all(), ns
M = [m for m in ["den_acc1", "poly_acc1", "reg_acc1", "inst_f1", "inst_forbidden", "tr_pre", "tr_post", "tr_sharp",
                 "entry_early", "entry_hit", "eos_suppressed", "grammar_errors"] if m in df.columns]
case = df.groupby(["set", "cfg", "case"])[M].mean().reset_index()
hyps = [("HC1", "btcend", "btc", "real", "eos_suppressed"), ("HC2", "btcend", "btc", "swap", "eos_suppressed"),
        ("HC3", "btcend", "lookahead", "real", "entry_early"), ("HC4", "btcend", "lookahead", "swap", "entry_early"),
        ("HC5", "gated1", "gated4", "real", "entry_early"), ("HC6", "gated1", "gated4", "real", "tr_pre")]
rows = []
for h, A, B, s, m in hyps:
    a = case[(case.set == s) & (case.cfg == A)].set_index("case")[m]
    b = case[(case.set == s) & (case.cfg == B)].set_index("case")[m]
    d = (a - b).dropna().round(12)
    p = wilcoxon(d.values, alternative="less", zero_method="wilcox").pvalue if (d != 0).any() else 1.0
    rows.append(dict(hyp=h, A=A, B=B, set=s, metric=m, n=len(d), mean_A=a.mean(), mean_B=b.mean(), diff=d.mean(),
                     p_one_sided=p, r_rb=rank_biserial(d.values)))
t = pd.DataFrame(rows); t["p_holm"] = holm(t.p_one_sided.values); t["supported"] = t.p_holm < 0.05
t.to_csv(OUT / "r8_confirm_tests.csv", index=False)
means = case.groupby(["set", "cfg"])[M].mean()
means.round(4).to_csv(OUT / "r8_confirm_means.csv")
pd.set_option("display.width", 250)
print(t.round(4).to_string(index=False)); print(means.round(3).to_string())

# descriptive (no test): btcend - lookahead in early-EOS attempts with 95% bootstrap CI, as in R1
rng = np.random.default_rng(0); ci = []
for s in ["real", "swap"]:
    a = case[(case.set == s) & (case.cfg == "btcend")].set_index("case")["eos_suppressed"]
    b = case[(case.set == s) & (case.cfg == "lookahead")].set_index("case")["eos_suppressed"]
    d = (a - b).dropna().values; bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    ci.append(dict(set=s, diff=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
pd.DataFrame(ci).round(4).to_csv(OUT / "r8_btcend_minus_c2_eos.csv", index=False); print(pd.DataFrame(ci).round(4))
