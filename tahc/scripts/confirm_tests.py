"""Confirmatory tests H1-H6 (docs/research_design.md, frozen before the confirmation cases were generated).

One-sided Wilcoxon signed-rank on seed-averaged case values of outputs/eval_confirm, Holm over the six.
Case differences are rounded to 1e-12 before the test (NUMERICAL FIX, 2026-12-13).
Usage: python scripts/confirm_tests.py [--out outputs/tables]
"""
import argparse, sys
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "paper"))
from analyze import holm  # noqa: E402
from make_figures import load  # noqa: E402

HYP = [("H1", "transformer_lookaheadcfg_w2", "contrast", "den_acc1", "greater"),
       ("H2", "transformer_lookaheadcfg_w2", "swap", "inst_forbidden", "less"),
       ("H3", "transformer_lookaheadcfg_w2", "real", "eos_suppressed", "greater"),
       ("H4", "transformer_gated", "contrast", "den_acc1", "greater"),
       ("H5", "transformer_fullplan", "contrast", "den_acc1", "less"),
       ("H6", "transformer_fullplan", "real", "eos_suppressed", "greater")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(R / "outputs" / "tables")); a = ap.parse_args()
    case = load(R / "outputs" / "eval_confirm")
    rows = []
    for h, A, s, m, alt in HYP:
        x = case[(case.set == s) & (case.cfg == A)].set_index("case")[m]
        y = case[(case.set == s) & (case.cfg == "transformer_lookahead")].set_index("case")[m]
        d = (x - y).dropna().round(12)
        p = wilcoxon(d.values, alternative=alt, zero_method="wilcox").pvalue
        rows.append(dict(H=h, set=s, metric=m, n=len(d), model=x.mean(), lookahead=y.mean(), diff=d.mean(), p=p))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.values); t["supported"] = t.p_holm < 0.05
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t.to_csv(Path(a.out) / "confirm_H1_H6.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
