"""Compact view of outputs/tables/summary_long.csv (mean ± half 95% CI, number of seeds)."""
import sys
from pathlib import Path

import pandas as pd

T = Path(__file__).resolve().parents[1] / "outputs" / "tables"
CFGS = ["real", "transformer_static", "transformer_section", "transformer_lookahead", "transformer_btc", "lstm_static"]
MS = ["den_acc1", "poly_acc1", "reg_acc1", "inst_f1", "inst_forbidden", "tr_pre", "tr_post", "tr_sharp",
      "tr_abslag", "entry_hit", "entry_early", "exit_clear", "exit_early"]


def main(sets=("real", "swap", "contrast")):
    s = pd.read_csv(T / "summary_long.csv")
    pd.set_option("display.width", 250)
    for st in sets:
        print("=== set", st)
        d = s[s.set == st]
        rows = []
        for m in MS:
            r = {"metric": m}
            for c in CFGS:
                x = d[(d.cfg == c) & (d.metric == m)]
                if x.empty or pd.isna(x["mean"].iloc[0]):
                    r[c.replace("transformer_", "T-")] = ""
                else:
                    hw = (x.ci_hi.iloc[0] - x.ci_lo.iloc[0]) / 2
                    r[c.replace("transformer_", "T-")] = f"{x['mean'].iloc[0]:.3f}±{hw:.3f} n{int(x.n_seeds.iloc[0])}"
            rows.append(r)
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ("real", "swap", "contrast"))
