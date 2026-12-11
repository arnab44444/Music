"""Select the classifier-free-guidance weight on VALIDATION cases only (rule fixed before any
result was seen; docs/research_design.md):
  score(w) = mean over sets {real, swap, contrast} of mean(den_acc1, poly_acc1, reg_acc1, inst_f1)
  w* = argmax score; ties (|diff| < 0.005) -> smaller w. w = 1 is plain conditional sampling.
Reads outputs/eval_cfgval/<run>{,_w<w>}/pieces.csv, writes outputs/cfg_choice.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
run = sys.argv[1] if len(sys.argv) > 1 else "transformer_lookaheadcfg_s0"
grid = [1.0, 1.5, 2.0, 3.0]
M = ["den_acc1", "poly_acc1", "reg_acc1", "inst_f1"]
rows = []
for w in grid:
    d = ROOT / "outputs" / "eval_cfgval" / (run if w == 1.0 else f"{run}_w{w:g}") / "pieces.csv"
    if not d.exists():
        sys.exit(f"missing {d}")
    df = pd.read_csv(d)
    per_set = df.groupby("set")[M].mean()
    rows.append({"w": w, "score": float(per_set.mean(axis=1).mean()),
                 **{f"{s}_{m}": float(per_set.loc[s, m]) for s in per_set.index for m in M},
                 "grammar_errors": float(df["grammar_errors"].mean()),
                 "eos_suppressed": float(df["eos_suppressed"].mean())})
best = max(r["score"] for r in rows)
choice = min(r["w"] for r in rows if r["score"] >= best - 0.005)
out = {"run": run, "grid": rows, "w_star": choice, "rule": __doc__}
json.dump(out, open(ROOT / "outputs" / "cfg_choice.json", "w"), indent=2)
print(pd.DataFrame(rows)[["w", "score", "grammar_errors", "eos_suppressed"]].round(4).to_string(index=False))
print("w* =", choice)
