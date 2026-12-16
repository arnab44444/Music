"""Revision R3 (docs/research_design.md, 2026-12-13): CFG robustness. Descriptive.
(a) Apply the frozen selection rule of scripts/cfg_select.py (same score, same tie rule) to the validation
    grids of seeds 1 and 2 (E:/music/tahc/outputs/revision/eval_cfgval) next to seed 0 (outputs/eval_cfgval).
(b) Test cases at w = 1.5 (E:/music/tahc/outputs/revision/eval, seeds 0-2) next to w = 1 and w* = 2 (outputs/eval).
Writes paper/revision/r3a_cfg_grid.csv and r3b_cfg_w15.csv. Does not touch outputs/cfg_choice.json.
"""
import sys
from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent; R = P.parent
OUT = P / "revision"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(P)); sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from make_figures import load  # noqa: E402

M = ["den_acc1", "poly_acc1", "reg_acc1", "inst_f1"]
rows = []
for seed, base in [(0, R / "outputs" / "eval_cfgval"), (1, Path("E:/music/tahc/outputs/revision/eval_cfgval")),
                   (2, Path("E:/music/tahc/outputs/revision/eval_cfgval"))]:
    run = f"transformer_lookaheadcfg_s{seed}"
    sc = []
    for w in [1.0, 1.5, 2.0, 3.0]:
        df = pd.read_csv(base / (run if w == 1.0 else f"{run}_w{w:g}") / "pieces.csv")
        per_set = df.groupby("set")[M].mean()
        r = {"seed": seed, "w": w, "score": float(per_set.mean(axis=1).mean()),
             "contrast_den_acc1": float(per_set.loc["contrast", "den_acc1"]),
             "grammar_errors": float(df["grammar_errors"].mean()), "eos_suppressed": float(df["eos_suppressed"].mean())}
        sc.append(r)
    best = max(r["score"] for r in sc)
    ws = min(r["w"] for r in sc if r["score"] >= best - 0.005)
    for r in sc:
        r["w_star_for_seed"] = ws
    rows += sc
g = pd.DataFrame(rows)
g.to_csv(OUT / "r3a_cfg_grid.csv", index=False)
print(g.round(4).to_string(index=False))

old = load(R / "outputs" / "eval"); new = load(Path("E:/music/tahc/outputs/revision/eval"))
cfgs = ["transformer_lookahead", "transformer_lookaheadcfg", "transformer_lookaheadcfg_w1.5", "transformer_lookaheadcfg_w2"]
new = new[new.cfg != "transformer_lookahead"]  # lookahead seeds 3-4 belong to R6, not to R3
case = pd.concat([old[old.cfg.isin(cfgs)], new[new.cfg.isin(cfgs)]], ignore_index=True)
assert set(case.cfg) == set(cfgs), set(case.cfg)
mets = [m for m in M + ["inst_forbidden", "eos_suppressed", "grammar_errors", "tr_sharp", "entry_early"] if m in case.columns]
t = case.groupby(["set", "cfg"])[mets].mean()
t.round(4).to_csv(OUT / "r3b_cfg_w15.csv")
print(t.round(3).to_string())
