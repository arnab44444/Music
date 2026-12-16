"""Collect every number needed for the manuscript from E:/music/tahc/outputs (read-only)."""
import json, re, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = Path("E:/music/tahc")
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from analyze import case_transition_table, boot_ci, rank_biserial, holm

KEY = ["den_acc1", "poly_acc1", "reg_acc1", "inst_f1", "inst_forbidden", "tr_pre", "tr_post", "tr_sharp",
       "tr_abslag", "tr_ontime", "entry_hit", "entry_early", "exit_clear", "exit_early", "eos_suppressed", "grammar_errors"]

def load(eval_dir):
    rows = []
    for d in sorted(Path(eval_dir).iterdir()):
        if not (d / "pieces.csv").exists(): continue
        if d.name == "real_reference": cfg, seed = "real", 0
        else:
            m = re.match(r"(transformer|lstm)_([a-z]+)_s(\d+)(_w[\d.]+)?$", d.name)
            if not m: continue
            cfg = f"{m.group(1)}_{m.group(2)}" + (m.group(4) or ""); seed = int(m.group(3))
        p = pd.read_csv(d / "pieces.csv"); p["cfg"] = cfg; p["seed"] = seed
        t = pd.read_csv(d / "transitions.csv") if (d / "transitions.csv").exists() and (d / "transitions.csv").stat().st_size > 2 else pd.DataFrame()
        if len(t): p = p.merge(case_transition_table(t), on=["set", "case"], how="left")
        rows.append(p)
    return pd.concat(rows, ignore_index=True)

def table(df, metrics=KEY):
    ms = [m for m in metrics if m in df.columns]
    case = df.groupby(["set", "cfg", "case"])[ms].mean().reset_index()
    out = case.groupby(["set", "cfg"])[ms].mean()
    nseed = df.groupby(["set", "cfg"]).seed.nunique().rename("n_seeds")
    return case, out.join(nseed)

def paired(case, A, B, s, m):
    ga = case[(case.set == s) & (case.cfg == A)].set_index("case")[m]
    gb = case[(case.set == s) & (case.cfg == B)].set_index("case")[m]
    d = (ga - gb).dropna().round(12)  # float-noise tie fix (docs/research_design.md, NUMERICAL FIX)
    if len(d) < 10 or np.all(d == 0): return None
    st = wilcoxon(d.values)
    return dict(set=s, A=A, B=B, metric=m, n=len(d), A_mean=ga.mean(), B_mean=gb.mean(), diff=d.mean(), p=st.pvalue, rb=rank_biserial(d.values))

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
out = {}
for name in ["eval", "eval_small", "eval_medium", "eval_large", "eval_pop909", "eval_h64", "eval_seg_coarse", "eval_seg_fine", "eval_confirm"]:
    df = load(R / "outputs" / name)
    case, t = table(df)
    out[name] = (case, t)
    print(f"\n########## {name}  cases per set: {df.groupby('set').case.nunique().to_dict()}")
    print(t.round(3).to_string())
    case.to_csv(f"case_{name}.csv", index=False)

# exploratory follow-up tests on the main test cases (vs lookahead), Holm within this family
case = out["eval"][0]
fam = []
for A in ["transformer_gated", "transformer_fullplan", "transformer_lookaheadcfg", "transformer_lookaheadcfg_w2"]:
    for s in ["real", "swap", "contrast"]:
        for m in ["den_acc1", "poly_acc1", "reg_acc1", "inst_f1", "inst_forbidden", "tr_sharp", "entry_early", "eos_suppressed"]:
            r = paired(case, A, "transformer_lookahead", s, m)
            if r: fam.append(r)
fam = pd.DataFrame(fam); fam["p_holm"] = holm(fam.p.values)
print("\n######## follow-up exploratory tests vs lookahead (main test cases)"); print(fam.round(4).to_string())
fam.to_csv("followup_tests.csv", index=False)

# scale: section vs static and lookahead vs section per size (den_acc1, tr_sharp, eos)
print("\n######## scale tests")
sc = []
for name in ["eval_small", "eval_medium", "eval", "eval_large"]:
    case = out[name][0]
    for A, B in [("transformer_section", "transformer_static"), ("transformer_lookahead", "transformer_section")]:
        for s in ["real", "swap", "contrast"]:
            for m in ["den_acc1", "tr_sharp", "eos_suppressed", "entry_early", "reg_acc1"]:
                r = paired(case, A, B, s, m)
                if r: r["size"] = name; sc.append(r)
sc = pd.DataFrame(sc); print(sc.round(4).to_string()); sc.to_csv("scale_tests.csv", index=False)

# NLL
print("\n######## NLL (all music tokens, test split)")
for d in ["nll", "nll_large"]:
    rows = []
    for f in sorted(glob.glob(str(R / "outputs" / d / "*.json"))):
        j = json.load(open(f)); m = re.match(r"(.+)_s(\d+)$", j["run"])
        s = j["summary"]
        rows.append(dict(cfg=m.group(1), seed=int(m.group(2)), nll=s["all"]["nll"], since0=s.get("since_0", {}).get("nll"), interior=s.get("interior", {}).get("nll")))
    if rows:
        x = pd.DataFrame(rows); print(d); print(x.groupby("cfg")[["nll", "since0", "interior"]].agg(["mean", "std", "count"]).round(4).to_string())
for d in ["kaggle_small", "kaggle_medium", "kaggle_large"]:
    for f in sorted(glob.glob(str(R / "outputs" / d / "**" / "*.json"), recursive=True)):
        try:
            j = json.load(open(f))
        except Exception:
            continue
        if isinstance(j, dict) and ("params" in j or "summary" in j):
            print(d, Path(f).relative_to(R / "outputs"), "params", j.get("params"), "nll", (j.get("summary") or {}).get("all", {}).get("nll"))
