"""Revision R2 (docs/research_design.md, 2026-12-13): gate width. Descriptive.
gated1 / gated4 (E:/music/tahc/outputs/revision/eval, trained on Kaggle T4 fp16) next to gated (G = 2), lookahead (C2) and
section (C1) (outputs/eval, trained on the RTX 3060 bf16). Seed-averaged case means, seed-level SD, 95%
bootstrap CI of the paired difference to gated (G = 2), and test NLL per variant.
The hardware differs between gated1/gated4 and the rest; R7 measures the size of that effect.
Writes paper/revision/r2_gatewidth_means.csv, r2_gatewidth_diffs.csv, r2_gatewidth_nll.csv.
"""
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

P = Path(__file__).resolve().parent; R = P.parent
OUT = P / "revision"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from analyze import case_transition_table  # noqa: E402

M = ["den_acc1", "poly_acc1", "reg_acc1", "inst_f1", "inst_forbidden", "tr_pre", "tr_post", "tr_sharp",
     "entry_early", "entry_hit", "exit_early", "eos_suppressed", "grammar_errors"]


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


df = pd.concat([load_runs(R / "outputs" / "eval", {"gated", "lookahead", "section"}),
                load_runs("E:/music/tahc/outputs/revision/eval", {"gated1", "gated4"})], ignore_index=True)
n_seeds = df.groupby("cfg").seed.nunique()
assert (n_seeds == 3).all(), n_seeds
mets = [m for m in M if m in df.columns]
case = df.groupby(["set", "cfg", "case"])[mets].mean().reset_index()
seed = df.groupby(["set", "cfg", "seed"])[mets].mean().reset_index()
order = ["section", "gated1", "gated", "gated4", "lookahead"]
means = case.groupby(["set", "cfg"])[mets].mean()
sds = seed.groupby(["set", "cfg"])[mets].std(ddof=1).add_suffix("_seedSD")
tab = means.join(sds).reset_index()
tab["cfg"] = pd.Categorical(tab.cfg, order); tab = tab.sort_values(["set", "cfg"])
tab.round(4).to_csv(OUT / "r2_gatewidth_means.csv", index=False)

rng = np.random.default_rng(0); rows = []
for s in ["real", "swap", "contrast"]:
    base = case[(case.set == s) & (case.cfg == "gated")].set_index("case")
    for c in ["gated1", "gated4", "lookahead"]:
        oth = case[(case.set == s) & (case.cfg == c)].set_index("case")
        for m in mets:
            d = (oth[m] - base[m]).dropna().values
            if len(d) == 0:
                continue
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            rows.append(dict(set=s, A=c, B="gated", metric=m, n=len(d), diff=d.mean(),
                             ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
pd.DataFrame(rows).round(4).to_csv(OUT / "r2_gatewidth_diffs.csv", index=False)

nll = {}
for f in glob.glob(str(R / "outputs" / "nll" / "transformer_*.json")) + glob.glob("E:/music/tahc/outputs/revision/nll/transformer_*.json"):
    j = json.load(open(f)); c = re.sub(r"^transformer_|_s\d+$", "", j["run"])
    if int(re.search(r"_s(\d+)$", j["run"]).group(1)) > 2:  # seeds 3-4 belong to R6, not to R2
        continue
    nll.setdefault(c, []).append(j["summary"]["all"]["nll"])
nt = pd.DataFrame([dict(cfg=c, n=len(nll[c]), nll=np.mean(nll[c]), sd=np.std(nll[c], ddof=1)) for c in order if c in nll])
nt.round(4).to_csv(OUT / "r2_gatewidth_nll.csv", index=False)
pd.set_option("display.width", 250)
print(tab[["set", "cfg"] + mets].round(3).to_string(index=False)); print(nt.round(4).to_string(index=False))
