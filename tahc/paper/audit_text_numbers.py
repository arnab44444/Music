"""Audit numbers in the running text (outside tables) of tahc_ijmir.tex.

Builds a pool of every value the outputs can justify (means of all eval sets, paired tests,
follow-up and scale tests, NLL, OA, FIGARO, confirmation, CFG grid, data statistics) at the
printed precision, then lists every decimal in the text with its context and whether it is
found in the pool. Unmatched numbers must be checked by hand.
"""
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

P = Path(__file__).resolve().parent; R = P.parent
sys.path.insert(0, str(P)); sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from make_figures import load, means  # noqa: E402

pool = {}


def add(v, src):
    if v is None or not np.isfinite(v):
        return
    for nd in (2, 3, 4):
        for x in (v, -v, abs(v)):
            s = f"{x:.{nd}f}"
            s2 = s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s
            s2 = s2.replace("-0.", "-.")
            pool.setdefault(s, src); pool.setdefault(s2, src)
    pct = 100 * v
    for nd in (0, 1):
        pool.setdefault(f"{pct:.{nd}f}%", src + " (%)")


for name in ["eval", "eval_small", "eval_medium", "eval_large", "eval_pop909", "eval_h64", "eval_seg_coarse",
             "eval_seg_fine", "eval_confirm"]:
    m = means(load(R / "outputs" / name))
    for (s, c), row in m.iterrows():
        for k, v in row.items():
            add(float(v), f"{name}:{s}:{c}:{k}")
    # differences between configs (for statements like 'improvement of .106')
    for s in m.index.get_level_values(0).unique():
        sub = m.loc[s]
        for a in sub.index:
            for b in sub.index:
                if a != b:
                    for k in ["den_acc1", "eos_suppressed", "reg_acc1", "tr_sharp", "entry_early"]:
                        if k in sub.columns:
                            add(float(sub.loc[a, k] - sub.loc[b, k]), f"{name}:{s}:{a}-{b}:{k}")
for f in ["outputs/tables/paired_tests.csv", "paper/followup_tests.csv", "paper/scale_tests.csv"]:
    t = pd.read_csv(R / f)
    for _, r in t.iterrows():
        for k in ["mean_diff", "diff", "rank_biserial", "rb", "p_holm", "p"]:
            if k in r and pd.notna(r[k]):
                add(float(r[k]), f"{f}:{r.get('set')}:{r.get('A')}:{r.get('B')}:{r.get('metric')}:{k}")
for f in glob.glob(str(R / "outputs" / "nll*" / "*.json")):
    j = json.load(open(f))
    for k, v in j["summary"].items():
        add(v["nll"], f"nll:{j['run']}:{k}")
for d in ["nll", "nll_large"]:
    rows = []
    for f in glob.glob(str(R / "outputs" / d / "*.json")):
        j = json.load(open(f)); rows.append((re.sub(r"_s\d+$", "", j["run"]), j["summary"]["all"]["nll"]))
    df = pd.DataFrame(rows, columns=["c", "v"]).groupby("c").v.mean()
    for c, v in df.items():
        add(v, f"{d}-mean:{c}")
    for a in df.index:
        for b in df.index:
            add(df[a] - df[b], f"{d}-diff:{a}-{b}")
q = pd.read_csv(R / "outputs/tables/quality_oa.csv")
for c, v in q.groupby("cfg").OA_mean.mean().items():
    add(v, f"OA:{c}")
for _, r in pd.read_csv(R / "outputs/tables/figaro_unseen_tests.csv").iterrows():
    add(r.ours, "figaro:ours"); add(r.figaro, "figaro:figaro"); add(r.p_holm, "figaro:p_holm")
for _, r in pd.read_csv(R / "outputs/tables/confirm_H1_H6.csv").iterrows():
    add(r.model, "confirm"); add(r.lookahead, "confirm"); add(r.p_holm, "confirm p_holm")
cfg = json.load(open(R / "outputs/cfg_choice.json"))
for gr in cfg["grid"]:
    for k, v in gr.items():
        add(float(v), f"cfg:{k}")
# replication summary numbers (as printed) and data stats
for x in re.findall(r"\d+\.\d+", (R / "outputs/tables/replication_summary.txt").read_text(encoding="utf-16")):
    pool.setdefault(x, "replication")
meta = json.load(open(R.parent / "data/dataset/meta.json"))
for k, v in meta["stats"].items():
    if isinstance(v, (int, float)):
        pool.setdefault(f"{v:,}", f"meta:{k}"); pool.setdefault(f"{v/1e6:.2f} M", f"meta:{k}")
la = json.load(open(R.parent / "data/dataset/leakage_audit.json"))["summary"]
add(la["cases_title_in_train"], "leakage:cases_title_in_train")

# ---- revision (2026-12-13): every number in paper/revision/*.csv, revision eval means, NLL, exact values
for f in glob.glob(str(P / "revision" / "*.csv")):
    t = pd.read_csv(f)
    for c in t.select_dtypes("number").columns:
        for v in t[c].dropna():
            add(float(v), f"revision:{Path(f).name}:{c}")
for name in ["eval", "eval_confirm", "eval_t4"]:
    m = means(load(R / "outputs" / "revision" / name))
    for (s, c), row in m.iterrows():
        for k, v in row.items():
            add(float(v), f"revision/{name}:{s}:{c}:{k}")
for f in glob.glob(str(R / "outputs" / "revision" / "nll*" / "*.json")):
    j = json.load(open(f))
    add(j["summary"]["all"]["nll"], f"revision nll:{j['run']}")
_tr = []  # cumulative realisation at full precision (paper/revision_analyses.py, part c)
for d in list((R / "outputs" / "eval").iterdir()):
    mm = re.match(r"transformer_(section|btc|lookahead)_s\d+$", d.name)
    if mm or d.name == "real_reference":
        t = pd.read_csv(d / "transitions.csv"); t["cfg"] = mm.group(1) if mm else "real"; _tr.append(t)
_tr = pd.concat(_tr); _tr = _tr[_tr.attr.isin(["den", "poly", "reg"])]
for (s, c), g in _tr.groupby(["set", "cfg"]):
    add((g.lag <= 3).mean(), f"cumreal:{s}:{c}"); add((g.lag == 4).mean(), f"never:{s}:{c}")
_m = means(load(R / "outputs" / "eval")); _rv = means(load(R / "outputs" / "revision" / "eval"))
_mc = means(load(R / "outputs" / "eval_confirm")); _rc = means(load(R / "outputs" / "revision" / "eval_confirm"))
for s in ["real", "swap"]:  # share of the btc -> C2 reduction in early-EOS attempts obtained by END alone
    b, e, c2 = _m.loc[(s, "transformer_btc"), "eos_suppressed"], _rv.loc[(s, "transformer_btcend"), "eos_suppressed"], _m.loc[(s, "transformer_lookahead"), "eos_suppressed"]
    add((b - e) / (b - c2), f"END share main {s}")
    b, e, c2 = _rc.loc[(s, "transformer_btc"), "eos_suppressed"], _rc.loc[(s, "transformer_btcend"), "eos_suppressed"], _mc.loc[(s, "transformer_lookahead"), "eos_suppressed"]
    add((b - e) / (b - c2), f"END share confirm {s}")

tex = (P / "tahc_ijmir.tex").read_text(encoding="utf-8")
body = tex[tex.index("\\abstract{"):tex.index("\\backmatter")]
body = re.sub(r"(?s)\\begin\{table\*?\}.*?\\end\{table\*?\}", "", body)
body = re.sub(r"(?<!\\)%.*", "", body)
unmatched = []
for m in re.finditer(r"(?<![\w.])(-?\$?-?\.\d+|\d+\.\d+)(\\%)?", body):
    tok = m.group(1).replace("$", "")
    pct = m.group(2) is not None
    key = tok + ("%" if pct else "")
    ctx = body[max(0, m.start() - 60):m.end() + 20].replace("\n", " ")
    if key in pool:
        continue
    unmatched.append((key, ctx))
print("decimals in text not found in the output pool:", len(unmatched))
for k, c in unmatched:
    print(f"  {k:>8}  ...{c}...")
