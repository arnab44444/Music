"""Revision R4 (docs/research_design.md, 2026-12-13): FIGARO without chord tokens.
Same procedure as the original unseen-piece comparison (outputs/tables/figaro_unseen_tests.csv):
91 cases per set whose source piece is NOT in FIGARO's training split (cases + cases_confirm),
our models = seed-averaged case values (seeds 0-2), two-sided Wilcoxon, Holm over the 24 tests.
Run for FIGARO with chords (reproduces the original table) and without chords; also the paired
difference FIGARO(no chords) - FIGARO(chords) with 95% bootstrap CIs.
Writes paper/revision/r4_figaro_{chords,nochords}_tests.csv and r4_figaro_chord_effect.csv.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[1]; O = R / "outputs"
OUT = R / "paper" / "revision"; OUT.mkdir(exist_ok=True)
C = ["den_acc1", "reg_acc1", "inst_f1", "inst_forbidden"]
FIG = {"chords": O / "eval_figaro", "nochords": Path("E:/music/tahc/outputs/revision/eval_figaro_nochord")}


def ours(d, n, suf):
    return pd.concat([pd.read_csv(d / f"{n}_s{k}{suf}" / "pieces.csv") for k in range(3)]) \
        .groupby(["set", "case"])[C].mean().reset_index()


def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0; k = len(p)
    for i, j in enumerate(o):
        run = max(run, min(1, (k - i) * p[j])); adj[j] = run
    return adj


def figaro(kind, stem):
    f = pd.read_csv(FIG[kind] / stem / "pieces.csv")
    return f[~f.figaro_train.astype(bool)][["set", "case"] + C]


for kind in FIG:
    rows = []
    for stem, ed in [("cases", "eval"), ("cases_confirm", "eval_confirm")]:
        f = figaro(kind, stem)
        for nm, n, suf in [("lookahead", "transformer_lookahead", ""), ("cfg_w2", "transformer_lookaheadcfg", "_w2")]:
            o = ours(O / ed, n, suf).merge(f, on=["set", "case"], suffixes=("", "_fig"))
            o["stem"] = stem; o["model"] = nm; rows.append(o)
    d = pd.concat(rows); res = []
    for (m, s), g in d.groupby(["model", "set"]):
        for c in C:
            x, y = g[c], g[c + "_fig"]
            dd = (x - y).round(12)  # float noise (~1e-16) must not break exact ties
            p = wilcoxon(dd).pvalue if (dd != 0).any() else 1
            res.append([m, s, c, len(g), x.mean(), y.mean(), p])
    r = pd.DataFrame(res, columns="model set metric n ours figaro p".split())
    r["p_holm"] = holm(r.p.values)
    r.to_csv(OUT / f"r4_figaro_{kind}_tests.csv", index=False)
    print(kind); print(r.round(4).to_string())

rng = np.random.default_rng(0); eff = []
a = pd.concat([figaro("chords", s).assign(stem=s) for s in ["cases", "cases_confirm"]])
b = pd.concat([figaro("nochords", s).assign(stem=s) for s in ["cases", "cases_confirm"]])
m = a.merge(b, on=["stem", "set", "case"], suffixes=("_ch", "_no"))
for s, g in m.groupby("set"):
    for c in C:
        dd = (g[c + "_no"] - g[c + "_ch"]).values
        bs = dd[rng.integers(0, len(dd), (10000, len(dd)))].mean(1)
        eff.append(dict(set=s, metric=c, n=len(dd), chords=g[c + "_ch"].mean(), nochords=g[c + "_no"].mean(),
                        diff=dd.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
e = pd.DataFrame(eff); e.to_csv(OUT / "r4_figaro_chord_effect.csv", index=False); print(e.round(3).to_string())
