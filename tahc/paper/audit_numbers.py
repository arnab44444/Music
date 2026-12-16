"""Audit: recompute every table cell of tahc_ijmir.tex from tahc/outputs and compare.

Prints each mismatch (tex value vs recomputed value, rounded as printed). Exit code 1 if any.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

P = Path(__file__).resolve().parent
R = P.parent
sys.path.insert(0, str(P)); sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from make_figures import load, means  # noqa: E402

TEX = (P / "tahc_ijmir.tex").read_text(encoding="utf-8")


def table_rows(label):
    i = TEX.index(f"\\label{{tab:{label}}}")
    j = TEX.index("\\botrule", i)
    body = TEX[TEX.index("\\midrule", i) + len("\\midrule"):j]
    rows = {}
    for line in body.split("\n"):
        line = line.strip()
        if not line.endswith("\\\\") or "&" not in line:
            continue
        cells = [c.strip() for c in line[:-2].split("&")]
        rows[cells[0]] = cells[1:]
    return rows


def num(c):
    c = c.replace("\\textbf{", "").replace("}", "").replace("*", "").replace("\\#", "").strip()
    return None if c in ("--", "") else c


def fmt(v, nd=3, lead=False):
    s = f"{v:.{nd}f}"
    return s if lead else s.replace("0.", ".", 1) if s.startswith("0.") else s


bad = []


def check(tab, row, col, texv, val, nd=3, lead=False):
    t = num(texv)
    if t is None:
        if not (val is None or (isinstance(val, float) and np.isnan(val))):
            bad.append((tab, row, col, texv, val))
        return
    exp = fmt(val, nd, lead)
    if t != exp:
        bad.append((tab, row, col, t, exp))


REVISION = {"transformer_btcend", "transformer_gated1", "transformer_gated4", "transformer_lookaheadcfg_w1.5"}
_rev = load(R / "outputs" / "revision" / "eval"); _rev = _rev[_rev.cfg.isin(REVISION)]  # seeds 0-2 only exist for these
M = pd.concat([means(load(R / "outputs" / "eval")), means(_rev)])
_revc = load(R / "outputs" / "revision" / "eval_confirm"); _revc = _revc[_revc.cfg.isin(REVISION)]
CFG = {"LSTM, C0 static": "lstm_static", "C0 static": "transformer_static", "C1 section": "transformer_section",
       "btc": "transformer_btc", "C2 lookahead": "transformer_lookahead", "C2+aux": "transformer_lookaheadaux",
       "Real excerpt": "real", "gated": "transformer_gated", "fullplan": "transformer_fullplan",
       "C2+CFG, $w=1$": "transformer_lookaheadcfg", "C2+CFG, $w=2$": "transformer_lookaheadcfg_w2",
       "btcend$^{\\dagger}$": "transformer_btcend", "gated1$^{\\dagger}$": "transformer_gated1",
       "gated4$^{\\dagger}$": "transformer_gated4", "C2+CFG, $w=1.5$$^{\\dagger}$": "transformer_lookaheadcfg_w1.5"}


def g(mm, s, cfg, m):
    try:
        return float(mm.loc[(s, cfg), m])
    except KeyError:
        return None

# Table 2 adherence
cols = [("real", "den_acc1"), ("real", "poly_acc1"), ("real", "reg_acc1"), ("real", "inst_f1"), ("real", "inst_forbidden"),
        ("swap", "den_acc1"), ("swap", "reg_acc1"), ("swap", "inst_f1"), ("swap", "inst_forbidden"),
        ("contrast", "den_acc1"), ("contrast", "reg_acc1")]
for name, cells in table_rows("adherence").items():
    for (s, m), c in zip(cols, cells):
        check("T2", name, f"{s}.{m}", c, g(M, s, CFG[name], m))

# Table 3 transitions
cols = [("real", "tr_pre", 3), ("real", "tr_post", 3), ("real", "tr_sharp", 3), ("real", "tr_abslag", 2), ("real", "entry_early", 3),
        ("real", "entry_hit", 3), ("real", "exit_early", 3), ("real", "eos_suppressed", 3),
        ("swap", "tr_pre", 3), ("swap", "tr_post", 3), ("swap", "tr_sharp", 3), ("swap", "eos_suppressed", 3)]
for name, cells in table_rows("transitions").items():
    for (s, m, nd), c in zip(cols, cells):
        check("T3", name, f"{s}.{m}", c, g(M, s, CFG[name], m), nd, lead=(nd == 2))

# Table 5 follow-ups
MC = pd.concat([means(load(R / "outputs" / "eval_confirm")), means(_revc)])
cols = [("contrast", "den_acc1"), ("swap", "inst_forbidden"), ("swap", "tr_sharp"), ("real", "entry_early"),
        ("real", "eos_suppressed"), ("real", "grammar_errors")]
ccols = [("contrast", "den_acc1"), ("swap", "inst_forbidden"), ("swap", "tr_sharp"), ("real", "entry_early"), ("real", "eos_suppressed")]
for name, cells in table_rows("followup").items():
    for (s, m), c in zip(cols, cells[:6]):
        check("T5", name, f"main.{s}.{m}", c, g(M, s, CFG[name], m))
    for (s, m), c in zip(ccols, cells[6:]):
        check("T5", name, f"conf.{s}.{m}", c, g(MC, s, CFG[name], m))

# Table 4 NLL
import glob
nll = {}
for f in glob.glob(str(R / "outputs" / "nll" / "*.json")) + glob.glob(str(R / "outputs" / "revision" / "nll" / "*.json")):
    j = json.load(open(f)); m = re.match(r"(.+)_s(\d+)$", j["run"])
    if int(m.group(2)) > 2:  # seeds 3-4 of C1/C2 (revision R6) are not in Table 4
        continue
    nll.setdefault(m.group(1), []).append((j["summary"]["all"]["nll"], j["summary"]["since_0"]["nll"]))
NC = dict(CFG); NC["C2, CFG-trained"] = "transformer_lookaheadcfg"
for name, cells in table_rows("cost").items():
    a = np.array(nll[NC[name]])
    mu, sd, b0 = a[:, 0].mean(), a[:, 0].std(ddof=1), a[:, 1].mean()
    exp_all = f"{fmt(mu, 4)} ({fmt(sd, 4)})"
    if cells[0] != exp_all:
        bad.append(("T4", name, "nll", cells[0], exp_all))
    check("T4", name, "since0", cells[1], b0, 4, lead=b0 >= 1)

# Table 6 FIGARO
F = pd.read_csv(R / "outputs" / "tables" / "figaro_unseen_tests.csv")
FN = pd.read_csv(P / "revision" / "r4_figaro_nochords_tests.csv")
MET = {"Den": "den_acc1", "Inst F1": "inst_f1", "Forb.": "inst_forbidden", "Reg": "reg_acc1"}
i = TEX.index("\\label{tab:figaro}"); body = TEX[TEX.index("\\midrule", i):TEX.index("\\botrule", i)]
for line in body.split("\n"):
    if "&" not in line:
        continue
    st, met, fg, fgn, c2, cfg = [c.strip().rstrip("\\").strip() for c in line.split("&")]
    st = st.lower(); m = MET[met]
    for model, cell in [("lookahead", c2), ("cfg_w2", cfg)]:
        r = F[(F.model == model) & (F.set == st) & (F.metric == m)].iloc[0]
        rn = FN[(FN.model == model) & (FN.set == st) & (FN.metric == m)].iloc[0]
        if num(cell) != fmt(r.ours) or fmt(rn.ours) != fmt(r.ours):
            bad.append(("T6", f"{st}.{met}", model, cell, fmt(r.ours)))
        if ("*" in cell) != (r.p_holm < 0.05):
            bad.append(("T6", f"{st}.{met}", model + " star", cell, f"p_holm={r.p_holm}"))
        if ("\\#" in cell) != (rn.p_holm < 0.05):
            bad.append(("T6", f"{st}.{met}", model + " #", cell, f"p_holm_nochord={rn.p_holm}"))
        if num(fg) != fmt(r.figaro):
            bad.append(("T6", f"{st}.{met}", "figaro", fg, fmt(r.figaro)))
        if num(fgn) != fmt(rn.figaro):
            bad.append(("T6", f"{st}.{met}", "figaro no chords", fgn, fmt(rn.figaro)))

# bold markers in Table 2: best model value per column (excluding real excerpt)
rows = table_rows("adherence")
names = [n for n in rows if n != "Real excerpt"]
for k in range(len(next(iter(rows.values())))):
    vals = {n: float("0" + num(rows[n][k])) for n in names}
    forb = k in (4, 8)
    best = min(vals.values()) if forb else max(vals.values())
    for n in names:
        isb = "\\textbf" in rows[n][k]
        if isb != (vals[n] == best):
            bad.append(("T2 bold", n, k, rows[n][k], f"best={best}"))

print("MISMATCHES:", len(bad))
for b in bad:
    print("  ", b)
sys.exit(1 if bad else 0)
