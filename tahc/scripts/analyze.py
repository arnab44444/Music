"""Aggregate evaluation outputs into paper tables with the pre-registered statistics.

Unit of analysis = test case. For each configuration, case values are averaged over
training seeds; 95 % CIs by bootstrap over cases; paired Wilcoxon signed-rank tests with
Holm correction; matched-pairs rank-biserial effect sizes. Seed-level SD is also reported.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from_root = Path(__file__).resolve().parents[1]
PIECE_METRICS = ["den_acc", "den_acc1", "poly_acc1", "reg_acc1", "inst_f1", "inst_forbidden",
                 "grammar_errors", "eos_suppressed", "empty_bar_ratio", "pc_entropy", "scale_consistency", "bar_pc_entropy",
                 "bar_pitch_range", "mean_ioi", "mean_dur", "groove_consistency"]
QUALITY = ["pc_entropy", "scale_consistency", "bar_pc_entropy", "bar_pitch_range", "mean_ioi", "mean_dur",
           "groove_consistency", "empty_bar_ratio"]


def case_transition_table(tr: pd.DataFrame) -> pd.DataFrame:
    """Case-level transition summaries."""
    rows = []
    for (s, c), g in tr.groupby(["set", "case"]):
        r = {"set": s, "case": c}
        num = g[g.attr.isin(["den", "poly", "reg"])]
        if len(num):
            r["tr_pre"] = num.pre.mean()
            r["tr_post"] = num.post.mean()
            r["tr_sharp"] = (num.post - num.pre).mean()
            r["tr_abslag"] = num.lag.abs().mean()
            r["tr_ontime"] = (num.lag == 0).mean()
        den = g[g.attr == "den"]
        if len(den):
            r["den_sharp"] = (den.post - den.pre).mean()
            r["den_pre"] = den.pre.mean()
            r["den_post"] = den.post.mean()
            r["den_abslag"] = den.lag.abs().mean()
        ent, ex = g[g.attr == "inst_entry"], g[g.attr == "inst_exit"]
        if len(ent):
            r["entry_hit"] = ent.post.mean(); r["entry_early"] = ent.pre.mean()
        if len(ex):
            # metrics.transitions: for exits, post = absence in b,b+1 (ideal 1) and
            # pre = absence in b-2,b-1, i.e. premature removal (ideal 0)
            r["exit_clear"] = ex.post.mean(); r["exit_early"] = ex.pre.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def load_eval(eval_dir: Path):
    pieces, trans = [], []
    for d in sorted(eval_dir.iterdir()):
        if not (d / "pieces.csv").exists():
            continue
        m = re.match(r"(transformer|lstm)_(static|section|lookahead|btc|lookaheadaux)_s(\d+)$", d.name)
        if d.name == "real_reference":
            cfg, seed = "real", 0
        elif m:
            cfg, seed = f"{m.group(1)}_{m.group(2)}", int(m.group(3))
        else:
            continue
        p = pd.read_csv(d / "pieces.csv"); p["cfg"] = cfg; p["seed"] = seed
        t = pd.read_csv(d / "transitions.csv") if (d / "transitions.csv").stat().st_size > 2 else pd.DataFrame()
        if len(t):
            ct = case_transition_table(t)
            p = p.merge(ct, on=["set", "case"], how="left")
        pieces.append(p)
    return pd.concat(pieces, ignore_index=True)


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    from scipy.stats import rankdata
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default=str(from_root / "outputs" / "eval"))
    ap.add_argument("--out", default=str(from_root / "outputs" / "tables"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load_eval(Path(a.eval_dir))
    metrics = [m for m in PIECE_METRICS + ["tr_pre", "tr_post", "tr_sharp", "tr_abslag", "tr_ontime", "den_sharp",
                                            "den_pre", "den_post", "den_abslag", "entry_hit", "entry_early",
                                            "exit_clear", "exit_early"] if m in df.columns]
    # case-level (seed-averaged) values
    case = df.groupby(["set", "cfg", "case"])[metrics].mean().reset_index()
    seedlvl = df.groupby(["set", "cfg", "seed"])[metrics].mean().reset_index()
    rows = []
    for (s, c), g in case.groupby(["set", "cfg"]):
        sl = seedlvl[(seedlvl.set == s) & (seedlvl.cfg == c)]
        for mtr in metrics:
            mu, lo, hi = boot_ci(g[mtr])
            rows.append({"set": s, "cfg": c, "metric": mtr, "mean": mu, "ci_lo": lo, "ci_hi": hi,
                         "seed_sd": sl[mtr].std(ddof=1) if len(sl) > 1 else np.nan, "n_seeds": len(sl),
                         "n_cases": int(g[mtr].notna().sum())})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary_long.csv", index=False)

    # pre-declared paired comparisons
    pairs = [("transformer_section", "transformer_static"), ("transformer_lookahead", "transformer_section"),
             ("transformer_lookahead", "transformer_static"), ("lstm_static", "transformer_static"),
             ("transformer_btc", "transformer_section"), ("transformer_lookahead", "transformer_btc"),
             ("transformer_lookaheadaux", "transformer_lookahead")]
    primary = ["den_acc1", "poly_acc1", "reg_acc1", "inst_f1", "inst_forbidden", "tr_pre", "tr_post", "tr_sharp",
               "tr_abslag", "entry_hit", "entry_early", "exit_clear", "exit_early", "eos_suppressed"]
    tests = []
    for s in case.set.unique():
        for A, B in pairs:
            ga = case[(case.set == s) & (case.cfg == A)].set_index("case")
            gb = case[(case.set == s) & (case.cfg == B)].set_index("case")
            if ga.empty or gb.empty:
                continue
            for mtr in primary:
                if mtr not in ga:
                    continue
                # round: float noise (~1e-16) must not break exact ties (docs/research_design.md, NUMERICAL FIX)
                d = (ga[mtr] - gb[mtr]).dropna().round(12)
                if len(d) < 10 or np.all(d == 0):
                    continue
                st = wilcoxon(d.values, zero_method="wilcox")
                tests.append({"set": s, "A": A, "B": B, "metric": mtr, "n": len(d), "mean_diff": d.mean(),
                              "median_diff": d.median(), "p": st.pvalue, "rank_biserial": rank_biserial(d.values)})
    tt = pd.DataFrame(tests)
    if len(tt):
        tt["p_holm"] = np.nan
        for s in tt.set.unique():
            idx = tt.set == s
            tt.loc[idx, "p_holm"] = holm(tt.loc[idx, "p"].values)
    tt.to_csv(out / "paired_tests.csv", index=False)

    # quality: overlap area vs real reference on the 'real' set (per seed, then mean +- sd)
    from tahc.metrics import overlap_area  # noqa: E402
    q = []
    real = df[(df.cfg == "real") & (df.set == "real")]
    for c in df.cfg.unique():
        if c == "real":
            continue
        for mtr in QUALITY:
            vals = [overlap_area(g[mtr], real[mtr]) for _, g in df[(df.cfg == c) & (df.set == "real")].groupby("seed")]
            q.append({"cfg": c, "metric": mtr, "OA_mean": np.nanmean(vals), "OA_sd": np.nanstd(vals, ddof=1) if len(vals) > 1 else np.nan,
                      "gen_mean": df[(df.cfg == c) & (df.set == "real")][mtr].mean(), "real_mean": real[mtr].mean()})
    pd.DataFrame(q).to_csv(out / "quality_oa.csv", index=False)

    wide = summ.assign(val=lambda x: x["mean"].round(3).astype(str) + " [" + x.ci_lo.round(3).astype(str) + ", " + x.ci_hi.round(3).astype(str) + "]")
    wide = wide.pivot_table(index=["set", "metric"], columns="cfg", values="val", aggfunc="first")
    wide.to_csv(out / "summary_wide.csv")
    print(wide.to_string())
    if len(tt):
        print(tt.round(4).to_string())


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(from_root / "src"))
    main()
