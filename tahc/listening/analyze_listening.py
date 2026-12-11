"""Pre-registered analysis of the listening study (see docs/research_design.md, 2026-12-12).

Input : --responses  folder of listening_*.json files and/or a CSV exported from the Google Sheet
        (4th column = submission JSON).  key.json maps anonymous clip ids to conditions.
Output: outputs/tables/listening_{exclusions,taskA,taskB,tests}.csv and a printed report.

Exclusions (fixed in advance): incomplete submissions; duplicate pid; a listener who fails a
catch trial (rates a 4-bars-music-then-silence clip as anything other than sparser, i.e. > -1).
Task A: rating ~ condition, crossed random intercepts for listener and item (MixedLM, REML).
  Primary scale q1 (overall quality). Primary contrasts, two-sided, Holm over the three:
    A1 cfg_w2 vs lookahead, A2 cfg_w2 vs figaro, A3 lookahead vs section.
  q2 (coherence) is analysed the same way as secondary.
Task B: score = rating x direction sign (+1 when the plan goes sparse->dense). Primary:
    B1 cfg_w2 > lookahead (one-sided), B2 cfg_w2 vs figaro (two-sided), Holm over the two.
  Per-condition means with 95% CI (listener-clustered bootstrap) are descriptive.
Sensitivity: headphone users only; excluding reported hearing problems.

--simulate N  makes N synthetic listeners with known effects through the real site logic
(group/Latin square) and runs the same analysis: checks the pipeline and gives a power estimate.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

HERE = Path(__file__).parent
TAB = HERE.parent / "outputs/tables"
CONDS_B = ["lookahead", "cfg_w2", "section", "figaro"]


def load(src):
    subs = []
    for f in sorted(glob.glob(str(Path(src) / "*.json"))):
        subs.append(json.load(open(f, encoding="utf8")))
    for f in sorted(glob.glob(str(Path(src) / "*.csv"))):
        for v in pd.read_csv(f, header=None).iloc[:, 3]:
            try:
                subs.append(json.loads(v))
            except (TypeError, ValueError):
                pass
    return subs


def tidy(subs, key, n_a=10, n_b=18):
    excl, A, B, L = [], [], [], []
    seen = set()
    for s in subs:
        pid = s.get("pid")
        why = None
        if pid in seen:
            why = "duplicate"
        elif len(s.get("A", [])) != 5 * n_a or len(s.get("B", [])) != n_b:
            why = "incomplete"
        else:
            catches = [b for b in s["B"] if b["catch"]]
            if any(b["rating"] > -1 for b in catches):
                why = "failed catch"
        seen.add(pid)
        excl.append({"pid": pid, "excluded": why or "", **{f"demo_{k}": v for k, v in s.get("demo", {}).items()}})
        if why:
            continue
        L.append({"pid": pid, **s["demo"]})
        for a in s["A"]:
            k = key[a["clip"]]
            A.append({"pid": pid, "item": a["item"], "cond": k["cond"], "q1": a["q1"], "q2": a["q2"], "pos": a["pos"]})
        for b in s["B"]:
            if b["catch"]:
                continue
            k = key[b["clip"]]
            sign = 1 if k["direction"] == "up" else -1
            B.append({"pid": pid, "item": b["item"], "cond": k["cond"], "direction": k["direction"],
                      "rating": b["rating"], "score": b["rating"] * sign})
    return pd.DataFrame(excl), pd.DataFrame(A), pd.DataFrame(B), pd.DataFrame(L)


def mixed(df, y, ref):
    """Crossed random intercepts (listener, item) via variance components in one group."""
    d = df.copy()
    d["one"] = 1
    m = smf.mixedlm(f"{y} ~ C(cond, Treatment('{ref}'))", d, groups="one",
                    vc_formula={"pid": "0 + C(pid)", "item": "0 + C(item)"}, re_formula="0")
    return m.fit(reml=True, method=["lbfgs", "powell"])


def contrast(fit, a, b, ref):
    """Estimate, SE, z for cond a - cond b from a treatment-coded fit with reference ref."""
    names = list(fit.fe_params.index)
    L = np.zeros(len(names))
    for c, w in [(a, 1), (b, -1)]:
        if c != ref:
            L[names.index(f"C(cond, Treatment('{ref}'))[T.{c}]")] += w
    cov = fit.cov_params().loc[names, names].values
    est = float(L @ fit.fe_params.values)
    se = float(np.sqrt(L @ cov @ L))
    return est, se, est / se


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def boot_ci(df, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pids = df.pid.unique()
    g = {p: d for p, d in df.groupby("pid")}
    out = {}
    for c in sorted(df.cond.unique()):
        ms = []
        for _ in range(n):
            s = rng.choice(pids, len(pids))
            d = pd.concat([g[p] for p in s])
            ms.append(d.loc[d.cond == c, y].mean())
        out[c] = np.percentile(ms, [2.5, 97.5])
    return out


def analyse(A, B, label="main", verbose=True):
    rows = []
    for y in ["q1", "q2"]:
        fit = mixed(A, y, "cfg_w2")
        tests = [("A1", "cfg_w2", "lookahead"), ("A2", "cfg_w2", "figaro"), ("A3", "lookahead", "section")]
        for h, a, b in tests:
            est, se, z = contrast(fit, a, b, "cfg_w2")
            rows.append({"analysis": label, "test": h if y == "q1" else h + "_q2", "scale": y, "a": a, "b": b,
                         "est": est, "se": se, "p": 2 * stats.norm.sf(abs(z)), "primary": y == "q1"})
    fitb = mixed(B, "score", "cfg_w2")
    est, se, z = contrast(fitb, "cfg_w2", "lookahead", "cfg_w2")
    rows.append({"analysis": label, "test": "B1", "scale": "score", "a": "cfg_w2", "b": "lookahead",
                 "est": est, "se": se, "p": stats.norm.sf(z), "primary": True})
    est, se, z = contrast(fitb, "cfg_w2", "figaro", "cfg_w2")
    rows.append({"analysis": label, "test": "B2", "scale": "score", "a": "cfg_w2", "b": "figaro",
                 "est": est, "se": se, "p": 2 * stats.norm.sf(abs(z)), "primary": True})
    r = pd.DataFrame(rows)
    r["p_holm"] = np.nan
    for fam in (["A1", "A2", "A3"], ["B1", "B2"], ["A1_q2", "A2_q2", "A3_q2"]):
        m = r.test.isin(fam)
        r.loc[m, "p_holm"] = holm(r.loc[m, "p"])
    if verbose:
        print(r.round(4).to_string(index=False))
    return r


def simulate(n, key, man, effects_a, effects_b, seed=0):
    """Synthetic listeners following the site's assignment logic (random group, Latin square)."""
    rng = np.random.default_rng(seed)
    subs = []
    item_a = {it["item"]: rng.normal(0, 8) for it in man["task_a"]}
    item_b = {it["item"]: rng.normal(0, 0.3) for it in man["task_b"]}
    for i in range(n):
        g, lis = int(rng.integers(4)), rng.normal(0, 10)
        A = []
        for k, idx in enumerate(rng.permutation(len(man["task_a"]))[:10]):
            it = man["task_a"][idx]
            for pos, clip in enumerate(rng.permutation(it["clips"])):
                mu = 55 + effects_a[key[clip]["cond"]] + lis + item_a[it["item"]]
                q = float(np.clip(rng.normal(mu, 15), 0, 100))
                A.append({"k": k, "item": it["item"], "clip": str(clip), "pos": pos, "q1": round(q), "q2": round(q)})
        B = []
        for j, it in enumerate(man["task_b"]):
            clip = it["clips"][(j + g) % 4]
            kk = key[clip]
            sgn = 1 if kk["direction"] == "up" else -1
            sc = effects_b[kk["cond"]] + item_b[it["item"]] + rng.normal(0, 0.9)
            B.append({"item": it["item"], "clip": clip, "catch": False, "rating": int(np.clip(np.round(sc), -2, 2)) * sgn})
        for j, clip in enumerate(man["catch"]):
            B.append({"item": f"catch_{j}", "clip": clip, "catch": True, "rating": -2 if rng.random() > 0.05 else 0})
        subs.append({"pid": f"sim{i}", "group": g, "demo": {"age": "1", "train": str(rng.integers(5)),
                     "listen": str(rng.integers(4)), "hearing": "0"}, "A": A, "B": B})
    return subs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", default=str(HERE / "responses"))
    ap.add_argument("--simulate", type=int, default=0)
    ap.add_argument("--power_reps", type=int, default=0)
    a = ap.parse_args()
    key = json.load(open(HERE / "key.json"))
    man = json.loads((HERE / "site/manifest.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))
    if a.simulate:
        # plausible effects: quality real > cfg ~ lookahead > section, figaro; B: cfg most audible
        ea = {"real": 10, "lookahead": 0, "cfg_w2": -2, "section": -5, "figaro": -3}
        eb = {"lookahead": 0.5, "cfg_w2": 1.0, "section": 0.4, "figaro": 0.7}
        if a.power_reps:
            hits = []
            for r in range(a.power_reps):
                ex, A, B, _ = tidy(simulate(a.simulate, key, man, ea, eb, seed=r), key)
                res = analyse(A, B, verbose=False)
                hits.append(res.set_index("test").p_holm[["A3", "B1", "B2"]] < 0.05)
            print(f"power with {a.simulate} listeners (assumed effects):")
            print(pd.DataFrame(hits).mean().to_string())
            return
        subs = simulate(a.simulate, key, man, ea, eb)
    else:
        subs = load(a.responses)
    ex, A, B, L = tidy(subs, key)
    print(f"submissions {len(ex)}, kept {len(L)}; exclusions: {ex.excluded.value_counts().to_dict()}")
    print("\nTask A means:\n", A.groupby("cond")[["q1", "q2"]].mean().round(1).to_string())
    print("\nTask B mean score (rating in planned direction, -2..2):\n", B.groupby("cond").score.mean().round(2).to_string())
    ci_a, ci_b = boot_ci(A, "q1"), boot_ci(B, "score")
    res = [analyse(A, B, "main")]
    hp = L.pid[L.listen.astype(str).isin(["0", "1"])]
    if 0 < len(hp) < len(L):
        res.append(analyse(A[A.pid.isin(hp)], B[B.pid.isin(hp)], "headphones_only"))
    nh = L.pid[L.hearing.astype(str) != "1"]
    if 0 < len(nh) < len(L):
        res.append(analyse(A[A.pid.isin(nh)], B[B.pid.isin(nh)], "no_hearing_problem"))
    if a.simulate:
        return
    TAB.mkdir(parents=True, exist_ok=True)
    ex.to_csv(TAB / "listening_exclusions.csv", index=False)
    pd.DataFrame([{"cond": c, "q1": A[A.cond == c].q1.mean(), "q1_lo": ci_a[c][0], "q1_hi": ci_a[c][1],
                   "q2": A[A.cond == c].q2.mean()} for c in ci_a]).to_csv(TAB / "listening_taskA.csv", index=False)
    pd.DataFrame([{"cond": c, "score": B[B.cond == c].score.mean(), "lo": ci_b[c][0], "hi": ci_b[c][1]}
                  for c in ci_b]).to_csv(TAB / "listening_taskB.csv", index=False)
    pd.concat(res).to_csv(TAB / "listening_tests.csv", index=False)


if __name__ == "__main__":
    main()
