"""Build frozen generation test cases from the artist-disjoint test split.

real     : 32-bar excerpts of test pieces (>= 2 sections); plan re-derived from the excerpt,
           the excerpt itself is the real-music reference.
swap     : same boundaries, but sections 2.. take controls from sections of other test
           pieces (unseen control combinations / larger contrasts; no real reference).
contrast : 4 sections of 8 bars, density alternating low/high (bins 2 and 6), instrument set
           and other controls of the original first section (stress test of abrupt changes).
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tahc.features import bar_features  # noqa: E402
from tahc.plan import Binning, global_controls, section_controls, segment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="E:/music/data/dataset")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="cases.pkl")
    ap.add_argument("--split", default="test", choices=["test", "valid"],
                    help="valid = cases for selecting inference settings (never the test split)")
    ap.add_argument("--exclude", default="",
                    help="comma list of case files in --data; pieces (md5) used there are not eligible")
    ap.add_argument("--penalty", type=float, default=None,
                    help="segmentation penalty override (sensitivity analysis); default = calibrated value")
    a = ap.parse_args()
    import json
    meta = json.load(open(f"{a.data}/meta.json"))
    if a.penalty is not None:
        meta["penalty"] = a.penalty
    binning = Binning.load(f"{a.data}/bins.json")
    test = pickle.load(open(f"{a.data}/pieces_{a.split}.pkl", "rb"))
    rng = np.random.default_rng(a.seed)
    used = set()
    for ex in filter(None, a.exclude.split(",")):
        for c in pickle.load(open(f"{a.data}/{ex}", "rb"))["real"]:
            used.add(c["md5"])
    if used:
        print(f"excluding {len(used)} pieces already used in {a.exclude}")
    cands = []
    for p in test:
        if p["md5"] in used:
            continue
        if p["n_bars"] < a.bars:
            continue
        notes = p["notes"][p["notes"][:, 0] < a.bars * 16]
        feat = bar_features(notes, a.bars)
        secs = section_controls(feat, segment(feat, a.bars, penalty=meta["penalty"]), binning)
        if len(secs) < 2 or feat["density"][:4].sum() == 0:
            continue
        cands.append({"md5": p["md5"], "artist": p["artist"], "notes": notes, "n_bars": a.bars, "tempo": p["tempo"],
                      "sections": secs, "global": global_controls(feat, binning)})
    print(f"eligible test excerpts: {len(cands)}")
    # at most one excerpt per artist to avoid over-weighting prolific artists
    order = rng.permutation(len(cands))
    seen, real = set(), []
    for i in order:
        c = cands[i]
        if c["artist"].strip().lower() in seen:
            continue
        seen.add(c["artist"].strip().lower())
        real.append(c)
        if len(real) == a.n:
            break
    print(f"real cases: {len(real)}")
    pool = [s for c in cands for s in c["sections"]]
    swap = []
    for c in real:
        secs = [dict(c["sections"][0])]
        for s in c["sections"][1:]:
            d = dict(pool[rng.integers(len(pool))])
            d["start"], d["end"] = s["start"], s["end"]
            secs.append(d)
        inst = 0
        for s in secs:
            inst |= s["inst"]
        glob = dict(c["global"]); glob["inst"] = inst
        swap.append({"md5": c["md5"], "n_bars": a.bars, "tempo": c["tempo"], "sections": secs, "global": glob})
    contrast = []
    for c in real:
        s0 = c["sections"][0]
        secs = []
        for k in range(a.bars // 8):
            d = dict(s0); d["start"], d["end"] = 8 * k, 8 * k + 8
            d["den"] = 2 if k % 2 == 0 else 6
            secs.append(d)
        glob = dict(c["global"]); glob["inst"] = s0["inst"]; glob["den"] = 4
        contrast.append({"md5": c["md5"], "n_bars": a.bars, "tempo": c["tempo"], "sections": secs, "global": glob})
    pickle.dump({"real": real, "swap": swap, "contrast": contrast}, open(f"{a.data}/{a.out}", "wb"))
    lens = [len(c["sections"]) for c in real]
    print(f"sections per real case: mean {np.mean(lens):.2f}, min {min(lens)}, max {max(lens)}")


if __name__ == "__main__":
    main()
