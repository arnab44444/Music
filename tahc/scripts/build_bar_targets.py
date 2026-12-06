"""Per-bar realised-attribute targets for the auxiliary transition loss (blueprint B4).

For every piece (same order as pieces_{split}.pkl and tok_*_{split}.npz) and bar b:
  den, poly, reg : realised bins of bar b (same binning as the plan; NA classes included)
  inst           : 17-bit mask of families with onsets in bar b
  weight         : 3.0 for bars within the transition window of a section boundary
                   (the last 2 bars before it and the first 2 bars after it), else 1.0
Written to bar_targets_{split}.npz with bar_off identical to the token files.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tahc.features import bar_features  # noqa: E402
from tahc.plan import Binning, inst_mask  # noqa: E402

D = Path("E:/music/data/dataset")
TRANSITION_WEIGHT = 3.0


def main():
    binning = Binning.load(D / "bins.json")
    for split in ["train", "valid", "test"]:
        pieces = pickle.load(open(D / f"pieces_{split}.pkl", "rb"))
        tok = np.load(D / f"tok_section_{split}.npz")
        den, poly, reg, inst, w, off = [], [], [], [], [], [0]
        for p in pieces:
            n = p["n_bars"]
            f = bar_features(p["notes"], n)
            den.append(binning.den(f["density"]).astype(np.int8))
            poly.append(binning.poly(f["poly"]).astype(np.int8))
            reg.append(binning.reg(f["register"]).astype(np.int8))
            inst.append(np.array([inst_mask(r) for r in f["inst"]], dtype=np.int32))
            wt = np.ones(n, dtype=np.float32)
            for s in p["sections"][1:]:
                b = s["start"]
                wt[max(0, b - 2):min(n, b + 2)] = TRANSITION_WEIGHT
            w.append(wt)
            off.append(off[-1] + n)
        off = np.array(off, dtype=np.int64)
        assert np.array_equal(off, tok["bar_off"]), f"bar alignment mismatch in {split}"
        np.savez_compressed(D / f"bar_targets_{split}.npz", den=np.concatenate(den), poly=np.concatenate(poly),
                            reg=np.concatenate(reg), inst=np.concatenate(inst), weight=np.concatenate(w), bar_off=off)
        print(split, "bars", off[-1], "transition-weighted fraction", round(float((np.concatenate(w) > 1).mean()), 3))


if __name__ == "__main__":
    main()
