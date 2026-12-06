"""Stage a private Kaggle dataset: code + compressed token files + evaluation assets."""
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("E:/music/data/dataset")
OUT = Path("E:/music/kaggle_stage/tahc-data")


def main():
    variants = sys.argv[1].split(",") if len(sys.argv) > 1 else ["static", "section", "lookahead"]
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "dataset").mkdir(parents=True)
    for v in variants:
        for s in ["train", "valid", "test"]:
            z = np.load(DATA / f"tok_{v}_{s}.npz")
            np.savez_compressed(OUT / "dataset" / f"tok_{v}_{s}.npz", **{k: z[k] for k in z.files})
            print(v, s, flush=True)
    for f in ["pieces_test.pkl", "cases.pkl", "bins.json", "bin_centres.json", "meta.json",
              "bar_targets_train.npz", "bar_targets_valid.npz", "bar_targets_test.npz"]:
        shutil.copy(DATA / f, OUT / "dataset" / f)
    # code archive: only src/ and scripts/
    import zipfile
    with zipfile.ZipFile(OUT / "code.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for sub in ["src", "scripts"]:
            for p in (ROOT / sub).rglob("*.py"):
                zf.write(p, p.relative_to(ROOT))
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(p.relative_to(OUT), round(p.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
