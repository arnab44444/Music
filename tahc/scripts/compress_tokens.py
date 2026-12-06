"""Replace uncompressed token files with verified-identical compressed copies (frees disk space).

For each data/dataset/tok_*.npz, the compressed copy staged for Kaggle is loaded and every array
is compared with the original; the original is replaced only if all arrays are identical.
"""
import os
import shutil
from pathlib import Path

import numpy as np

D = Path("E:/music/data/dataset")
S = Path("E:/music/kaggle_stage/tahc-data/dataset")

for f in sorted(D.glob("tok_*.npz")):
    c = S / f.name
    if not c.exists() or f.stat().st_size < 2 * c.stat().st_size:
        print("skip", f.name)
        continue
    a, b = np.load(f), np.load(c)
    same = set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
    a.close(); b.close()
    if not same:
        print("MISMATCH, kept original:", f.name)
        continue
    tmp = D / (f.name + ".tmp")
    shutil.copyfile(c, tmp)
    os.replace(tmp, f)
    print("replaced", f.name, round(c.stat().st_size / 1e6, 1), "MB")
