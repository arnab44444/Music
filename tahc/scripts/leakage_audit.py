"""Cross-split leakage audit: title overlap and exact-content fingerprints of the opening.

Fingerprint = hash of the pitched (onset, pitch mod 12 transposition-normalised to the first
note) multiset of the first 8 bars; catches the same arrangement filed under a different
artist string (incl. transposed copies). Reports rates; excluding flagged test cases from
the frozen generation set is done here if requested.
"""
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

D = Path("E:/music/data/dataset")


def norm_title(t):
    t = re.sub(r"\(.*?\)|\[.*?\]", "", str(t).lower())
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def fp(notes):
    x = notes[(notes[:, 0] < 8 * 16) & (notes[:, 3] != 16)]
    if len(x) < 8:
        return None
    rel = np.stack([x[:, 0], (x[:, 2] - x[0, 2]) % 12], 1)
    rel = rel[np.lexsort((rel[:, 1], rel[:, 0]))]
    return hashlib.sha1(rel.astype(np.int32).tobytes()).hexdigest()


def main():
    sp = {s: pickle.load(open(D / f"pieces_{s}.pkl", "rb")) for s in ["train", "valid", "test"]}
    titles = {s: {norm_title(p["title"]) for p in v if norm_title(p["title"])} for s, v in sp.items()}
    fps = {s: {fp(p["notes"]) for p in v} - {None} for s, v in sp.items()}
    res = {}
    for s in ["valid", "test"]:
        n = len(sp[s])
        res[f"{s}_title_in_train"] = sum(norm_title(p["title"]) in titles["train"] for p in sp[s]) / n
        res[f"{s}_fp_in_train"] = sum(fp(p["notes"]) in fps["train"] for p in sp[s]) / n
    cases = pickle.load(open(D / "cases.pkl", "rb"))
    test_by_md5 = {p["md5"]: p for p in sp["test"]}
    flags = []
    for i, c in enumerate(cases["real"]):
        p = test_by_md5[c["md5"]]
        flags.append({"case": i, "title_in_train": norm_title(p["title"]) in titles["train"],
                      "fp_in_train": fp(p["notes"]) in fps["train"]})
    res["cases_title_in_train"] = float(np.mean([f["title_in_train"] for f in flags]))
    res["cases_fp_in_train"] = float(np.mean([f["fp_in_train"] for f in flags]))
    res["cases_fp_in_train_ids"] = [f["case"] for f in flags if f["fp_in_train"]]
    json.dump({"summary": res, "case_flags": flags}, open(D / "leakage_audit.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
