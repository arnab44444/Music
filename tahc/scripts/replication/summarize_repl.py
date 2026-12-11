"""Summarise replication results.json files (generated vs human note density / polyphony, DAR)."""
import glob
import json
import sys

import numpy as np


def f(rows, k):
    return float(np.nanmean([x[k] for x in rows])) if rows else float("nan")


for path in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "outputs/replication/*/outputs/*/results.json")):
    r = json.load(open(path))
    g, h = r["generated"], r["human"]
    params = [x for x in r["log"] if any(k.startswith("params") for k in x)]
    last = [x for x in r["log"] if x.get("stage") == 2][-1]
    print(f"== {r['arch']} seed {r['seed']} ({r['device']}) {params} final val_ce {last['val_ce']:.3f}")
    print(f"   GENERATED nps {f(g, 'nps'):.2f}  poly {f(g, 'poly'):.1f}%  DAR {f(g, 'dar'):.3f}  n={len(g)}")
    print(f"   HUMAN     nps {f(h, 'nps'):.2f}  poly {f(h, 'poly'):.1f}%  n={len(h)}")
    for d in ["LOW", "MID", "HIGH"]:
        s = [x for x in g if x["density"] == d]
        print(f"   target {d:4s} nps {f(s, 'nps'):.2f}  DAR {f(s, 'dar'):.2f}")
    q = np.nanpercentile([x["nps"] for x in g], [5, 50, 95])
    print("   generated nps 5/50/95 pct:", np.round(q, 1))
