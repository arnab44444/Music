"""Generate for all frozen cases with one checkpoint and compute metrics.

Writes outputs/eval/<run>/{pieces.csv, transitions.csv, gen.pkl} and a few MIDI samples.
Use --real_reference to evaluate the real test excerpts themselves (no model).
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tahc.features import bar_features  # noqa: E402
from tahc.generate import PlanCase, generate  # noqa: E402
from tahc.metrics import bin_centres, evaluate_piece  # noqa: E402
from tahc.midi_io import piece_to_midi  # noqa: E402
from tahc.model import ModelConfig, build_model  # noqa: E402
from tahc.plan import Binning  # noqa: E402
from tahc.tokenizer import decode  # noqa: E402


def get_centres(data, binning):
    path = Path(data) / "bin_centres.json"
    if path.exists():
        return json.load(open(path))
    train = pickle.load(open(Path(data) / "pieces_train.pkl", "rb"))
    feats = [bar_features(p["notes"], p["n_bars"]) for p in train]
    c = bin_centres(binning, feats)
    json.dump(c, open(path, "w"), indent=2)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="")
    ap.add_argument("--runs_dir", default="E:/music/tahc/outputs/runs")
    ap.add_argument("--data", default="E:/music/data/dataset")
    ap.add_argument("--out", default="E:/music/tahc/outputs/eval")
    ap.add_argument("--real_reference", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--gen_seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--sets", default="real,swap,contrast")
    ap.add_argument("--n_midi", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N cases per set")
    ap.add_argument("--cases", default="cases.pkl", help="case file in --data (e.g. cases_h64.pkl)")
    ap.add_argument("--counterfactual_next", action="store_true",
                    help="lookahead models: replace next-section controls by the current ones")
    ap.add_argument("--cfg_w", type=float, default=0.0,
                    help="classifier-free guidance weight (0 = off; only for --cond_drop models)")
    a = ap.parse_args()
    binning = Binning.load(f"{a.data}/bins.json")
    centres = get_centres(a.data, binning)
    cases = pickle.load(open(f"{a.data}/{a.cases}", "rb"))
    if a.limit:
        cases = {k: v[:a.limit] for k, v in cases.items()}
    name = "real_reference" if a.real_reference else a.run + ("" if a.gen_seed == 0 else f"_g{a.gen_seed}")
    if a.temperature != 1.0 or a.top_p != 0.95:
        name += f"_T{a.temperature}_p{a.top_p}"
    if a.counterfactual_next:
        name += "_cfnext"
    if a.cfg_w:
        name += f"_w{a.cfg_w:g}"
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    rows, trans = [], []

    if a.real_reference:
        for i, c in enumerate(cases["real"]):
            r, tr = evaluate_piece(c["notes"], c["n_bars"], c["sections"], binning, centres)
            rows.append({"set": "real", "case": i, **r})
            trans += [{"set": "real", "case": i, **t} for t in tr]
    else:
        ck = torch.load(Path(a.runs_dir) / a.run / a.ckpt, map_location="cuda", weights_only=False)
        model = build_model(ModelConfig(**ck["cfg"])).cuda()
        model.load_state_dict(ck["model"])
        variant = json.load(open(Path(a.runs_dir) / a.run / "config.json"))["args"]["variant"]
        gen_store = {}
        for set_name in a.sets.split(","):
            cs = cases[set_name]
            t0 = time.time()
            for s in range(0, len(cs), a.batch):
                chunk = cs[s:s + a.batch]
                pcs = [PlanCase(c["sections"], c["global"], c["n_bars"], c["tempo"]) for c in chunk]
                if a.counterfactual_next:
                    for pc in pcs:  # metrics are still computed against the true plan
                        pc.plan["next"] = {k: v.copy() for k, v in pc.plan["cur"].items()}
                bodies, info = generate(model, variant, pcs, ctx=ck["cfg"]["max_len"], seed=a.gen_seed * 100003 + s,
                                        temperature=a.temperature, top_p=a.top_p,
                                        cfg_w=a.cfg_w if a.cfg_w else None)
                for j, (c, body, inf) in enumerate(zip(chunk, bodies, info)):
                    i = s + j
                    notes, nb, st = decode(body)
                    r, tr = evaluate_piece(notes, c["n_bars"], c["sections"], binning, centres)
                    rows.append({"set": set_name, "case": i, "gen_bars": nb, "n_tokens": len(body), **st, **inf, **r})
                    trans += [{"set": set_name, "case": i, **t} for t in tr]
                    gen_store[(set_name, i)] = np.asarray(body, np.int16)
                    if i < a.n_midi:
                        piece_to_midi(notes, c["tempo"], out / f"{set_name}_{i}.mid")
            print(f"{name} {set_name}: {len(cs)} cases in {time.time() - t0:.0f}s", flush=True)
        pickle.dump(gen_store, open(out / "gen.pkl", "wb"))
    pd.DataFrame(rows).to_csv(out / "pieces.csv", index=False)
    pd.DataFrame(trans).to_csv(out / "transitions.csv", index=False)
    print(pd.DataFrame(rows).groupby("set").mean(numeric_only=True).T.round(3).to_string())


if __name__ == "__main__":
    main()
