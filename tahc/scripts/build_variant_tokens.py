"""Write token files for additional conditioning variants from the frozen pieces_{split}.pkl
(same pieces, sections, bins and encoder as scripts/build_dataset.py; the raw pieces.pkl is not
needed). Adds a section table (secs, sec_off) used by the full-plan variant.

--check VARIANT re-encodes an existing variant and asserts it matches the stored file exactly.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tahc.plan import bar_plan  # noqa: E402
from tahc.tokenizer import VOCAB, control_block, encode_music, tempo_token  # noqa: E402


def encode_split(pieces, v):
    ids_l, inst_l, offs, barpos_l, bar_off, ttok, sh_ids, sh_inst = [], [], [0], [], [0], [], [], []
    secs_l, sec_off = [], [0]
    for p in pieces:
        plan = bar_plan(p["sections"], p["n_bars"])
        ids, msk, bars = encode_music(p["notes"], p["n_bars"], v, plan)
        ids_l.append(ids); inst_l.append(msk)
        offs.append(offs[-1] + len(ids))
        bp = np.flatnonzero(ids == VOCAB.BAR).astype(np.int32)
        assert len(bp) == p["n_bars"]
        barpos_l.append(bp); bar_off.append(bar_off[-1] + len(bp))
        ttok.append(tempo_token(p["tempo"]))
        g = p["global"]
        i, m = control_block("G", g["inst"], g["den"], g["poly"], g["reg"])
        sh_ids.append(i); sh_inst.append(m)
        secs_l.append(plan["secs"]); sec_off.append(sec_off[-1] + len(plan["secs"]))
    return dict(ids=np.concatenate(ids_l), inst=np.concatenate(inst_l), offsets=np.array(offs, np.int64),
                bar_pos=np.concatenate(barpos_l), bar_off=np.array(bar_off, np.int64),
                tempo_tok=np.array(ttok, np.int32), static_hdr_ids=np.array(sh_ids, np.int32),
                static_hdr_inst=np.array(sh_inst, np.int32), secs=np.concatenate(secs_l),
                sec_off=np.array(sec_off, np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="E:/music/data/dataset")
    ap.add_argument("--variants", default="gated,fullplan")
    ap.add_argument("--splits", default="train,valid,test")
    ap.add_argument("--check", default="", help="re-encode this existing variant and compare")
    ap.add_argument("--out", default="", help="directory for new token files (default: --data)")
    a = ap.parse_args()
    d = Path(a.data)
    out = Path(a.out) if a.out else d
    out.mkdir(parents=True, exist_ok=True)
    for split in a.splits.split(","):
        pieces = pickle.load(open(d / f"pieces_{split}.pkl", "rb"))
        if a.check:
            new = encode_split(pieces, a.check)
            old = np.load(d / f"tok_{a.check}_{split}.npz")
            for k in old.files:
                assert np.array_equal(old[k], new[k].astype(old[k].dtype)), f"{split}/{k} differs"
            print(f"check {a.check}/{split}: identical ({len(new['ids'])} tokens)", flush=True)
            continue
        for v in a.variants.split(","):
            z = encode_split(pieces, v)
            z["ids"] = z["ids"].astype(np.int16)
            np.savez_compressed(out / f"tok_{v}_{split}.npz", **z)
            print(f"{v}/{split}: {len(z['ids'])} tokens, {len(z['offsets']) - 1} pieces", flush=True)


if __name__ == "__main__":
    main()
