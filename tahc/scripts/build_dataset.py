"""Stage 2: artist-disjoint split, bin fitting (train only), segmentation, plans, tokenization.

Outputs (data/dataset):
  meta.json                 split sizes, segmentation penalty, bins, token stats
  bins.json                 Binning (fitted on training bars only)
  pieces_{split}.pkl        per piece: md5, artist, notes, n_bars, tempo, sections (controls), global
  tok_{variant}_{split}.npz ids (int16), inst (int32), offsets, bar_pos (flat), bar_off, tempo_tok,
                            static header (for C0)
"""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tahc.features import bar_features  # noqa: E402
from tahc.plan import Binning, bar_plan, global_controls, section_controls, segment  # noqa: E402
from tahc.tokenizer import VARIANTS, VOCAB, control_block, encode_music, tempo_token  # noqa: E402


def split_of(artist: str, md5: str) -> str:
    key = artist.strip().lower() or f"md5:{md5}"
    h = int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % 100
    return "train" if h < 80 else ("valid" if h < 90 else "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="E:/music/data/processed/pieces.pkl")
    ap.add_argument("--out", default="E:/music/data/dataset")
    ap.add_argument("--target_section_bars", type=float, default=8.0)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--skip_pickles", action="store_true", help="only (re)write token files")
    a = ap.parse_args()
    variants = a.variants.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pieces = pickle.load(open(a.src, "rb"))
    for p in pieces:
        p["split"] = split_of(p["artist"], p["md5"])
        p["feat"] = bar_features(p["notes"], p["n_bars"])
    train = [p for p in pieces if p["split"] == "train"]

    # 1) calibrate segmentation penalty on a training subsample (median section length)
    rng = np.random.default_rng(0)
    sub = [train[i] for i in rng.choice(len(train), size=min(2000, len(train)), replace=False)]
    calib = {}
    for pen in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]:
        lens = [e - s for p in sub for s, e in segment(p["feat"], p["n_bars"], penalty=pen)]
        calib[pen] = float(np.median(lens))
    print("penalty -> median section length:", calib)
    penalty = min(calib, key=lambda k: (abs(calib[k] - a.target_section_bars), k))
    print("chosen penalty", penalty)

    # 2) bins from training bars only
    binning = Binning.fit(np.concatenate([p["feat"]["density"] for p in train]),
                          np.concatenate([p["feat"]["poly"] for p in train]),
                          np.concatenate([p["feat"]["register"] for p in train]))
    if not a.skip_pickles:
        binning.save(out / "bins.json")
    print("bins:", binning.__dict__)

    # 3) remove valid/test pieces whose opening arrangement also occurs in train (cross-artist
    #    duplicates, see scripts/leakage_audit.py)
    from leakage_audit import fp  # noqa: E402
    train_fps = {fp(p["notes"]) for p in train} - {None}
    removed = {}
    for split in ["valid", "test"]:
        before = sum(p["split"] == split for p in pieces)
        for p in pieces:
            if p["split"] == split and fp(p["notes"]) in train_fps:
                p["split"] = f"{split}_leak_removed"
        removed[split] = before - sum(p["split"] == split for p in pieces)
    print("removed as cross-split duplicates:", removed)

    # 4) sections, plans, tokens
    stats = {"removed_cross_split_duplicates": removed}
    for split in ["train", "valid", "test"]:
        sp = [p for p in pieces if p["split"] == split]
        recs = []
        for p in sp:
            secs = segment(p["feat"], p["n_bars"], penalty=penalty)
            p["sections"] = section_controls(p["feat"], secs, binning)
            p["global"] = global_controls(p["feat"], binning)
            recs.append({k: p[k] for k in ["md5", "artist", "title", "msd_track", "notes", "n_bars",
                                            "tempo", "sections", "global"]})
        if not a.skip_pickles:
            pickle.dump(recs, open(out / f"pieces_{split}.pkl", "wb"), protocol=5)
        for v in variants:
            ids_l, inst_l, offs, barpos_l, bar_off, ttok, sh_ids, sh_inst = [], [], [0], [], [0], [], [], []
            for p in sp:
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
            np.savez(out / f"tok_{v}_{split}.npz", ids=np.concatenate(ids_l), inst=np.concatenate(inst_l),
                     offsets=np.array(offs, np.int64), bar_pos=np.concatenate(barpos_l),
                     bar_off=np.array(bar_off, np.int64), tempo_tok=np.array(ttok, np.int32),
                     static_hdr_ids=np.array(sh_ids, np.int32), static_hdr_inst=np.array(sh_inst, np.int32))
            stats[f"{v}_{split}_tokens"] = int(offs[-1])
        stats[f"{split}_pieces"] = len(sp)
        stats[f"{split}_artists"] = len({p["artist"].strip().lower() for p in sp})
        stats[f"{split}_bars"] = int(sum(p["n_bars"] for p in sp))
        stats[f"{split}_sections_median_len"] = float(np.median([s["end"] - s["start"] for p in sp for s in p["sections"]]))
        print(split, {k: v for k, v in stats.items() if split in k}, flush=True)
    # artist disjointness check
    arts = {s: {p["artist"].strip().lower() for p in pieces if p["split"] == s and p["artist"].strip()} for s in ["train", "valid", "test"]}
    assert not (arts["train"] & arts["test"]) and not (arts["train"] & arts["valid"]) and not (arts["valid"] & arts["test"])
    meta_path = out / "meta.json"
    if a.skip_pickles and meta_path.exists():
        meta = json.load(open(meta_path))
        meta["stats"].update({k: v for k, v in stats.items() if "_tokens" in k})
        json.dump(meta, open(meta_path, "w"), indent=2)
    else:
        json.dump({"penalty": penalty, "penalty_calibration": calib, "bins": binning.__dict__, "stats": stats,
                   "vocab_size": len(VOCAB)}, open(meta_path, "w"), indent=2)


if __name__ == "__main__":
    main()
