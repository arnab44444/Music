"""Faithful re-implementation of the base paper's data pipeline (Mishra & Suma, 2026), for RQ5.

Base paper (Sec. 3.1, 3.4, Table 1): seconds-based event tokens P_<pitch> D_<dur> W_<wait>
(0.05 s resolution in its examples), heuristic genre labels from GM programs, tempo classes
(<90, 90-120, >120 BPM) and note-density classes (<4, 4-8, >8 notes/s) prepended as
[GENRE][TEMPO][DENSITY]. We use: 128 pitch + 39 duration (0.05..1.95 s) + 39 wait (0.00..1.90 s)
tokens = 206, which matches the reported base vocabulary size. The paper's expansion
"206 -> 212" cannot hold 5 genre + 3 tempo + 3 density tokens (11); we add 11 tokens (217) and
report this discrepancy. Drum tracks are excluded from the event stream (pitched notes only);
the paper does not state how drums were handled.

Sources: LMD-matched files of our artist-disjoint split (train -> 11,000 random pieces;
test -> human baseline, 50 per genre where available). Output: data/replication/base_tokens.npz
"""
import pickle
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

RAW = Path("E:/music/data/raw/lmd_matched")
D = Path("E:/music/data/dataset")
OUT = Path("E:/music/data/replication")
GENRES = ["ELECTRONIC", "CLASSICAL", "JAZZ", "ROCK", "POP"]
DUR = np.round(np.arange(1, 40) * 0.05, 2)    # 0.05 .. 1.95
WAIT = np.round(np.arange(0, 39) * 0.05, 2)   # 0.00 .. 1.90
VOCAB = ([f"P_{p}" for p in range(128)] + [f"D_{d:.2f}" for d in DUR] + [f"W_{w:.2f}" for w in WAIT]
         + [f"GENRE_{g}" for g in GENRES] + [f"TEMPO_{t}" for t in ["SLOW", "MID", "FAST"]]
         + [f"DENSITY_{d}" for d in ["LOW", "MID", "HIGH"]])
STOI = {t: i for i, t in enumerate(VOCAB)}
BASE_VOCAB = 206


def genre_of(programs, has_drums):
    """Table 1 of the base paper, evaluated in its stated order (specific before general)."""
    rng = lambda a, b: any(a <= p <= b for p in programs)
    if rng(80, 103) and has_drums:
        return "ELECTRONIC"
    if rng(0, 7) and rng(40, 55) and not has_drums:
        return "CLASSICAL"
    if rng(56, 71) and rng(32, 39):
        return "JAZZ"
    if rng(24, 31) and rng(32, 39) and has_drums:
        return "ROCK"
    return "POP"


def tempo_class(bpm):
    return "SLOW" if bpm < 90 else ("MID" if bpm <= 120 else "FAST")


def density_class(nps):
    return "LOW" if nps < 4 else ("MID" if nps <= 8 else "HIGH")


def encode(path):
    import symusic
    try:
        s = symusic.Score(str(path))
    except Exception:
        return None
    tempos = [t.qpm for t in s.tempos] or [120.0]
    bpm = float(np.median(tempos))
    programs = sorted({int(t.program) for t in s.tracks if not t.is_drum and len(t.notes)})
    has_drums = any(t.is_drum and len(t.notes) for t in s.tracks)
    sec = s.to("second")
    on, du, pi = [], [], []
    for t in sec.tracks:
        if t.is_drum:
            continue
        a = t.notes.numpy()
        on.append(a["time"]); du.append(a["duration"]); pi.append(a["pitch"])
    if not on:
        return None
    on, du, pi = np.concatenate(on), np.concatenate(du), np.concatenate(pi).astype(int)
    if len(on) < 64:
        return None
    order = np.lexsort((pi, on))
    on, du, pi = on[order], du[order], pi[order]
    length = float((on + du).max() - on.min())
    if length < 10:
        return None
    nps = len(on) / length
    toks, prev = [], on[0]
    for o, d, p in zip(on, du, pi):
        w = o - prev
        while w > WAIT[-1] + 0.025:          # long rests: chain maximal waits
            toks.append(STOI[f"W_{WAIT[-1]:.2f}"]); w -= WAIT[-1]
        toks.append(STOI[f"W_{WAIT[int(np.argmin(np.abs(WAIT - w)))]:.2f}"])
        toks.append(STOI[f"P_{p}"])
        toks.append(STOI[f"D_{DUR[int(np.argmin(np.abs(DUR - d)))]:.2f}"])
        prev = o
    toks = toks[1:]  # drop the leading W of the first note
    return {"tokens": np.array(toks, np.int16), "genre": genre_of(programs, has_drums),
            "tempo": tempo_class(bpm), "density": density_class(nps), "bpm": bpm, "nps": nps,
            "seconds": length}


def path_of(md5, index):
    return index.get(md5)


def main(n_train=11000, seed=0):
    OUT.mkdir(parents=True, exist_ok=True)
    index = {}
    for p in RAW.rglob("*.mid"):
        index.setdefault(p.stem, p)
    rng = np.random.default_rng(seed)
    out = {}
    for split in ["train", "test"]:
        md5s = [r["md5"] for r in pickle.load(open(D / f"pieces_{split}.pkl", "rb"))]
        if split == "train":
            md5s = [md5s[i] for i in rng.permutation(len(md5s))[:int(n_train * 1.1)]]
        paths = [index[m] for m in md5s if m in index]
        with Pool(10) as pool:
            recs = [r for r in pool.map(encode, paths, chunksize=32) if r is not None]
        if split == "train":
            recs = recs[:n_train]
        out[split] = recs
        print(split, len(recs), "genres", dict(Counter(r["genre"] for r in recs)),
              "tempo", dict(Counter(r["tempo"] for r in recs)), "density", dict(Counter(r["density"] for r in recs)),
              "tokens", sum(len(r["tokens"]) for r in recs))
    pickle.dump({"vocab": VOCAB, "base_vocab": BASE_VOCAB, "train": out["train"], "test": out["test"]},
                open(OUT / "base_tokens.pkl", "wb"), protocol=5)


if __name__ == "__main__":
    main()
