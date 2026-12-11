"""Select the listening-test stimuli (run with the main venv; writes stimuli.json).

Everything here is fixed by SEED before any listener data exists (see docs/research_design.md,
listening-study pre-registration). Only FIGARO-unseen pieces are used (42 from cases.pkl that are
not in FIGARO's train split + all 49 of cases_confirm.pkl's FIGARO-unseen pieces).

Task A (quality, MUSHRA-like): real set, 24 cases, 5 conditions per case:
    real (the original excerpt), lookahead, cfg_w2, section, figaro.
    Clip = 8 bars centred on the first planned section boundary.
Task B (control audibility): contrast set, 16 other cases, 4 conditions:
    lookahead, cfg_w2, section, figaro. Clip = 8 bars with the planned density change
    (bin 2 <-> bin 6) in the middle; direction (up: bars 4-12, down: bars 12-20) balanced.
Catch trials: 2 clips = 4 bars of a real excerpt followed by 4 bars of silence.
For our models one seed (0/1/2) is drawn per case and used for all three of our conditions.
"""
import json
import pickle
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "E:/music/tahc/src")
sys.path.insert(0, "E:/music/tahc/scripts/external")
from eval_figaro import midi_to_notes  # noqa: E402
from tahc.midi_io import piece_to_midi  # noqa: E402
from tahc.tokenizer import decode  # noqa: E402

SEED = 20261212
ROOT = Path("E:/music")
OUT = ROOT / "tahc/outputs"
FW = ROOT / "external/figaro_work"
DATA = ROOT / "data/dataset"
N_A, N_B = 24, 16
MIDI = Path(__file__).parent / "midi"
OURS = {"lookahead": ("transformer_lookahead", ""), "cfg_w2": ("transformer_lookaheadcfg", "_w2"),
        "section": ("transformer_section", "")}


def unseen_cases():
    rows = []
    for stem, ev in [("cases", "eval"), ("cases_confirm", "eval_confirm")]:
        f = pd.read_csv(OUT / f"eval_figaro/{stem}/pieces.csv")
        ids = sorted(set(f.loc[~f.figaro_train.astype(bool), "case"]))
        cases = pickle.load(open(DATA / f"{stem}.pkl", "rb"))
        for i in ids:
            rows.append({"stem": stem, "ev": ev, "case": int(i), "cases": cases})
    return rows


_GEN = {}


def canonical_notes(r, set_, cond, seed):
    """All conditions go through the same canonical form (16th grid, GM program 8*family,
    velocity 80, case tempo), so timbre/dynamics cannot reveal which system made a clip."""
    i = r["case"]
    c = r["cases"][set_][i]
    if cond == "real":
        return c["notes"], f"cases[{set_}][{i}].notes"
    if cond == "figaro":
        p = FW / r["stem"] / f"gen/{set_}_{i:03d}.mid"
        return midi_to_notes(p, c["n_bars"])[0], str(p)
    run, suf = OURS[cond]
    p = OUT / r["ev"] / f"{run}_s{seed}{suf}" / "gen.pkl"
    if p not in _GEN:
        _GEN[p] = pickle.load(open(p, "rb"))
    notes = decode(_GEN[p][(set_, i)].tolist())[0]
    return notes[notes[:, 0] < c["n_bars"] * 16], f"{p}[{set_},{i}]"


def main():
    MIDI.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    pool = unseen_cases()
    print("FIGARO-unseen cases:", len(pool))
    order = rng.permutation(len(pool))
    a_idx, b_idx = order[:N_A], order[N_A:N_A + N_B]
    clips, items_a, items_b = [], [], []

    def add(task, r, set_, cond, seed, b0, b1, **kw):
        cid = f"{task}_{r['stem']}_{r['case']:03d}_{cond}"
        notes, src = canonical_notes(r, set_, cond, seed)
        tempo = float(r["cases"][set_][r["case"]]["tempo"])
        mid = MIDI / f"{cid}.mid"
        piece_to_midi(np.asarray(notes), tempo, mid)
        clips.append({"id": cid, "task": task, "stem": r["stem"], "case": r["case"], "set": set_,
                      "cond": cond, "seed": seed, "source": src, "midi": str(mid), "bar0": int(b0),
                      "bar1": int(b1), "tempo": tempo, "n_notes_clip": int(((notes[:, 0] >= b0 * 16)
                                                                          & (notes[:, 0] < b1 * 16)).sum()), **kw})
        return cid

    for k in a_idx:
        r = pool[k]
        c = r["cases"]["real"][r["case"]]
        b = int(c["sections"][1]["start"])
        b0 = int(np.clip(b - 4, 0, c["n_bars"] - 8))
        seed = int(rng.integers(3))
        ids = [add("A", r, "real", cond, seed, b0, b0 + 8, boundary=b - b0)
               for cond in ["real", "lookahead", "cfg_w2", "section", "figaro"]]
        items_a.append({"item": f"A_{r['stem']}_{r['case']:03d}", "clips": ids})

    dirs = np.array(["up"] * (N_B // 2) + ["down"] * (N_B // 2))
    rng.shuffle(dirs)
    for k, d in zip(b_idx, dirs):
        r = pool[k]
        b0 = 4 if d == "up" else 12           # contrast plan: bars 0-8 bin 2, 8-16 bin 6, 16-24 bin 2
        seed = int(rng.integers(3))
        ids = {cond: add("B", r, "contrast", cond, seed, b0, b0 + 8, direction=str(d))
               for cond in ["lookahead", "cfg_w2", "section", "figaro"]}
        items_b.append({"item": f"B_{r['stem']}_{r['case']:03d}", "direction": str(d), "clips": ids})

    # catch trials: real excerpt (bars 0-4) + 4 bars silence; correct answer = "much sparser"
    for k in order[N_A + N_B:N_A + N_B + 2]:
        r = pool[k]
        add("C", r, "real", "real", 0, 0, 8, direction="down", silence_from=4)

    used = [pool[k]["stem"] + str(pool[k]["case"]) for k in order[:N_A + N_B + 2]]
    assert len(set(used)) == len(used)
    out = Path(__file__).parent / "stimuli.json"
    json.dump({"seed": SEED, "clips": clips, "task_a": items_a, "task_b": items_b,
               "catch": [c["id"] for c in clips if c["task"] == "C"]}, open(out, "w"), indent=1)
    print(f"{len(clips)} clips; task A {len(items_a)} items, task B {len(items_b)} items -> {out}")


if __name__ == "__main__":
    main()
