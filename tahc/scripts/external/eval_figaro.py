"""External baseline (FIGARO), step 3 of 3 (main environment): score FIGARO's samples with the
same metric code as our models (tahc.metrics.evaluate_piece, same plans, same bins/centres).

MIDI -> canonical notes exactly as our loader does (symusic resample to 16ths, family =
program // 8, drums = 16, normalize_notes) but WITHOUT trimming leading empty bars, so bar b of
the sample is aligned with bar b of the plan; notes after the last planned bar are dropped.
Also marks whether the source piece was in FIGARO's own training split (leakage: FIGARO was
trained on LMD-full, which contains most of our test pieces).
Output: outputs/eval_figaro/<case-file stem>/{pieces.csv, transitions.csv}
"""
import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import symusic

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tahc.metrics import evaluate_piece  # noqa: E402
from tahc.midi_io import DRUM_FAM, STEPS_PER_BAR, normalize_notes  # noqa: E402
from tahc.plan import Binning  # noqa: E402


def midi_to_notes(path, n_bars):
    score = symusic.Score(str(path)).resample(4, min_dur=1)
    parts = []
    for tr in score.tracks:
        arr = tr.notes.numpy()
        if len(arr["time"]) == 0:
            continue
        fam = DRUM_FAM if tr.is_drum else int(tr.program) // 8
        parts.append(np.stack([arr["time"].astype(np.int64), arr["duration"].astype(np.int64),
                               arr["pitch"].astype(np.int64), np.full(len(arr["time"]), fam, np.int64)], 1))
    if not parts:
        return np.zeros((0, 4), np.int64), 0
    notes, _ = normalize_notes(np.concatenate(parts, 0))
    gen_bars = int(notes[:, 0].max()) // STEPS_PER_BAR + 1 if len(notes) else 0
    return notes[notes[:, 0] < n_bars * STEPS_PER_BAR], gen_bars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="E:/music/data/dataset")
    ap.add_argument("--cases", default="cases.pkl")
    ap.add_argument("--work", default="E:/music/external/figaro_work")
    ap.add_argument("--splits", default="E:/music/external/figaro/splits")
    ap.add_argument("--out", default="E:/music/tahc/outputs/eval_figaro")
    a = ap.parse_args()
    binning = Binning.load(f"{a.data}/bins.json")
    centres = json.load(open(f"{a.data}/bin_centres.json"))
    cases = pickle.load(open(f"{a.data}/{a.cases}", "rb"))
    stem = Path(a.cases).stem
    work = Path(a.work) / stem
    stats = json.load(open(work / "gen_stats.json"))
    seen = {s: {re.search(r"([0-9a-f]{32})", l).group(1) for l in open(f"{a.splits}/{s}.txt") if re.search(r"[0-9a-f]{32}", l)}
            for s in ["train", "val", "test"]}
    rows, trans = [], []
    for set_name in ["real", "swap", "contrast"]:
        for i, c in enumerate(cases[set_name]):
            gid = f"{set_name}_{i:03d}"
            if gid not in stats:
                continue
            st = stats[gid]
            path = work / "gen" / f"{gid}.mid"
            notes, gen_bars = midi_to_notes(path, c["n_bars"]) if st["midi_ok"] and path.exists() else (np.zeros((0, 4), np.int64), 0)
            r, tr = evaluate_piece(notes, c["n_bars"], c["sections"], binning, centres)
            split = next((s for s in seen if c["md5"] in seen[s]), "none")
            rows.append({"set": set_name, "case": i, "gen_bars": gen_bars, "eos_suppressed": st["eos_suppressed"],
                         "n_tokens": st["n_tokens"], "midi_ok": st["midi_ok"], "figaro_split": split,
                         "figaro_train": split == "train", **r})
            trans += [{"set": set_name, "case": i, **t} for t in tr]
    out = Path(a.out) / stem
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "pieces.csv", index=False)
    pd.DataFrame(trans).to_csv(out / "transitions.csv", index=False)
    print(df.groupby("set")[["den_acc1", "poly_acc1", "reg_acc1", "inst_f1", "inst_forbidden", "eos_suppressed",
                             "gen_bars", "figaro_train"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
