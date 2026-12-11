"""External baseline (FIGARO, von Ruette et al., ICLR 2023), step 1 of 3 (main environment).

For every case of a case file: write the real 32-bar excerpt as MIDI (FIGARO's description of it
supplies the attributes our plans do not control: chords, velocity, mean duration, time
signature) and the per-bar targets derived from OUR plan, mapped onto FIGARO's expert
description vocabulary:
  density  : plan density-bin centre (onsets/bar, all families incl. drums, the same quantity as
             FIGARO's note count) / 48 positions per 4/4 bar -> nearest of linspace(0, 12, 32)
  register : plan register-bin centre (MIDI pitch) -> nearest of linspace(0, 128, 32);
             NA -> keep the excerpt's own token. FIGARO's mean pitch includes drum notes, ours
             does not: an approximation, reported as such.
  instr.   : plan family set -> one GM program per family (8 f, the same mapping our own MIDI
             export uses), drums -> 'drum'.
Polyphony has no counterpart in FIGARO's description (not controlled).
Output: E:/music/external/figaro_work/<case-file stem>/{src/*.mid, targets.json}
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tahc.midi_io import N_FAM, piece_to_midi  # noqa: E402
from tahc.plan import N_REG, REG_NA, bar_plan, mask_to_set  # noqa: E402

FIG_DENSITY_BINS = np.linspace(0, 12, 32)
FIG_PITCH_BINS = np.linspace(0, 128, 32)
POSITIONS_PER_BAR = 48  # FIGARO: 12 positions per quarter, 4/4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="E:/music/data/dataset")
    ap.add_argument("--cases", default="cases.pkl")
    ap.add_argument("--out", default="E:/music/external/figaro_work")
    a = ap.parse_args()
    centres = json.load(open(f"{a.data}/bin_centres.json"))
    cases = pickle.load(open(f"{a.data}/{a.cases}", "rb"))
    out = Path(a.out) / Path(a.cases).stem
    (out / "src").mkdir(parents=True, exist_ok=True)
    items = []
    for i, real in enumerate(cases["real"]):
        src = out / "src" / f"{i:03d}.mid"
        piece_to_midi(real["notes"], real["tempo"], str(src))
        for set_name in ["real", "swap", "contrast"]:
            c = cases[set_name][i]
            assert c["md5"] == real["md5"]
            plan = bar_plan(c["sections"], c["n_bars"])
            bars = []
            for b in range(c["n_bars"]):
                den = int(plan["cur"]["den"][b]); reg = int(plan["cur"]["reg"][b])
                d_idx = int(np.argmin(np.abs(FIG_DENSITY_BINS - centres["den"][den] / POSITIONS_PER_BAR)))
                p_idx = None if reg == REG_NA else int(np.argmin(np.abs(FIG_PITCH_BINS - centres["reg"][reg])))
                fams = sorted(int(f) for f in mask_to_set(int(plan["cur"]["inst"][b])))
                bars.append({"density": d_idx, "pitch": p_idx, "fams": fams, "empty": den == 0})
            items.append({"id": f"{set_name}_{i:03d}", "set": set_name, "case": i, "src": str(src),
                          "md5": c["md5"], "n_bars": c["n_bars"], "bars": bars})
    json.dump(items, open(out / "targets.json", "w"))
    print(f"{len(items)} items, {len(cases['real'])} source excerpts -> {out}")


if __name__ == "__main__":
    main()
