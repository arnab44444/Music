"""Cross-dataset (zero-shot) test cases from POP909 (Wang et al., ISMIR 2020; MIT licence).

POP909 is never used for training. Each song is processed with exactly the same pipeline as
LMD (load_piece: 4/4 filter, 16th grid, family mapping; bar features; segmentation with the
training-calibrated penalty; training-fitted bins). Songs whose opening fingerprint occurs in the
LMD training split are excluded. One 32-bar excerpt per song with >= 2 sections; plans are
derived from the excerpt, which also serves as the real-music reference.
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from leakage_audit import fp  # noqa: E402
from tahc.features import bar_features  # noqa: E402
from tahc.midi_io import Reject, load_piece  # noqa: E402
from tahc.plan import Binning, global_controls, section_controls, segment  # noqa: E402

D = Path("E:/music/data/dataset")
POP = Path("E:/music/data/pop909_raw/POP909-Dataset-master/POP909")
EXCERPT_BARS = 32


class P:  # minimal Piece-like record
    def __init__(self, notes, n_bars, tempo):
        self.notes, self.n_bars, self.tempo = notes, n_bars, tempo


def load_pop909(song_dir: Path):
    """POP909 MIDI time signatures are unreliable placeholders (1/4, 2/4), so the human-checked
    beat/downbeat annotation (beat_midi.txt: time, -, downbeat) defines the metrical grid. Songs
    whose downbeats are not consistently 4 beats apart are rejected (not 4/4). Note times are
    mapped to beat positions by interpolation and quantised to 16th notes; everything after this
    point (normalisation, filters, features, segmentation, bins) is identical to LMD."""
    import symusic
    from tahc.midi_io import DRUM_FAM, STEPS_PER_BAR, normalize_notes
    b = np.loadtxt(song_dir / "beat_midi.txt")
    times, down = b[:, 0], b[:, 2] > 0.5
    di = np.flatnonzero(down)
    # first run of >= EXCERPT_BARS consecutive 4-beat bars (songs contain occasional 2/3/6-beat bars)
    d = np.diff(di)
    start = None
    for k in range(0, len(d) - EXCERPT_BARS + 1):
        if np.all(d[k:k + EXCERPT_BARS] == 4):
            start = k
            break
    if start is None:
        raise Reject("no_44_run")
    di = di[start:]
    score = symusic.Score(str(song_dir / f"{song_dir.name}.mid")).to("second")
    parts = []
    beats = np.arange(len(times), dtype=float)
    period = np.median(np.diff(times))
    def to_beat(t):  # linear interpolation inside, linear extrapolation outside the annotation
        t = np.asarray(t, float)
        x = np.interp(t, times, beats)
        x = np.where(t < times[0], (t - times[0]) / period, x)
        return np.where(t > times[-1], beats[-1] + (t - times[-1]) / period, x)
    for tr in score.tracks:
        a = tr.notes.numpy()
        if len(a["time"]) == 0:
            continue
        on = to_beat(a["time"]) - di[0]          # beat 0 = first annotated downbeat
        off = to_beat(a["time"] + a["duration"]) - di[0]
        s_on = np.round(on * 4).astype(np.int64)
        s_du = np.maximum(1, np.round((off - on) * 4)).astype(np.int64)
        fam = DRUM_FAM if tr.is_drum else int(tr.program) // 8
        parts.append(np.stack([s_on, s_du, a["pitch"].astype(np.int64), np.full(len(s_on), fam)], 1))
    notes = np.concatenate(parts)
    notes = notes[(notes[:, 0] >= 0) & (notes[:, 0] < EXCERPT_BARS * STEPS_PER_BAR)]
    notes[:, 1] = np.minimum(notes[:, 1], EXCERPT_BARS * STEPS_PER_BAR - notes[:, 0])
    notes, _ = normalize_notes(notes)
    if len(notes) < 64:
        raise Reject("too_few_notes")
    return P(notes, EXCERPT_BARS, 60.0 / period)  # excerpt = the 32-bar 4/4 run


def main(n_max=256, bars=32, seed=2028):
    meta = json.load(open(D / "meta.json"))
    binning = Binning.load(D / "bins.json")
    train_fps = {fp(p["notes"]) for p in pickle.load(open(D / "pieces_train.pkl", "rb"))} - {None}
    files = sorted(POP.glob("*/[0-9][0-9][0-9].mid"))
    status, cands = Counter(), []
    for f in files:
        try:
            p = load_pop909(f.parent)
        except Reject as r:
            status[str(r)] += 1
            continue
        if fp(p.notes) in train_fps:
            status["in_lmd_train"] += 1
            continue
        if p.n_bars < bars:
            status["shorter_than_excerpt"] += 1
            continue
        notes = p.notes[p.notes[:, 0] < bars * 16]
        feat = bar_features(notes, bars)
        secs = section_controls(feat, segment(feat, bars, penalty=meta["penalty"]), binning)
        if len(secs) < 2 or feat["density"][:4].sum() == 0:
            status["fewer_than_2_sections"] += 1
            continue
        status["ok"] += 1
        cands.append({"md5": f"pop909_{f.stem}", "artist": f"pop909_{f.stem}", "notes": notes, "n_bars": bars,
                      "tempo": p.tempo, "sections": secs, "global": global_controls(feat, binning),
                      "families": sorted(set(notes[:, 3].tolist()))})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cands))[:n_max]
    real = [cands[i] for i in sorted(order)]
    pickle.dump({"real": real, "swap": [], "contrast": []}, open(D / "cases_pop909.pkl", "wb"))
    fams = Counter(f for c in real for f in c["families"])
    print("files", len(files), "status", dict(status))
    print("cases", len(real), "mean sections", round(float(np.mean([len(c["sections"]) for c in real])), 2),
          "families used", dict(fams))


if __name__ == "__main__":
    main()
