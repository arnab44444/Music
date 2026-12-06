"""MIDI loading and canonical normalisation.

Canonical piece representation (used everywhere downstream, including evaluation of
generated music, so that targets and outputs are measured by the same code):

    notes : int32 array (N, 4) with columns [onset, dur, pitch, fam]
            onset/dur in 16th-note steps (4 steps per quarter, 16 per 4/4 bar)
            fam in 0..15 = General MIDI program // 8, 16 = drums
    n_bars: number of 4/4 bars (bar b covers steps [16 b, 16 b + 16))
    tempo : representative tempo in quarter notes per minute (time-weighted median)

Only pieces whose time signatures are all 4/4 are accepted (missing time signature =
MIDI default 4/4). Velocity is discarded by design (see docs/design.md).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import symusic

STEPS_PER_BAR = 16
N_FAM = 17  # 16 pitched GM families + drums
DRUM_FAM = 16
PITCH_MIN, PITCH_MAX = 21, 108
DRUM_MIN, DRUM_MAX = 35, 81
MAX_DUR = 64  # steps (4 bars)
MAX_PITCHED_FAMILIES = 6


class Reject(Exception):
    """Raised when a file fails a documented filter; message is the reason code."""


@dataclass
class Piece:
    notes: np.ndarray
    n_bars: int
    tempo: float
    info: dict = field(default_factory=dict)

    def content_hash(self) -> str:
        return hashlib.sha1(self.notes.tobytes() + str(self.n_bars).encode()).hexdigest()


def _weighted_tempo(score) -> float:
    tempos = [(int(t.time), float(t.qpm)) for t in score.tempos]
    if not tempos:
        return 120.0
    tempos.sort()
    end = max(int(score.end()), tempos[-1][0] + 1)
    times = [t for t, _ in tempos] + [end]
    weights = np.diff(np.array(times, dtype=np.int64)).clip(min=0)
    qpms = np.array([q for _, q in tempos])
    if weights.sum() == 0:
        return float(qpms[0])
    order = np.argsort(qpms)
    cw = np.cumsum(weights[order])
    return float(qpms[order][np.searchsorted(cw, cw[-1] / 2.0)])


def normalize_notes(notes: np.ndarray, max_families: int = MAX_PITCHED_FAMILIES):
    """Canonical cleaning shared by real data and model output.

    - clip durations to [1, MAX_DUR]; drums get duration 1
    - drop out-of-range pitches
    - deduplicate identical (onset, pitch, fam) keeping the longest duration
    - keep at most `max_families` pitched families (by note count) + drums
    Returns (notes, dropped_fraction).
    """
    if notes.size == 0:
        return notes.reshape(0, 4).astype(np.int32), 0.0
    notes = notes.astype(np.int64)
    pitched = notes[:, 3] != DRUM_FAM
    ok = np.where(
        pitched,
        (notes[:, 2] >= PITCH_MIN) & (notes[:, 2] <= PITCH_MAX),
        (notes[:, 2] >= DRUM_MIN) & (notes[:, 2] <= DRUM_MAX),
    )
    ok &= notes[:, 0] >= 0
    notes = notes[ok]
    notes[:, 1] = np.clip(notes[:, 1], 1, MAX_DUR)
    notes[notes[:, 3] == DRUM_FAM, 1] = 1
    n_before = len(notes)
    # dedup: sort by key then duration descending, keep first of each key
    order = np.lexsort((-notes[:, 1], notes[:, 2], notes[:, 3], notes[:, 0]))
    notes = notes[order]
    if len(notes):
        key = notes[:, [0, 3, 2]]
        keep = np.ones(len(notes), dtype=bool)
        keep[1:] = np.any(key[1:] != key[:-1], axis=1)
        notes = notes[keep]
    dropped = 0
    fams, counts = np.unique(notes[notes[:, 3] != DRUM_FAM, 3], return_counts=True)
    if len(fams) > max_families:
        keep_f = set(fams[np.argsort(-counts, kind="stable")[:max_families]].tolist())
        mask = np.array([f == DRUM_FAM or f in keep_f for f in notes[:, 3]], dtype=bool)
        dropped = int((~mask).sum())
        notes = notes[mask]
    notes = sort_notes(notes)
    frac = dropped / max(n_before, 1)
    return notes.astype(np.int32), frac


def sort_notes(notes: np.ndarray) -> np.ndarray:
    """Canonical order: bar, family, onset, pitch (the tokenizer's order)."""
    if len(notes) == 0:
        return notes
    bar = notes[:, 0] // STEPS_PER_BAR
    order = np.lexsort((notes[:, 2], notes[:, 0], notes[:, 3], bar))
    return notes[order]


def load_piece(path: str, min_bars: int = 16, max_bars: int = 400, min_notes: int = 64,
               max_onsets_per_bar: int = 256) -> Piece:
    try:
        score = symusic.Score(str(path))
    except Exception as e:  # noqa: BLE001 - any parser failure is a reject
        raise Reject("parse_error") from e
    if score.ticks_per_quarter <= 0:
        raise Reject("bad_tpq")
    for ts in score.time_signatures:
        if (int(ts.numerator), int(ts.denominator)) != (4, 4):
            raise Reject("non_44")
    tempo = _weighted_tempo(score)
    score = score.resample(4, min_dur=1)
    parts = []
    n_tracks = 0
    for tr in score.tracks:
        arr = tr.notes.numpy()
        if len(arr["time"]) == 0:
            continue
        n_tracks += 1
        fam = DRUM_FAM if tr.is_drum else int(tr.program) // 8
        parts.append(np.stack([arr["time"].astype(np.int64), arr["duration"].astype(np.int64),
                               arr["pitch"].astype(np.int64),
                               np.full(len(arr["time"]), fam, dtype=np.int64)], axis=1))
    if not parts:
        raise Reject("no_notes")
    notes, dropped = normalize_notes(np.concatenate(parts, axis=0))
    if len(notes) < min_notes:
        raise Reject("too_few_notes")
    # trim leading empty bars (shift by whole bars to keep metrical alignment)
    first_bar = int(notes[:, 0].min()) // STEPS_PER_BAR
    notes[:, 0] -= first_bar * STEPS_PER_BAR
    n_bars = int(notes[:, 0].max()) // STEPS_PER_BAR + 1
    if n_bars < min_bars:
        raise Reject("too_short")
    if n_bars > max_bars:
        raise Reject("too_long")
    onsets_per_bar = np.bincount(notes[:, 0] // STEPS_PER_BAR, minlength=n_bars)
    if onsets_per_bar.max() > max_onsets_per_bar:
        raise Reject("dense_outlier")
    if (onsets_per_bar > 0).mean() < 0.5:
        raise Reject("mostly_empty")
    info = {"n_tracks": n_tracks, "dropped_family_frac": dropped,
            "n_tempo_events": len(score.tempos)}
    return Piece(notes=notes, n_bars=n_bars, tempo=tempo, info=info)


def piece_to_midi(notes: np.ndarray, tempo: float, path: str, velocity: int = 80) -> None:
    """Write canonical notes to a MIDI file (family f -> GM program 8 f; 16 -> drums)."""
    score = symusic.Score.from_tpq(4)
    score.tempos.append(symusic.Tempo(0, float(tempo)))
    score.time_signatures.append(symusic.TimeSignature(0, 4, 4))
    for fam in sorted(set(notes[:, 3].tolist())):
        sel = notes[notes[:, 3] == fam]
        is_drum = fam == DRUM_FAM
        tr = symusic.Track(f"fam{fam}", 0 if is_drum else fam * 8, is_drum)
        for on, du, p, _ in sel.tolist():
            tr.notes.append(symusic.Note(int(on), int(du), int(p), velocity))
        score.tracks.append(tr)
    score.dump_midi(str(path))
