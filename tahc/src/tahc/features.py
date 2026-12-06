"""Bar-level musical attributes, computed identically for data and generated output.

Per bar b:
  density[b]  : number of note onsets in the bar (all families incl. drums)
  poly[b]     : mean number of simultaneously sounding pitched notes over the 16th-note
                steps of the bar at which at least one pitched note sounds (NaN if none)
  register[b] : mean MIDI pitch of pitched-note onsets in the bar (NaN if none)
  inst[b, f]  : True if family f has at least one onset in the bar
"""
from __future__ import annotations

import numpy as np

from .midi_io import DRUM_FAM, N_FAM, STEPS_PER_BAR


def bar_features(notes: np.ndarray, n_bars: int) -> dict:
    n_steps = n_bars * STEPS_PER_BAR
    density = np.zeros(n_bars, dtype=np.float64)
    inst = np.zeros((n_bars, N_FAM), dtype=bool)
    register = np.full(n_bars, np.nan)
    poly = np.full(n_bars, np.nan)
    if len(notes) == 0:
        return {"density": density, "poly": poly, "register": register, "inst": inst}
    notes = notes[notes[:, 0] < n_steps]
    bar = notes[:, 0] // STEPS_PER_BAR
    density[:] = np.bincount(bar, minlength=n_bars)[:n_bars]
    inst[bar, notes[:, 3]] = True
    pitched = notes[:, 3] != DRUM_FAM
    if pitched.any():
        pb = bar[pitched]
        psum = np.bincount(pb, weights=notes[pitched, 2], minlength=n_bars)[:n_bars]
        pcnt = np.bincount(pb, minlength=n_bars)[:n_bars]
        with np.errstate(invalid="ignore", divide="ignore"):
            register = np.where(pcnt > 0, psum / np.maximum(pcnt, 1), np.nan)
        # sounding-note counts per step via a difference array
        diff = np.zeros(n_steps + 1, dtype=np.int64)
        on = notes[pitched, 0]
        off = np.minimum(on + notes[pitched, 1], n_steps)
        np.add.at(diff, on, 1)
        np.add.at(diff, off, -1)
        sounding = np.cumsum(diff[:-1]).reshape(n_bars, STEPS_PER_BAR)
        active = sounding > 0
        n_active = active.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            poly = np.where(n_active > 0, (sounding * active).sum(1) / np.maximum(n_active, 1), np.nan)
    return {"density": density, "poly": poly, "register": register, "inst": inst}
