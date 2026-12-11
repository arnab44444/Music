"""Section segmentation, attribute binning and per-bar control plans.

Sections are derived deterministically from the music (no human labels): candidate
boundaries lie on 4-bar phrase grid lines, and an optimal piecewise-constant
segmentation of block-level attribute vectors is found by dynamic programming with a
per-section penalty. The transforms used by the segmenter are fixed (log1p, /12), not
fitted to data, so segmentation cannot leak information across splits.

Section controls (the "plan") are summary statistics of the section's bars:
  inst  : families with onsets in >= 50 % of the section's bars
  den   : bin of the median bar onset count
  poly  : bin of the median bar polyphony (bars with pitched notes only; NA if none)
  reg   : bin of the median bar register (NA if no pitched onsets)
Bin edges are fitted on the training split only (see scripts/fit_bins.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .midi_io import N_FAM

BLOCK = 4
N_DEN = 8          # bin 0 = empty bar, bins 1..7 = quantile bins of non-empty bars
N_POLY = 6         # + NA
N_REG = 6          # + NA
POLY_NA = N_POLY
REG_NA = N_REG
BTC_MAX = 9        # bars-to-change tokens 1..8, 9 means ">= 9"


@dataclass
class Binning:
    den_edges: list   # 6 edges -> bins 1..7 for non-empty
    poly_edges: list  # 5 edges -> bins 0..5
    reg_edges: list   # 5 edges -> bins 0..5

    def den(self, x):
        x = np.asarray(x, dtype=float)
        b = 1 + np.searchsorted(np.asarray(self.den_edges), x, side="right")
        return np.where(x <= 0, 0, b).astype(np.int64)

    def poly(self, x):
        x = np.asarray(x, dtype=float)
        b = np.searchsorted(np.asarray(self.poly_edges), np.nan_to_num(x), side="right")
        return np.where(np.isnan(x), POLY_NA, b).astype(np.int64)

    def reg(self, x):
        x = np.asarray(x, dtype=float)
        b = np.searchsorted(np.asarray(self.reg_edges), np.nan_to_num(x), side="right")
        return np.where(np.isnan(x), REG_NA, b).astype(np.int64)

    # representative raw values of each bin (training medians), used by metrics
    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))

    @classmethod
    def fit(cls, density, poly, register):
        d = np.asarray(density, float)
        d = d[d > 0]
        p = np.asarray(poly, float)
        p = p[~np.isnan(p)]
        r = np.asarray(register, float)
        r = r[~np.isnan(r)]
        q = lambda a, k: [float(v) for v in np.quantile(a, np.arange(1, k) / k)]
        return cls(den_edges=q(d, 7), poly_edges=q(p, 6), reg_edges=q(r, 6))


def block_vectors(feat: dict, n_bars: int) -> np.ndarray:
    n_blocks = (n_bars + BLOCK - 1) // BLOCK
    reg = feat["register"].copy()
    fill = np.nanmean(reg) if np.isfinite(reg).any() else 60.0
    reg = np.where(np.isnan(reg), fill, reg)
    poly = np.nan_to_num(feat["poly"], nan=0.0)
    per_bar = np.concatenate([
        np.log1p(feat["density"])[:, None],
        poly[:, None],
        (reg / 12.0)[:, None],
        feat["inst"].astype(float),
    ], axis=1)
    out = np.zeros((n_blocks, per_bar.shape[1]))
    for k in range(n_blocks):
        out[k] = per_bar[k * BLOCK:(k + 1) * BLOCK].mean(0)
    return out


def segment(feat: dict, n_bars: int, penalty: float = 1.5, max_blocks: int = 8) -> list:
    """Optimal segmentation into sections of whole 4-bar blocks; returns [(start_bar, end_bar)]."""
    v = block_vectors(feat, n_bars)
    n = len(v)
    cs = np.vstack([np.zeros(v.shape[1]), np.cumsum(v, 0)])
    cs2 = np.concatenate([[0.0], np.cumsum((v ** 2).sum(1))])

    def cost(i, j):  # blocks i..j-1
        m = j - i
        s = cs[j] - cs[i]
        return (cs2[j] - cs2[i]) - (s @ s) / m

    best = np.full(n + 1, np.inf)
    arg = np.zeros(n + 1, dtype=np.int64)
    best[0] = 0.0
    for j in range(1, n + 1):
        for i in range(max(0, j - max_blocks), j):
            c = best[i] + cost(i, j) + penalty
            if c < best[j]:
                best[j], arg[j] = c, i
    bounds = []
    j = n
    while j > 0:
        bounds.append((arg[j], j))
        j = arg[j]
    bounds.reverse()
    return [(i * BLOCK, min(j * BLOCK, n_bars)) for i, j in bounds]


def inst_mask(row_bool) -> int:
    m = 0
    for f in np.flatnonzero(row_bool):
        m |= 1 << int(f)
    return m


def mask_to_set(m: int) -> set:
    return {f for f in range(N_FAM) if (m >> f) & 1}


def section_controls(feat: dict, sections: list, binning: Binning) -> list:
    ctrls = []
    for s, e in sections:
        inst_frac = feat["inst"][s:e].mean(0)
        d = np.median(feat["density"][s:e])
        p = feat["poly"][s:e]
        p = np.median(p[~np.isnan(p)]) if np.isfinite(p).any() else np.nan
        r = feat["register"][s:e]
        r = np.median(r[~np.isnan(r)]) if np.isfinite(r).any() else np.nan
        ctrls.append({
            "start": int(s), "end": int(e),
            "inst": inst_mask(inst_frac >= 0.5),
            "den": int(binning.den(d)), "poly": int(binning.poly(p)), "reg": int(binning.reg(r)),
        })
    return ctrls


def global_controls(feat: dict, binning: Binning) -> dict:
    """Static whole-piece summary used by the static-prefix baseline (C0)."""
    n = len(feat["density"])
    return section_controls(feat, [(0, n)], binning)[0] | {"inst": inst_mask(feat["inst"].any(0))}


def bar_plan(sections_ctrl: list, n_bars: int) -> dict:
    """Expand section controls to per-bar arrays (current section, next section, bars-to-change)."""
    keys = ["inst", "den", "poly", "reg"]
    cur = {k: np.zeros(n_bars, dtype=np.int64) for k in keys}
    nxt = {k: np.full(n_bars, -1, dtype=np.int64) for k in keys}  # -1 = END (no next section)
    btc = np.zeros(n_bars, dtype=np.int64)
    for i, sc in enumerate(sections_ctrl):
        s, e = sc["start"], sc["end"]
        for k in keys:
            cur[k][s:e] = sc[k]
            if i + 1 < len(sections_ctrl):
                nxt[k][s:e] = sections_ctrl[i + 1][k]
        btc[s:e] = np.minimum(e - np.arange(s, e), BTC_MAX)
    # section table (start, end, inst, den, poly, reg), used by the full-plan variant
    secs = np.array([[sc["start"], sc["end"], sc["inst"], sc["den"], sc["poly"], sc["reg"]]
                     for sc in sections_ctrl], dtype=np.int64).reshape(-1, 6)
    return {"cur": cur, "next": nxt, "btc": btc, "secs": secs}
