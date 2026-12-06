"""Plan-adherence, transition and musical-quality metrics (frozen before main experiments).

All metrics are computed from canonical notes with the same feature code used to build
the plans, so real music and model output are measured identically.

Adherence (per bar, against the active section's controls):
  den_acc / den_acc1 : exact / within-one-bin agreement of onset-count bin
  poly_acc1, reg_acc1: within-one-bin agreement (NA treated as its own class: NA matches NA only)
  inst_f1            : F1 between families with onsets in the bar and the section's family set
  inst_forbidden     : fraction of bars containing a family outside the section's set
Transition (per section boundary b and attribute whose target bin changes by >= `min_jump`):
  progress p_t = (r_t - c_old) / (c_new - c_old), r_t realised value, c_* bin centres
  pre   = mean p over bars b-2, b-1      (ideal 0: no premature change)
  post  = mean p over bars b, b+1        (ideal 1: change realised at the boundary)
  lag   = first t in [b-2, b+3] with p_t >= .5 and p_{t+1} >= .5, minus b (censored at +4)
Instrument transitions (families entering / leaving at b):
  entry_hit = presence of entering family in bars b, b+1 ; entry_early = presence in b-2, b-1
  exit_clear = absence of leaving family in bars b, b+1 ; exit_early = absence in b-2, b-1
"""
from __future__ import annotations

import numpy as np

from .features import bar_features
from .midi_io import DRUM_FAM, N_FAM, normalize_notes
from .plan import POLY_NA, REG_NA, Binning, bar_plan, mask_to_set

MAJOR = np.array([0, 2, 4, 5, 7, 9, 11])


def canonical(notes: np.ndarray, n_bars: int) -> np.ndarray:
    notes, _ = normalize_notes(notes, max_families=N_FAM)
    return notes[notes[:, 0] < n_bars * 16] if len(notes) else notes


def bin_centres(binning: Binning, feats: list) -> dict:
    """Median raw value of each bin over training bars (used for transition progress)."""
    d = np.concatenate([f["density"] for f in feats]); p = np.concatenate([f["poly"] for f in feats])
    r = np.concatenate([f["register"] for f in feats])
    out = {}
    for name, x, fn, n in [("den", d, binning.den, 8), ("poly", p, binning.poly, 6), ("reg", r, binning.reg, 6)]:
        b = fn(x)
        out[name] = [float(np.nanmedian(x[b == k])) if (b == k).any() else float("nan") for k in range(n)]
    return out


def realised_bins(feat, binning):
    return {"den": binning.den(feat["density"]), "poly": binning.poly(feat["poly"]), "reg": binning.reg(feat["register"])}


def adherence(feat, plan, binning) -> dict:
    rb = realised_bins(feat, binning)
    cur = plan["cur"]
    out = {}
    out["den_acc"] = float((rb["den"] == cur["den"]).mean())
    out["den_acc1"] = float((np.abs(rb["den"] - cur["den"]) <= 1).mean())
    for k, na in [("poly", POLY_NA), ("reg", REG_NA)]:
        t, r = cur[k], rb[k]
        both = (t != na) & (r != na)
        ok = np.where(both, np.abs(r - t) <= 1, (t == na) & (r == na))
        out[f"{k}_acc1"] = float(ok.mean())
        out[f"{k}_acc"] = float((r == t).mean())
    f1s, forb = [], []
    for b in range(len(cur["inst"])):
        tgt = mask_to_set(int(cur["inst"][b]))
        got = set(np.flatnonzero(feat["inst"][b]).tolist())
        if not tgt and not got:
            f1s.append(1.0)
        else:
            tp = len(tgt & got)
            f1s.append(2 * tp / (len(tgt) + len(got)))
        forb.append(float(len(got - tgt) > 0))
    out["inst_f1"] = float(np.mean(f1s))
    out["inst_forbidden"] = float(np.mean(forb))
    return out


def _raw(feat, k):
    return {"den": feat["density"], "poly": feat["poly"], "reg": feat["register"]}[k]


def transitions(feat, sections, centres, n_bars, min_jump=1) -> list:
    """One record per (boundary, attribute) with a target change; plus instrument events."""
    recs = []
    for j in range(1, len(sections)):
        old, new = sections[j - 1], sections[j]
        b = new["start"]
        if b - 2 < 0 or b + 2 > n_bars:
            continue
        for k, na in [("den", -1), ("poly", POLY_NA), ("reg", REG_NA)]:
            o, n = old[k], new[k]
            if o == na or n == na or abs(n - o) < min_jump:
                continue
            co, cn = centres[k][o], centres[k][n]
            if not np.isfinite(co) or not np.isfinite(cn) or co == cn:
                continue
            r = _raw(feat, k)
            ts = np.arange(b - 2, min(b + 4, n_bars))
            p = (r[ts] - co) / (cn - co)
            p = np.where(np.isnan(p), 0.0, p)  # bars with no pitched notes: no movement
            pd = dict(zip(ts.tolist(), p.tolist()))
            lag = 4
            for t in range(b - 2, b + 4):
                if t in pd and pd[t] >= 0.5 and pd.get(t + 1, pd[t]) >= 0.5:
                    lag = t - b
                    break
            recs.append({"attr": k, "jump": int(n - o), "pre": float(np.mean([pd[b - 2], pd[b - 1]])),
                         "post": float(np.mean([pd[b], pd[b + 1]])), "lag": lag})
        so, sn = mask_to_set(old["inst"]), mask_to_set(new["inst"])
        pres = feat["inst"]
        for f in sn - so:
            recs.append({"attr": "inst_entry", "post": float(pres[[b, b + 1], f].mean()),
                         "pre": float(pres[[b - 2, b - 1], f].mean())})
        for f in so - sn:
            recs.append({"attr": "inst_exit", "post": float(1 - pres[[b, b + 1], f].mean()),
                         "pre": float(1 - pres[[b - 2, b - 1], f].mean())})
    return recs


def quality(notes, n_bars) -> dict:
    """Plan-independent musical statistics (compared to real music distributions)."""
    out = {}
    pitched = notes[notes[:, 3] != DRUM_FAM] if len(notes) else notes
    bars = notes[:, 0] // 16 if len(notes) else np.zeros(0, int)
    out["empty_bar_ratio"] = float(1 - len(np.unique(bars)) / n_bars)
    if len(pitched) >= 8:
        pc = np.bincount(pitched[:, 2] % 12, minlength=12).astype(float)
        pcn = pc / pc.sum()
        out["pc_entropy"] = float(-(pcn[pcn > 0] * np.log2(pcn[pcn > 0])).sum())
        out["scale_consistency"] = float(max(pc[(MAJOR + s) % 12].sum() for s in range(12)) / pc.sum())
        # per-bar pitch-class entropy and pitch range (mean over non-empty bars)
        pb = pitched[:, 0] // 16
        ents, rngs = [], []
        for b in np.unique(pb):
            x = pitched[pb == b, 2]
            h = np.bincount(x % 12, minlength=12) / len(x)
            ents.append(-(h[h > 0] * np.log2(h[h > 0])).sum())
            rngs.append(x.max() - x.min())
        out["bar_pc_entropy"] = float(np.mean(ents))
        out["bar_pitch_range"] = float(np.mean(rngs))
        on = np.unique(pitched[:, 0])
        out["mean_ioi"] = float(np.diff(on).mean()) if len(on) > 1 else float("nan")
        out["mean_dur"] = float(pitched[:, 1].mean())
    else:
        for k in ["pc_entropy", "scale_consistency", "bar_pc_entropy", "bar_pitch_range", "mean_ioi", "mean_dur"]:
            out[k] = float("nan")
    # groove consistency (Wu & Yang 2020): 1 - mean Hamming distance of adjacent bars' onset grids
    grid = np.zeros((n_bars, 16), bool)
    if len(notes):
        grid[bars, notes[:, 0] % 16] = True
    nz = grid.any(1)
    gc = [1 - np.mean(grid[b] != grid[b + 1]) for b in range(n_bars - 1) if nz[b] and nz[b + 1]]
    out["groove_consistency"] = float(np.mean(gc)) if gc else float("nan")
    return out


def overlap_area(a, b, n=512):
    """Overlapping area of two Gaussian-KDE densities (Yang & Lerch 2020 style)."""
    from scipy.stats import gaussian_kde
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    pad = 0.1 * (hi - lo + 1e-9)
    xs = np.linspace(lo - pad, hi + pad, n)
    fa, fb = gaussian_kde(a)(xs), gaussian_kde(b)(xs)
    return float(np.trapezoid(np.minimum(fa, fb), xs))


def evaluate_piece(notes, n_bars, sections, binning, centres) -> dict:
    notes = canonical(notes, n_bars)
    feat = bar_features(notes, n_bars)
    plan = bar_plan(sections, n_bars)
    res = adherence(feat, plan, binning)
    res.update(quality(notes, n_bars))
    return res, transitions(feat, sections, centres, n_bars)
