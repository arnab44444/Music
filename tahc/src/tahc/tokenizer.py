"""Bar-structured multi-track event tokenizer with control tokens.

Music stream (shared by all conditioning variants):
    Bar  [control block]  Fam_f Pos_p (Pitch_x Dur_d | DPitch_x)+  Pos_p' ...  Fam_f' ...  Bar ...
Notes inside a bar are ordered by family, then onset, then pitch. A Pos token is
emitted at the start of each family block and whenever the onset changes. Drum notes
carry no duration token. Velocity is not modelled.

Instrument-set controls are single tokens whose embedding is augmented with a multi-hot
family vector (`inst` side channel, a 17-bit mask per position).

Conditioning variants (identical vocabulary and parameter count):
    static   (C0): header = BOS Tempo G_Inst G_Den G_Poly G_Reg ; no per-bar controls
    section  (C1): per-bar block = C_Inst C_Den C_Poly C_Reg (controls of the bar's section)
    lookahead(C2): per-bar block = C1 block + N_Inst N_Den N_Poly N_Reg BTC
                   (controls of the next section and bars until it starts)
For C1/C2 the header is BOS Tempo + the control block of the bar in which the
context window starts, so every context window carries the active plan state.

Follow-up variants (added after the main study; see docs/research_design.md):
    gated    : lookahead block, but the next-section controls are revealed only when the change
               is at most GATE bars away; otherwise the N block repeats the current controls and
               BTC is BTC_{GATE+1} (read: "more than GATE bars").
    gated1 / gated4 (revision): gated with a reveal window of 1 / 4 bars.
    btcend (revision): C block + N block + BTC, where the N block repeats the current controls except in
               the last section (END block); i.e. timing and a last-section flag, no next-section content.
    fullplan : per-bar block = C block + BTC; the header lists the remaining plan from the
               section of the window's first bar: FP_K entries (N_Inst N_Den N_Poly N_Reg
               BTC_len), padded with END entries (FIGARO-like whole-plan visibility).
"""
from __future__ import annotations

import numpy as np

from .midi_io import DRUM_FAM, DRUM_MAX, DRUM_MIN, N_FAM, PITCH_MAX, PITCH_MIN, STEPS_PER_BAR
from .plan import BTC_MAX, N_DEN, N_POLY, N_REG

DUR_BINS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64])
TEMPO_BINS = np.geomspace(40, 240, 24)
VARIANTS = ("static", "section", "lookahead", "btc", "gated", "fullplan")
GATE = 2   # gated: reveal next-section controls at most GATE bars before the change (fixed a priori)
# revision variants (docs/research_design.md, 2026-12-13): gate-width sensitivity and the END-flag ablation
GATED = {"gated": GATE, "gated1": 1, "gated4": 4}
REVISION_VARIANTS = ("gated1", "gated4", "btcend")
FP_K = 8   # fullplan: number of plan entries in the header


class Vocab:
    def __init__(self):
        self.itos: list[str] = []
        self.stoi: dict[str, int] = {}
        for t in ["PAD", "BOS", "EOS", "Bar"]:
            self._add(t)
        for p in range(STEPS_PER_BAR):
            self._add(f"Pos_{p}")
        for f in range(N_FAM):
            self._add(f"Fam_{f}")
        for x in range(PITCH_MIN, PITCH_MAX + 1):
            self._add(f"Pitch_{x}")
        for x in range(DRUM_MIN, DRUM_MAX + 1):
            self._add(f"DPitch_{x}")
        for d in DUR_BINS:
            self._add(f"Dur_{d}")
        for i in range(len(TEMPO_BINS)):
            self._add(f"Tempo_{i}")
        self.music_end = len(self.itos)  # ids < music_end (except PAD/BOS/Tempo) are music tokens
        for pre in ["G", "C", "N"]:
            self._add(f"{pre}_Inst")
            for k in range(N_DEN):
                self._add(f"{pre}_Den_{k}")
            for k in range(N_POLY + 1):
                self._add(f"{pre}_Poly_{k}")
            for k in range(N_REG + 1):
                self._add(f"{pre}_Reg_{k}")
        for pre in ["N"]:
            self._add(f"{pre}_Den_END")
            self._add(f"{pre}_Poly_END")
            self._add(f"{pre}_Reg_END")
        for k in range(1, BTC_MAX + 1):
            self._add(f"BTC_{k}")
        self.PAD, self.BOS, self.EOS, self.BAR = 0, 1, 2, 3
        self.inst_ids = {self.stoi[f"{p}_Inst"] for p in "GCN"}
        # tokens the model is allowed to generate (everything else is forced or invalid)
        gen = ["EOS", "Bar"] + [t for t in self.itos if t.split("_")[0] in ("Pos", "Fam", "Pitch", "DPitch", "Dur")]
        self.generable = np.zeros(len(self.itos), dtype=bool)
        self.generable[[self.stoi[t] for t in gen]] = True

    def _add(self, t):
        self.stoi[t] = len(self.itos)
        self.itos.append(t)

    def __len__(self):
        return len(self.itos)


VOCAB = Vocab()


def dur_token(d: int) -> int:
    i = int(np.argmin(np.abs(DUR_BINS - d)))  # nearest bin; ties -> smaller bin
    return VOCAB.stoi[f"Dur_{DUR_BINS[i]}"]


def tempo_token(qpm: float) -> int:
    i = int(np.argmin(np.abs(np.log(TEMPO_BINS) - np.log(max(qpm, 1e-3)))))
    return VOCAB.stoi[f"Tempo_{i}"]


def tempo_from_token(tok: int) -> float:
    return float(TEMPO_BINS[int(VOCAB.itos[tok].split("_")[1])])


def quantize_durations(notes: np.ndarray) -> np.ndarray:
    """Apply the tokenizer's duration quantisation (identity for exactly representable notes)."""
    out = notes.copy()
    if len(out):
        idx = np.argmin(np.abs(DUR_BINS[None, :] - out[:, 1:2]), axis=1)
        out[:, 1] = DUR_BINS[idx]
        out[out[:, 3] == DRUM_FAM, 1] = 1
    return out


def control_block(pre: str, inst: int, den: int, poly: int, reg: int):
    """Return (ids, inst_masks) for one control group. den<0 means END (next only)."""
    s = VOCAB.stoi
    if den < 0:
        return ([s[f"{pre}_Inst"], s[f"{pre}_Den_END"], s[f"{pre}_Poly_END"], s[f"{pre}_Reg_END"]],
                [0, 0, 0, 0])
    return ([s[f"{pre}_Inst"], s[f"{pre}_Den_{den}"], s[f"{pre}_Poly_{poly}"], s[f"{pre}_Reg_{reg}"]],
            [int(inst), 0, 0, 0])


def bar_control_tokens(variant: str, plan: dict, b: int):
    if variant == "static":
        return [], []
    cur = plan["cur"]
    ids, msk = control_block("C", cur["inst"][b], cur["den"][b], cur["poly"][b], cur["reg"][b])
    if variant == "lookahead":
        nx = plan["next"]
        i2, m2 = control_block("N", nx["inst"][b], nx["den"][b], nx["poly"][b], nx["reg"][b])
        ids += i2 + [VOCAB.stoi[f"BTC_{int(plan['btc'][b])}"]]
        msk += m2 + [0]
    elif variant in ("btc", "fullplan"):  # btc ablation: boundary timing only, no next controls
        ids += [VOCAB.stoi[f"BTC_{int(plan['btc'][b])}"]]
        msk += [0]
    elif variant in GATED:
        gate = GATED[variant]
        if plan["btc"][b] <= gate:  # change is near: identical to the lookahead block
            nx = plan["next"]
            i2, m2 = control_block("N", nx["inst"][b], nx["den"][b], nx["poly"][b], nx["reg"][b])
            ids += i2 + [VOCAB.stoi[f"BTC_{int(plan['btc'][b])}"]]
        else:  # change is far: next controls hidden (repeat current), BTC means "> gate"
            i2, m2 = control_block("N", cur["inst"][b], cur["den"][b], cur["poly"][b], cur["reg"][b])
            ids += i2 + [VOCAB.stoi[f"BTC_{gate + 1}"]]
        msk += m2 + [0]
    elif variant == "btcend":  # revision R1: timing + last-section flag, never the next section's content
        nx = plan["next"]
        if nx["den"][b] < 0:  # last section: END block, exactly as in lookahead
            i2, m2 = control_block("N", 0, -1, -1, -1)
        else:  # not the last section: N block repeats the current controls (no information)
            i2, m2 = control_block("N", cur["inst"][b], cur["den"][b], cur["poly"][b], cur["reg"][b])
        ids += i2 + [VOCAB.stoi[f"BTC_{int(plan['btc'][b])}"]]
        msk += m2 + [0]
    return ids, msk


def plan_header_tokens(secs: np.ndarray, bar: int):
    """Full-plan header body: FP_K entries for the sections from the one containing `bar` onward.
    secs: (n_sections, 6) array of start, end, inst, den, poly, reg."""
    j = int(np.searchsorted(secs[:, 0], bar, side="right")) - 1
    j = max(j, 0)
    ids, msk = [], []
    for k in range(j, j + FP_K):
        if k < len(secs):
            s, e, inst, den, poly, reg = (int(v) for v in secs[k])
            i, m = control_block("N", inst, den, poly, reg)
            ids += i + [VOCAB.stoi[f"BTC_{min(e - s, BTC_MAX)}"]]
            msk += m + [0]
        else:
            i, m = control_block("N", 0, -1, -1, -1)
            ids += i + [VOCAB.stoi["BTC_1"]]
            msk += m + [0]
    return ids, msk


def header_tokens(variant: str, tempo_tok: int, glob: dict | None, plan: dict | None, bar: int):
    ids, msk = [VOCAB.BOS, tempo_tok], [0, 0]
    if variant == "static":
        i, m = control_block("G", glob["inst"], glob["den"], glob["poly"], glob["reg"])
    elif variant == "fullplan":
        i, m = plan_header_tokens(plan["secs"], bar)
    else:
        i, m = bar_control_tokens(variant, plan, bar)
    return ids + i, msk + m


def header_len(variant: str) -> int:
    return {"static": 6, "section": 6, "lookahead": 11, "btc": 7, "gated": 11, "fullplan": 2 + 5 * FP_K,
            "gated1": 11, "gated4": 11, "btcend": 11}[variant]


def encode_music(notes: np.ndarray, n_bars: int, variant: str, plan: dict | None):
    """Encode the music body (no header). Returns ids, inst masks, bar index per token.

    The body is: for each bar: Bar, control block (C1/C2), notes. Ends with EOS.
    """
    s = VOCAB.stoi
    ids, msk, bars = [], [], []
    bar_of_note = notes[:, 0] // STEPS_PER_BAR if len(notes) else np.zeros(0, dtype=np.int64)
    starts = np.searchsorted(bar_of_note, np.arange(n_bars + 1))
    for b in range(n_bars):
        ids.append(VOCAB.BAR); msk.append(0); bars.append(b)
        ci, cm = bar_control_tokens(variant, plan, b)
        ids += ci; msk += cm; bars += [b] * len(ci)
        cur_fam, cur_pos = -1, -1
        for on, du, p, f in notes[starts[b]:starts[b + 1]].tolist():
            pos = on - b * STEPS_PER_BAR
            if f != cur_fam:
                ids.append(s[f"Fam_{f}"]); msk.append(0); bars.append(b)
                cur_fam, cur_pos = f, -1
            if pos != cur_pos:
                ids.append(s[f"Pos_{pos}"]); msk.append(0); bars.append(b)
                cur_pos = pos
            if f == DRUM_FAM:
                ids.append(s[f"DPitch_{p}"]); msk.append(0); bars.append(b)
            else:
                ids += [s[f"Pitch_{p}"], dur_token(du)]; msk += [0, 0]; bars += [b, b]
    ids.append(VOCAB.EOS); msk.append(0); bars.append(n_bars - 1)
    return np.array(ids, np.int16), np.array(msk, np.int32), np.array(bars, np.int16)


def decode(ids) -> tuple[np.ndarray, int, dict]:
    """Decode a token sequence (header and controls are skipped) to canonical notes.

    Lenient: malformed events are dropped and counted. Returns (notes, n_bars, stats).
    """
    itos = VOCAB.itos
    notes = []
    bar, fam, pos = -1, -1, -1
    pending = None  # pitched note waiting for its duration
    errors = 0
    n_events = 0
    for t in ids:
        t = int(t)
        name = itos[t]
        kind = name.split("_")[0]
        if kind == "Dur":
            if pending is None:
                errors += 1
                continue
            notes.append((pending[0], int(name.split("_")[1]), pending[1], pending[2]))
            pending = None
            continue
        if pending is not None:  # pitch without duration
            errors += 1
            pending = None
        if t == VOCAB.EOS:
            break
        if t == VOCAB.BAR:
            bar += 1; fam = -1; pos = -1
        elif kind == "Fam":
            fam = int(name.split("_")[1]); pos = -1
        elif kind == "Pos":
            pos = int(name.split("_")[1])
        elif kind in ("Pitch", "DPitch"):
            n_events += 1
            p = int(name.split("_")[1])
            if bar < 0 or fam < 0 or pos < 0 or (kind == "DPitch") != (fam == DRUM_FAM):
                errors += 1
                continue
            on = bar * STEPS_PER_BAR + pos
            if kind == "DPitch":
                notes.append((on, 1, p, fam))
            else:
                pending = (on, p, fam)
    arr = np.array(notes, dtype=np.int32).reshape(-1, 4)
    return arr, max(bar + 1, 0), {"grammar_errors": errors, "note_events": n_events}
