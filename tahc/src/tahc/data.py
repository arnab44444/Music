"""Random context-window sampling with plan-state headers (shared by training and NLL eval)."""
from __future__ import annotations

import numpy as np

from .tokenizer import VOCAB, header_len, plan_header_tokens

CTRL_LEN = {"static": 0, "section": 4, "lookahead": 9, "btc": 5, "gated": 9, "fullplan": 5,
            "gated1": 9, "gated4": 9, "btcend": 9}


class TokenStore:
    def __init__(self, path, variant):
        z = np.load(path)
        self.variant = variant
        # kept in the stored int16 (vocab < 300); windows copy into int64 arrays. Saves ~1.5 GB of
        # RAM for the training split (this machine has no page file).
        self.ids = z["ids"]
        assert self.ids.dtype == np.int16, self.ids.dtype
        self.inst = z["inst"].astype(np.int32)
        self.offsets = z["offsets"]
        self.bar_pos = z["bar_pos"]
        self.bar_off = z["bar_off"]
        self.tempo_tok = z["tempo_tok"]
        self.sh_ids = z["static_hdr_ids"]
        self.sh_inst = z["static_hdr_inst"]
        self.n_pieces = len(self.offsets) - 1
        self.H = header_len(variant)
        self.gen = VOCAB.generable
        self.aux = None
        if variant == "fullplan":  # section tables per piece (scripts/build_variant_tokens.py)
            self.secs, self.sec_off = z["secs"], z["sec_off"]

    def attach_aux(self, path):
        """Per-bar realised-attribute targets (scripts/build_bar_targets.py), aligned by bar_off."""
        z = np.load(path)
        assert np.array_equal(z["bar_off"], self.bar_off), "aux targets not aligned with token store"
        assert CTRL_LEN[self.variant] > 0, "aux targets need per-bar control blocks"
        self.aux = {k: z[k] for k in ["den", "poly", "reg", "inst", "weight"]}

    def aux_targets(self, i, local, L):
        """Dense per-input-position targets: the input token closing bar b's control block predicts
        the realised attributes of bar b. -1 = no target."""
        den = np.full(L, -1, np.int64); poly = np.full(L, -1, np.int64); reg = np.full(L, -1, np.int64)
        inst = np.zeros(L, np.int32); w = np.zeros(L, np.float32)
        bp = self.bar_pos[self.bar_off[i]:self.bar_off[i + 1]]
        pos = self.H + (bp + CTRL_LEN[self.variant] - local)  # seq index of the last control token
        ok = (pos >= self.H) & (pos < L)
        bars = np.flatnonzero(ok)
        g = self.bar_off[i] + bars
        p = pos[ok]
        den[p] = self.aux["den"][g]; poly[p] = self.aux["poly"][g]; reg[p] = self.aux["reg"][g]
        inst[p] = self.aux["inst"][g]; w[p] = self.aux["weight"][g]
        return den, poly, reg, inst, w

    def header(self, i, local):
        """Header for a window that starts at body position `local` of piece i."""
        ids = [VOCAB.BOS, int(self.tempo_tok[i])]
        inst = [0, 0]
        if self.variant == "static":
            ids += self.sh_ids[i].tolist(); inst += self.sh_inst[i].tolist()
        elif self.variant == "fullplan":
            bp = self.bar_pos[self.bar_off[i]:self.bar_off[i + 1]]
            b = max(int(np.searchsorted(bp, local, side="right")) - 1, 0)
            hi, hm = plan_header_tokens(self.secs[self.sec_off[i]:self.sec_off[i + 1]], b)
            ids += hi; inst += hm
        else:
            bp = self.bar_pos[self.bar_off[i]:self.bar_off[i + 1]]
            b = max(int(np.searchsorted(bp, local, side="right")) - 1, 0)
            s = self.offsets[i] + bp[b] + 1
            k = CTRL_LEN[self.variant]
            ids += self.ids[s:s + k].tolist(); inst += self.inst[s:s + k].tolist()
        assert len(ids) == self.H
        return ids, inst

    def window(self, i, local, L):
        """Return (x, inst, y, loss_mask) arrays of length L for a window at (piece i, local)."""
        hid, hin = self.header(i, local)
        n_body = L + 1 - self.H
        s = self.offsets[i] + local
        e = min(s + n_body, self.offsets[i + 1])
        seq = np.full(L + 1, VOCAB.PAD, dtype=np.int64)
        ins = np.zeros(L + 1, dtype=np.int32)
        seq[:self.H] = hid; ins[:self.H] = hin
        seq[self.H:self.H + (e - s)] = self.ids[s:e]
        ins[self.H:self.H + (e - s)] = self.inst[s:e]
        y = seq[1:]
        mask = self.gen[y] & (y != VOCAB.PAD)
        mask[:self.H - 1] = False  # targets inside the header are forced, never predicted
        return seq[:-1], ins[:-1], y, mask

    def sample_batch(self, rng, B, L, with_aux=False):
        total = self.offsets[-1]
        t = rng.integers(0, total, size=B)
        i = np.searchsorted(self.offsets, t, side="right") - 1
        out = [self.window(int(pi), int(tt - self.offsets[pi]), L) +
               (self.aux_targets(int(pi), int(tt - self.offsets[pi]), L) if with_aux else ())
               for pi, tt in zip(i, t)]
        return [np.stack(z) for z in zip(*out)]

    def piece_windows(self, i, L, stride):
        """Deterministic tiling of piece i for evaluation (each music token scored once)."""
        # A window at `local` scores body tokens local .. local+n_body-1 (target index H-1+j
        # scores body[local+j]). Later windows mask the body positions the previous window
        # already scored, so every body token is scored exactly once.
        n = int(self.offsets[i + 1] - self.offsets[i])
        n_body = L + 1 - self.H
        assert 0 < stride <= n_body
        res, local = [], 0
        while True:
            x, ins, y, m = self.window(i, local, L)
            if local > 0:
                m = m.copy()
                m[: self.H - 1 + (n_body - stride)] = False
            res.append((x, ins, y, m))
            if local + n_body >= n:
                break
            local += stride
        return res
