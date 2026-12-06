"""Alignment of auxiliary per-bar targets with the token stream (uses the built dataset)."""
import pickle
from pathlib import Path

import numpy as np
import pytest

from tahc.data import TokenStore
from tahc.features import bar_features
from tahc.plan import Binning, inst_mask
from tahc.tokenizer import VOCAB

D = Path("E:/music/data/dataset")
pytestmark = pytest.mark.skipif(not (D / "bar_targets_valid.npz").exists(), reason="dataset not built")


@pytest.mark.parametrize("variant", ["lookahead", "section"])
def test_aux_targets_point_at_control_block_end(variant):
    st = TokenStore(D / f"tok_{variant}_valid.npz", variant)
    st.attach_aux(D / "bar_targets_valid.npz")
    pieces = pickle.load(open(D / "pieces_valid.pkl", "rb"))
    binning = Binning.load(D / "bins.json")
    last_ctrl = "BTC" if variant == "lookahead" else "C"
    rng = np.random.default_rng(0)
    n_checked = 0
    for _ in range(40):
        i = int(rng.integers(st.n_pieces))
        n = int(st.offsets[i + 1] - st.offsets[i])
        local = int(rng.integers(n))
        x, ins, y, m = st.window(i, local, 1024)
        den, poly, reg, inst, w = st.aux_targets(i, local, 1024)
        p = pieces[i]
        f = bar_features(p["notes"], p["n_bars"])
        bp = st.bar_pos[st.bar_off[i]:st.bar_off[i + 1]]
        for k in np.flatnonzero(den >= 0):
            name = VOCAB.itos[int(x[k])]
            assert name.startswith(last_ctrl), name              # input = last control token
            assert VOCAB.itos[int(y[k])].split("_")[0] in ("Fam", "Pos", "Bar", "EOS")  # next = music
            body = local + k - st.H
            b = int(np.searchsorted(bp, body, side="right")) - 1   # bar of that token
            assert den[k] == binning.den(f["density"][b]) and poly[k] == binning.poly(f["poly"][b])
            assert reg[k] == binning.reg(f["register"][b]) and inst[k] == inst_mask(f["inst"][b])
            n_checked += 1
    assert n_checked > 100
