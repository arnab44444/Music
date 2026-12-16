"""Follow-up variants (gated, fullplan) and the classifier-free-guidance control mask."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_variant_tokens import encode_split  # noqa: E402

from tahc.data import CTRL_LEN, TokenStore
from tahc.plan import bar_plan
from tahc.tokenizer import FP_K, GATE, VARIANTS, VOCAB, bar_control_tokens, header_len, header_tokens, tempo_token

SECS = [dict(start=0, end=8, inst=0b1, den=2, poly=1, reg=3),
        dict(start=8, end=12, inst=0b101, den=6, poly=4, reg=2),
        dict(start=12, end=24, inst=0b10, den=4, poly=6, reg=6)]
GLOB = dict(inst=0b111, den=4, poly=3, reg=3)


def toy_piece(n_bars=24, seed=0):
    rng = np.random.default_rng(seed)
    on = np.sort(rng.integers(0, n_bars * 16, 300))
    notes = np.stack([on, rng.integers(1, 8, 300), rng.integers(40, 80, 300), rng.integers(0, 3, 300)], 1)
    notes = notes[np.lexsort((notes[:, 2], notes[:, 0], notes[:, 3], notes[:, 0] // 16))]
    return {"notes": notes.astype(np.int64), "n_bars": n_bars, "tempo": 120.0, "sections": SECS, "global": GLOB}


def names(ids):
    return [VOCAB.itos[i] for i in ids]


def test_gated_block():
    plan = bar_plan(SECS, 24)
    for b in range(24):
        g, gm = bar_control_tokens("gated", plan, b)
        la, lm = bar_control_tokens("lookahead", plan, b)
        assert len(g) == CTRL_LEN["gated"] == 9
        if plan["btc"][b] <= GATE:
            assert g == la and gm == lm
        else:
            n = names(g)
            assert n[4:8] == [x.replace("C_", "N_") for x in names(g)[0:4]]  # N repeats C
            assert gm[4] == gm[0] and n[8] == f"BTC_{GATE + 1}"
    # bar 6 is 2 bars before the change at 8 -> revealed; bar 5 is 3 bars before -> hidden
    assert names(bar_control_tokens("gated", plan, 6)[0])[5] == "N_Den_6"
    assert names(bar_control_tokens("gated", plan, 5)[0])[5] == "N_Den_2"
    # last section, change = END within GATE bars
    assert names(bar_control_tokens("gated", plan, 23)[0])[5] == "N_Den_END"


def test_fullplan_header():
    plan = bar_plan(SECS, 24)
    h, hm = header_tokens("fullplan", tempo_token(120), GLOB, plan, 9)
    assert len(h) == header_len("fullplan") == 2 + 5 * FP_K
    n = names(h)
    # window starts in section 1: entries = section 1, section 2, then END padding
    assert n[2:7] == ["N_Inst", "N_Den_6", "N_Poly_4", "N_Reg_2", "BTC_4"]
    assert n[7:12] == ["N_Inst", "N_Den_4", "N_Poly_6", "N_Reg_6", "BTC_9"]  # length 12 clipped to 9
    assert n[12:17] == ["N_Inst", "N_Den_END", "N_Poly_END", "N_Reg_END", "BTC_1"]
    assert hm[2] == 0b101 and hm[7] == 0b10 and hm[12] == 0


@pytest.mark.parametrize("variant", VARIANTS)
def test_training_header_equals_generation_header(variant, tmp_path):
    """Training windows (TokenStore) and generation (header_tokens) must build identical headers."""
    pieces = [toy_piece(seed=s) for s in range(3)]
    z = encode_split(pieces, variant)
    z["ids"] = z["ids"].astype(np.int16)
    np.savez(tmp_path / "tok.npz", **z)
    ts = TokenStore(tmp_path / "tok.npz", variant)
    for i, p in enumerate(pieces):
        plan = bar_plan(p["sections"], p["n_bars"])
        bp = ts.bar_pos[ts.bar_off[i]:ts.bar_off[i + 1]]
        for b in [0, 5, 7, 8, 13, 23]:
            for local in [int(bp[b]), int(bp[b]) + 1]:  # window starting at / just after the Bar token
                ids, ins = ts.header(i, local)
                gi, gm = header_tokens(variant, tempo_token(p["tempo"]), p["global"], plan, b)
                assert ids == gi and ins == gm, (variant, i, b, local)


def test_cfg_control_mask_separates_plan_from_music():
    """--cond_drop and cfg generation null exactly the ids >= music_end: all plan controls, no
    generable music token, and never BOS/Tempo."""
    for t, name in enumerate(VOCAB.itos):
        is_ctrl = name.split("_")[0] in ("G", "C", "N", "BTC")
        assert (t >= VOCAB.music_end) == is_ctrl, name
        if VOCAB.generable[t]:
            assert t < VOCAB.music_end


# ---- revision variants (docs/research_design.md, 2026-12-13) ----
from tahc.tokenizer import GATED, REVISION_VARIANTS  # noqa: E402


def test_gated_original_unchanged():
    assert GATED["gated"] == GATE == 2


@pytest.mark.parametrize("variant,gate", [("gated1", 1), ("gated4", 4)])
def test_gate_width_variants(variant, gate):
    plan = bar_plan(SECS, 24)
    for b in range(24):
        g, gm = bar_control_tokens(variant, plan, b)
        la, lm = bar_control_tokens("lookahead", plan, b)
        assert len(g) == CTRL_LEN[variant] == 9
        if plan["btc"][b] <= gate:
            assert g == la and gm == lm
        else:
            n = names(g)
            assert n[4:8] == ["N_" + x[2:] for x in names(g)[0:4]] and n[8] == f"BTC_{gate + 1}"
            assert gm[4] == gm[0]


def test_btcend_block():
    plan = bar_plan(SECS, 24)
    for b in range(24):
        g, gm = bar_control_tokens("btcend", plan, b)
        bt, _ = bar_control_tokens("btc", plan, b)
        la, lm = bar_control_tokens("lookahead", plan, b)
        n = names(g)
        assert len(g) == CTRL_LEN["btcend"] == 9
        assert g[:4] == bt[:4] and g[8] == bt[4]          # same C block and the true BTC as btc
        if b >= 12:                                        # last section: identical to lookahead (END block)
            assert g == la and gm == lm and n[5] == "N_Den_END"
        else:                                              # otherwise the N block only repeats C (no next content)
            assert n[4:8] == ["N_" + x[2:] for x in n[0:4]] and gm[4] == gm[0]
            assert "END" not in " ".join(n)


@pytest.mark.parametrize("variant", REVISION_VARIANTS)
def test_revision_training_header_equals_generation_header(variant, tmp_path):
    test_training_header_equals_generation_header(variant, tmp_path)
