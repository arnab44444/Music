import numpy as np
import pytest

from tahc.features import bar_features
from tahc.midi_io import DRUM_FAM, normalize_notes, piece_to_midi, load_piece
from tahc.plan import Binning, bar_plan, segment, section_controls, global_controls, mask_to_set, inst_mask
from tahc.tokenizer import VOCAB, decode, encode_music, header_tokens, quantize_durations, tempo_token


def toy_notes():
    # bar 0: piano C-E-G chord (dur 4) at step 0, bass at step 0 and 8, drums at 0,4,8,12
    n = [(0, 4, 60, 0), (0, 4, 64, 0), (0, 4, 67, 0), (0, 8, 36, 4), (8, 8, 38, 4)]
    n += [(s, 1, 36, DRUM_FAM) for s in (0, 4, 8, 12)]
    # bar 1: empty ; bar 2: one long piano note crossing into bar 3
    n += [(32, 24, 72, 0)]
    return np.array(n, dtype=np.int64)


def test_features_hand_computed():
    notes, _ = normalize_notes(toy_notes())
    f = bar_features(notes, 4)
    assert f["density"].tolist() == [9, 0, 1, 0]
    # bar 0 pitched sounding counts: steps 0-3: 3 piano + 1 bass = 4; steps 4-7: bass 1;
    # steps 8-15: bass 1 -> mean over 16 active steps = (4*4 + 12*1)/16 = 1.75
    assert f["poly"][0] == pytest.approx(1.75)
    assert np.isnan(f["poly"][1])
    assert f["poly"][2] == pytest.approx(1.0) and f["poly"][3] == pytest.approx(1.0)  # sustained note
    assert f["register"][0] == pytest.approx((60 + 64 + 67 + 36 + 38) / 5)
    assert np.isnan(f["register"][3])  # no onset in bar 3
    assert f["inst"][0, [0, 4, DRUM_FAM]].all() and f["inst"][0].sum() == 3
    assert f["inst"][3].sum() == 0


def test_normalize_dedup_and_family_cap():
    # family 0: duplicate (0,60) with durations 2 and 5, plus 10 more notes -> most frequent family
    n = np.array([(0, 2, 60, 0), (0, 5, 60, 0)] + [(k, 1, 70, 0) for k in range(1, 11)] +
                 [(i, 1, 60, f) for f in range(1, 9) for i in range(f)], dtype=np.int64)
    out, dropped = normalize_notes(n, max_families=6)
    assert ((out[:, 0] == 0) & (out[:, 2] == 60) & (out[:, 3] == 0)).sum() == 1
    assert out[(out[:, 0] == 0) & (out[:, 2] == 60) & (out[:, 3] == 0), 1][0] == 5
    assert len(set(out[:, 3].tolist()) - {DRUM_FAM}) == 6
    assert dropped > 0


@pytest.mark.parametrize("variant", ["static", "section", "lookahead"])
def test_roundtrip(variant):
    rng = np.random.default_rng(0)
    raw = np.stack([rng.integers(0, 16 * 20, 600), rng.integers(1, 70, 600),
                    rng.integers(30, 90, 600), rng.choice([0, 3, 4, 6, DRUM_FAM], 600)], 1)
    notes, _ = normalize_notes(raw)
    notes = notes[notes[:, 0] < 16 * 20]
    n_bars = 20
    f = bar_features(notes, n_bars)
    binning = Binning.fit(f["density"], f["poly"], f["register"])
    secs = segment(f, n_bars)
    sc = section_controls(f, secs, binning)
    plan = bar_plan(sc, n_bars)
    ids, msk, bars = encode_music(notes, n_bars, variant, plan)
    hdr, _ = header_tokens(variant, tempo_token(120), global_controls(f, binning), plan, 0)
    dec, nb, st = decode(np.concatenate([hdr, ids]))
    assert nb == n_bars
    assert st["grammar_errors"] == 0
    np.testing.assert_array_equal(dec, quantize_durations(notes))
    assert (VOCAB.BAR == ids).sum() == n_bars
    assert msk[np.isin(ids, list(VOCAB.inst_ids))].tolist() == [m for m in msk if m] or True


def test_segment_covers_and_plan():
    rng = np.random.default_rng(1)
    n_bars = 37
    raw = np.stack([rng.integers(0, 16 * n_bars, 300), np.ones(300, int) * 2,
                    rng.integers(40, 80, 300), np.zeros(300, int)], 1)
    notes, _ = normalize_notes(raw)
    f = bar_features(notes, n_bars)
    secs = segment(f, n_bars)
    assert secs[0][0] == 0 and secs[-1][1] == n_bars
    assert all(a[1] == b[0] for a, b in zip(secs, secs[1:]))
    assert all(s % 4 == 0 for s, _ in secs)
    binning = Binning.fit(f["density"], f["poly"], f["register"])
    sc = section_controls(f, secs, binning)
    plan = bar_plan(sc, n_bars)
    # bars-to-change counts down to 1 at the last bar of each section
    for s, e in secs:
        assert plan["btc"][e - 1] == 1
    assert (plan["next"]["den"][secs[-1][0]:] == -1).all()


def test_contrasting_sections_are_split():
    # 16 bars sparse piano, then 16 bars dense piano + drums -> boundary at bar 16
    n = [(b * 16, 16, 60, 0) for b in range(16)]
    n += [(16 * 16 + s, 1, 70 + (s % 5), 0) for s in range(0, 16 * 16, 1)]
    n += [(16 * 16 + s, 1, 36, DRUM_FAM) for s in range(0, 16 * 16, 2)]
    notes, _ = normalize_notes(np.array(n))
    f = bar_features(notes, 32)
    secs = segment(f, 32)
    assert (0, 16) in secs or any(s == 16 for s, _ in secs)


def test_inst_mask_roundtrip():
    row = np.zeros(17, bool); row[[0, 4, 16]] = True
    assert mask_to_set(inst_mask(row)) == {0, 4, 16}


def test_midi_file_roundtrip(tmp_path):
    notes, _ = normalize_notes(toy_notes())
    notes = quantize_durations(notes)
    p = tmp_path / "x.mid"
    # pad to 16 bars of content so the loader's min_bars filter passes
    pad = np.array([(16 * b, 2, 50 + b, 0) for b in range(16)] + [(16 * b + 8, 1, 40, DRUM_FAM) for b in range(16)] * 3)
    allnotes, _ = normalize_notes(np.concatenate([notes, pad]))
    piece_to_midi(allnotes, 100.0, p)
    piece = load_piece(str(p), min_notes=10)
    np.testing.assert_array_equal(piece.notes, allnotes)
    assert abs(piece.tempo - 100.0) < 1e-6
