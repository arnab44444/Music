import numpy as np
import torch

from tahc.model import ModelConfig, build_model
from tahc.tokenizer import VOCAB


def _inputs(T, B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, len(VOCAB), (B, T), generator=g)
    inst = torch.randint(0, 2 ** 17, (B, T), generator=g, dtype=torch.int64).to(torch.int32)
    return ids, inst


def test_transformer_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = build_model(ModelConfig(vocab=len(VOCAB), d_model=64, n_layers=2, n_heads=4, d_ff=128,
                                dropout=0.0, max_len=64)).eval()
    ids, inst = _inputs(40)
    full = m(ids, inst)
    caches = m.new_cache(2, "cpu", torch.float32)
    out = [m(ids[:, :10], inst[:, :10], caches=caches, t0=0)]
    for t in range(10, 40):
        out.append(m(ids[:, t:t + 1], inst[:, t:t + 1], caches=caches, t0=t))
    inc = torch.cat(out, 1)
    assert torch.allclose(full, inc, atol=1e-4), (full - inc).abs().max()


def test_lstm_state_matches_full_forward():
    torch.manual_seed(0)
    m = build_model(ModelConfig(vocab=len(VOCAB), d_model=64, dropout=0.0, arch="lstm",
                                lstm_hidden=96, lstm_layers=2)).eval()
    ids, inst = _inputs(30)
    full = m(ids, inst)
    caches = m.new_cache(2, "cpu", torch.float32)
    out = [m(ids[:, :5], inst[:, :5], caches=caches, t0=0)]
    for t in range(5, 30):
        out.append(m(ids[:, t:t + 1], inst[:, t:t + 1], caches=caches, t0=t))
    assert torch.allclose(full, torch.cat(out, 1), atol=1e-5)


def test_causality():
    torch.manual_seed(0)
    m = build_model(ModelConfig(vocab=len(VOCAB), d_model=64, n_layers=2, n_heads=4, d_ff=128,
                                dropout=0.0, max_len=64)).eval()
    ids, inst = _inputs(20)
    a = m(ids, inst)
    ids2 = ids.clone(); ids2[:, 15:] = 5
    b = m(ids2, inst)
    assert torch.allclose(a[:, :15], b[:, :15], atol=1e-5)
    assert not torch.allclose(a[:, 15:], b[:, 15:])


def test_inst_multihot_changes_embedding():
    m = build_model(ModelConfig(vocab=len(VOCAB), d_model=32, n_layers=1, n_heads=2, d_ff=64, dropout=0.0)).eval()
    ids = torch.full((1, 1), VOCAB.stoi["C_Inst"])
    e0 = m.emb(ids, torch.tensor([[0]], dtype=torch.int32))
    e1 = m.emb(ids, torch.tensor([[1 | (1 << 16)]], dtype=torch.int32))
    assert torch.allclose(e1 - e0, (m.emb.fam[0] + m.emb.fam[16])[None, None], atol=1e-6)
