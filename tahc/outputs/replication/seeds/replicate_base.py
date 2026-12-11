"""Faithful replication of the base paper's training / generation protocol (RQ5), self-contained.

Protocol (Mishra & Suma 2026, Sec. 3.6, 3.7, 4.1, 4.3): 150-token windows; stage 1 = 10 epochs
on the base vocabulary (206 tokens, no conditioning); vocabulary expansion by copying the
embedding / output weights; stage 2 = 5 epochs with the [GENRE][TEMPO][DENSITY] prefix on every
window; Adam (lr 1e-3), batch 64, 80/20 split; LSTM 2x256 (~1.1 M) vs decoder-only Transformer
4 layers x 8 heads (~2.5 M); multinomial sampling, T = 0.8, rolling 150-token context with the
prefix re-injected. Choices the paper leaves open are fixed here and reported: random-offset
windows (an epoch = total_tokens / (150 * 64) steps), genre-balanced window sampling in stage 2,
gradient clipping 1.0, fp16 autocast on T4, dropout 0.1, 600 generated tokens per sample.

Metrics: note density (notes/s) and polyphony rate (% of 50-ms frames with >= 2 sounding notes
among frames with >= 1), computed identically for generations and for 600-token excerpts of
artist-disjoint human test pieces; density-adherence rate (DAR) as in the paper. TAR is not
reported: tempo is not identifiable from a seconds-based stream without a beat model.
"""
import argparse
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WIN = 150


class LSTMLM(nn.Module):
    def __init__(self, V, emb=128, hid=256, layers=2, p=0.1):
        super().__init__()
        self.emb = nn.Embedding(V, emb)
        self.rnn = nn.LSTM(emb, hid, layers, batch_first=True, dropout=p)
        self.head = nn.Linear(hid, V)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        y, _ = self.rnn(self.drop(self.emb(x)))
        return self.head(self.drop(y))

    def expand(self, V2):
        _expand_embedding(self, "emb", V2); _expand_linear(self, "head", V2)


class TfLM(nn.Module):
    def __init__(self, V, d=256, layers=4, heads=8, ff=640, p=0.1):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Embedding(WIN, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)

    def forward(self, x):
        T = x.size(1)
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))[None]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
        return self.head(self.ln(self.enc(h, mask=mask, is_causal=True)))

    def expand(self, V2):
        _expand_embedding(self, "emb", V2); _expand_linear(self, "head", V2)


def _expand_embedding(m, name, V2):
    old = getattr(m, name)
    new = nn.Embedding(V2, old.embedding_dim).to(old.weight.device)
    nn.init.normal_(new.weight, std=0.02)
    new.weight.data[:old.num_embeddings] = old.weight.data
    setattr(m, name, new)


def _expand_linear(m, name, V2):
    old = getattr(m, name)
    new = nn.Linear(old.in_features, V2).to(old.weight.device)
    nn.init.normal_(new.weight, std=0.02); nn.init.zeros_(new.bias)
    new.weight.data[:old.out_features] = old.weight.data
    new.bias.data[:old.out_features] = old.bias.data
    setattr(m, name, new)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


class Windows:
    def __init__(self, recs, stoi, with_prefix):
        self.toks = [r["tokens"].astype(np.int64) for r in recs]
        self.prefix = [[stoi[f"GENRE_{r['genre']}"], stoi[f"TEMPO_{r['tempo']}"], stoi[f"DENSITY_{r['density']}"]]
                       for r in recs]
        self.genre = np.array([r["genre"] for r in recs])
        self.lens = np.array([len(t) for t in self.toks])
        self.with_prefix = with_prefix
        self.body = WIN - 3 if with_prefix else WIN
        ok = self.lens > self.body + 1
        self.idx = np.flatnonzero(ok)
        w = self.lens[self.idx].astype(float)
        if with_prefix:  # genre-balanced: each genre gets equal total probability mass
            for g in np.unique(self.genre[self.idx]):
                sel = self.genre[self.idx] == g
                w[sel] = w[sel] / w[sel].sum()
        self.p = w / w.sum()

    def batch(self, rng, B):
        ii = rng.choice(self.idx, size=B, p=self.p)
        out = np.zeros((B, WIN + 1), np.int64)
        for b, i in enumerate(ii):
            s = rng.integers(0, self.lens[i] - self.body - 1)
            seg = self.toks[i][s:s + self.body + 1]
            out[b] = np.concatenate([self.prefix[i], seg]) if self.with_prefix else seg
        return out

    def tokens(self):
        return int(self.lens.sum())


def run_stage(model, data, val, epochs, args, rng, log, stage, dev, scaler):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    steps_per_epoch = max(1, data.tokens() // (WIN * 64)) if not args.smoke else 20
    vrng = np.random.default_rng(1234)
    vb = [torch.from_numpy(val.batch(vrng, 64)).to(dev) for _ in range(20 if not args.smoke else 2)]
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for _ in range(steps_per_epoch):
            b = torch.from_numpy(data.batch(rng, 64)).to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(b[:, :-1])
                tgt = b[:, 1:].clone()
                if data.with_prefix:
                    tgt[:, :2] = -100  # prefix tokens are given, not predicted
                loss = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        model.eval()
        tot = n = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for b in vb:
                lg = model(b[:, :-1]).float()
                tgt = b[:, 1:].clone()
                if val.with_prefix:
                    tgt[:, :2] = -100
                tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100,
                                       reduction="sum").item()
                n += (tgt != -100).sum().item()
        rec = {"stage": stage, "epoch": ep + 1, "val_ce": tot / n, "steps": steps_per_epoch, "sec": time.time() - t0}
        log.append(rec); print(json.dumps(rec), flush=True)


def decode(tokens, itos):
    """Seconds-based event stream -> notes (onset, end, pitch); malformed events skipped."""
    t, notes, pend = 0.0, [], None
    for k in tokens:
        name = itos[int(k)]
        kind, val = name.split("_", 1)
        if kind == "W":
            t += float(val); pend = None
        elif kind == "P":
            pend = int(val)
        elif kind == "D" and pend is not None:
            notes.append((t, t + float(val), pend)); pend = None
    return np.array(notes, float).reshape(-1, 3)


def stats(notes):
    if len(notes) < 2:
        return {"nps": float("nan"), "poly": float("nan")}
    start, end = notes[:, 0].min(), notes[:, 1].max()
    dur = max(end - start, 1e-3)
    fr = np.zeros(int(math.ceil(dur / 0.05)) + 1, int)
    for o, e, _ in notes:
        a, b = int((o - start) / 0.05), max(int((e - start) / 0.05), int((o - start) / 0.05) + 1)
        fr[a:b] += 1
    act = fr > 0
    return {"nps": len(notes) / dur, "poly": float((fr[act] >= 2).mean() * 100)}


def density_class(nps):
    return "LOW" if nps < 4 else ("MID" if nps <= 8 else "HIGH")


@torch.no_grad()
def generate(model, prefixes, n_tokens, dev, temp=0.8, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    B = len(prefixes)
    pre = torch.tensor(prefixes, device=dev)
    body = torch.zeros((B, 0), dtype=torch.long, device=dev)
    model.eval()
    for _ in range(n_tokens):
        ctx = torch.cat([pre, body[:, -(WIN - 3):]], 1)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(ctx)[:, -1].float() / temp
        nxt = torch.multinomial(torch.softmax(lg, -1), 1, generator=g)
        body = torch.cat([body, nxt], 1)
    return body.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", choices=["lstm", "transformer"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    args = a
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = "cuda"
    D = pickle.load(open(a.data, "rb"))
    vocab, base_V = D["vocab"], D["base_vocab"]
    stoi = {t: i for i, t in enumerate(vocab)}
    recs = D["train"]
    perm = np.random.default_rng(0).permutation(len(recs))  # fixed 80/20 split (same for all runs)
    ntr = int(0.8 * len(recs))
    tr = [recs[i] for i in perm[:ntr]]; va = [recs[i] for i in perm[ntr:]]
    model = (LSTMLM(base_V) if a.arch == "lstm" else TfLM(base_V)).to(dev)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = [{"params_stage1": n_params(model)}]
    scaler = torch.amp.GradScaler("cuda")
    run_stage(model, Windows(tr, stoi, False), Windows(va, stoi, False), 10 if not a.smoke else 1, args, rng, log, 1, dev, scaler)
    model.expand(len(vocab))
    log.append({"params_stage2": n_params(model)})
    run_stage(model, Windows(tr, stoi, True), Windows(va, stoi, True), 5 if not a.smoke else 1, args, rng, log, 2, dev, scaler)
    torch.save(model.state_dict(), out / "model.pt")
    # generation: 5 genres x 3 tempo x 3 density x 4 samples
    conds = [(g, t, d) for g in ["ELECTRONIC", "CLASSICAL", "JAZZ", "ROCK", "POP"]
             for t in ["SLOW", "MID", "FAST"] for d in ["LOW", "MID", "HIGH"] for _ in range(4)]
    prefixes = [[stoi[f"GENRE_{g}"], stoi[f"TEMPO_{t}"], stoi[f"DENSITY_{d}"]] for g, t, d in conds]
    n_tok = 600 if not a.smoke else 30
    gen = generate(model, prefixes, n_tok, dev, seed=a.seed)
    rows = []
    for (g, t, d), toks in zip(conds, gen):
        s = stats(decode(toks, vocab))
        rows.append({"genre": g, "tempo": t, "density": d, **s,
                     "dar": float(density_class(s["nps"]) == d) if np.isfinite(s["nps"]) else 0.0})
    # human baseline: 600-token excerpts of artist-disjoint test pieces, up to 50 per genre
    hrng = np.random.default_rng(7)
    human = []
    for g in ["ELECTRONIC", "CLASSICAL", "JAZZ", "ROCK", "POP"]:
        cand = [r for r in D["test"] if r["genre"] == g and len(r["tokens"]) > 700]
        for i in hrng.permutation(len(cand))[:50]:
            r = cand[i]
            s0 = int(hrng.integers(0, len(r["tokens"]) - 600))
            human.append({"genre": g, **stats(decode(r["tokens"][s0:s0 + 600], vocab))})
    json.dump({"log": log, "generated": rows, "human": human, "arch": a.arch, "seed": a.seed,
               "device": torch.cuda.get_device_name(0)}, open(out / "results.json", "w"), indent=1)
    gm = {k: float(np.nanmean([r[k] for r in rows])) for k in ["nps", "poly", "dar"]}
    hm = {k: float(np.nanmean([r[k] for r in human])) for k in ["nps", "poly"]}
    print("GENERATED", json.dumps(gm), "HUMAN", json.dumps(hm), flush=True)


if __name__ == "__main__":
    main()
