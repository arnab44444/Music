"""External baseline (FIGARO), step 2 of 3. Run with FIGARO's own environment:
    E:/music/external/figaro/.venv/Scripts/python.exe figaro_generate.py --work .../cases

For each item of targets.json: take FIGARO's expert description of the source excerpt
(InputRepresentation.get_description, unchanged code), replace per bar the Note Density, Mean
Pitch (unless NA) and Instrument tokens by the plan targets, keep everything else (time
signature, mean velocity, mean duration, chords), and sample 32 bars with figaro-expert.

Decoding: FIGARO's own sampling loop (Seq2SeqModule.sample: temperature 0.8, full softmax,
description scrolling) re-implemented here with ONE change, the protocol applied to our models
too: EOS is not allowed before the plan's last bar (counted as eos_suppressed); generation stops
when bar n_bars+1 starts. Output: <work>/gen/<id>.mid and <work>/gen_stats.json.
"""
import argparse
import json
import os
import sys
import time

FIG = "E:/music/external/figaro/src"
sys.path.insert(0, FIG)
os.chdir(FIG)  # FIGARO resolves some paths relative to src

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import pretty_midi  # noqa: E402

from constants import BAR_KEY, BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, POSITION_KEY  # noqa: E402
from generate import load_model  # noqa: E402
from input_representation import InputRepresentation, remi2midi  # noqa: E402
from vocab import DescriptionVocab  # noqa: E402

DESC = DescriptionVocab()


def inst_token(f):
    return "Instrument_drum" if f == 16 else f"Instrument_{pretty_midi.program_to_instrument_name(8 * f)}"


def edited_description(src_desc, item, no_chords=False):
    """Split the source description per bar and apply the plan targets (revision R4: optionally drop chords)."""
    bars, cur = [], None
    for tok in src_desc:
        if tok.startswith(f"{BAR_KEY}_"):
            cur = []
            bars.append(cur)
        elif cur is not None:
            cur.append(tok)
    n = item["n_bars"]
    while len(bars) < n:  # trailing empty bars of the excerpt: copy the last bar's context
        bars.append([t for t in (bars[-1] if bars else []) if not t.startswith("Instrument_")])
    out = []
    for b in range(n):
        tg = item["bars"][b]
        toks = bars[b]
        ts = [t for t in toks if t.startswith("Time Signature_")] or ["Time Signature_4/4"]
        vel = [t for t in toks if t.startswith("Mean Velocity_")] or ["Mean Velocity_0"]
        pit = [t for t in toks if t.startswith("Mean Pitch_")] or ["Mean Pitch_0"]
        dur = [t for t in toks if t.startswith("Mean Duration_")] or ["Mean Duration_0"]
        chords = [] if no_chords else [t for t in toks if t.startswith("Chord_")]
        if tg["pitch"] is not None:
            pit = [f"Mean Pitch_{tg['pitch']}"]
        inst = [] if tg["empty"] else [inst_token(f) for f in tg["fams"]]
        out += [f"{BAR_KEY}_{b + 1}", ts[0], f"Note Density_{tg['density']}", vel[0], pit[0], dur[0]] + inst + chords
    return out


@torch.no_grad()
def sample(model, desc_ids, desc_bar_ids, n_bars, max_length, temp=0.8):
    """Seq2SeqModule.sample with EOS masked until n_bars bars have been generated."""
    dev = model.device
    voc = model.vocab
    pad_id, eos_id, bos_id = voc.to_i(PAD_TOKEN), voc.to_i(EOS_TOKEN), voc.to_i(BOS_TOKEN)
    B = desc_ids.size(0)
    x = torch.full((B, 1), bos_id, dtype=torch.long)
    bar_ids = torch.zeros(B, 1, dtype=torch.int)
    position_ids = torch.zeros(B, 1, dtype=torch.int)
    is_done = torch.zeros(B, dtype=torch.bool)
    eos_supp = torch.zeros(B, dtype=torch.int)
    C = model.context_size
    curr_bars = torch.full((B,), -1)
    enc = None
    for i in range(0, max_length):
        x_ = x[:, -C:].to(dev); bar_ids_ = bar_ids[:, -C:].to(dev); position_ids_ = position_ids[:, -C:].to(dev)
        next_bars = bar_ids_[:, 0].cpu()
        if enc is None or not (next_bars == curr_bars).all():  # description scrolling (as FIGARO)
            curr_bars = next_bars
            z_ = torch.zeros(B, C, dtype=torch.int); d_ = torch.zeros(B, C, dtype=torch.int)
            for j in range(B):
                ind = torch.nonzero(desc_bar_ids[j] == curr_bars[j])
                idx = ind[0, 0] if ind.size(0) > 0 else desc_ids.size(1) - 1
                off = min(C, desc_ids.size(1) - idx)
                z_[j, :off] = desc_ids[j, idx:idx + off]; d_[j, :off] = desc_bar_ids[j, idx:idx + off]
            enc = model.encode(z_.to(dev), d_.to(dev))
        logits = model.decode(x_, bar_ids=bar_ids_, position_ids=position_ids_, encoder_hidden_states=enc)
        logits = logits[:, min(C - 1, i)].float() / temp
        # EOS before the last planned bar is not allowed (same rule as for our models)
        early = (bar_ids[:, -1] < n_bars).to(dev)
        pr = F.softmax(logits, -1)
        tok = torch.multinomial(pr, 1).view(-1)
        hit = early & (tok == eos_id)
        if hit.any():
            eos_supp += hit.cpu().int()
            pr2 = pr.clone(); pr2[:, eos_id] = 0
            tok = torch.where(hit, torch.multinomial(pr2 / pr2.sum(-1, keepdim=True), 1).view(-1), tok)
        tok = tok.cpu()
        tok[is_done] = pad_id  # finished sequences only receive padding (as in FIGARO)
        names = voc.decode(tok)
        nb = torch.tensor([1 if f"{BAR_KEY}_" in t else 0 for t in names], dtype=torch.int)
        nbar = bar_ids[:, -1] + nb
        npos = [f"{POSITION_KEY}_0" if f"{BAR_KEY}_" in t else t for t in names]
        npos = [int(t.split("_")[-1]) if f"{POSITION_KEY}_" in t else None for t in npos]
        npos = torch.tensor([int(p) if q is None else q for p, q in zip(position_ids[:, -1], npos)], dtype=torch.int)
        is_done |= (tok == eos_id) | (nbar >= n_bars + 1)
        x = torch.cat([x, tok.unsqueeze(1)], 1)
        bar_ids = torch.cat([bar_ids, nbar.unsqueeze(1)], 1)
        position_ids = torch.cat([position_ids, npos.unsqueeze(1)], 1)
        if is_done.all():
            break
    return x, eos_supp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--checkpoint", default="E:/music/external/figaro/checkpoints/figaro-expert.ckpt")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--max_length", type=int, default=16000)  # FIGARO default max_iter
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no_chords", action="store_true", help="revision R4: remove the chord tokens of the description")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    model, _ = load_model(a.checkpoint)
    items = json.load(open(os.path.join(a.work, "targets.json")))
    if a.limit:
        items = items[:a.limit]
    gen_dir = os.path.join(a.work, "gen"); os.makedirs(gen_dir, exist_ok=True)
    stats_path = os.path.join(a.work, "gen_stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
    todo = [it for it in items if it["id"] not in stats]
    desc_cache = {}
    print(f"{len(todo)} of {len(items)} items to generate; context {model.context_size}", flush=True)
    for s in range(0, len(todo), a.batch):
        chunk = todo[s:s + a.batch]
        t0 = time.time()
        ids, bids = [], []
        for it in chunk:
            if it["src"] not in desc_cache:
                desc_cache[it["src"]] = InputRepresentation(it["src"], strict=False).get_description()
            d = edited_description(desc_cache[it["src"]], it, a.no_chords)
            enc = DESC.encode([BOS_TOKEN] + d + [EOS_TOKEN])
            assert DESC.to_i("<unk>") not in enc[1:-1], f"unknown description token in {it['id']}: {[t for t, e in zip(d, enc[1:-1]) if e == DESC.to_i('<unk>')][:5]}"
            barflag = [1 if t.startswith(f"{BAR_KEY}_") else 0 for t in d]
            cum = torch.cumsum(torch.tensor(barflag), 0).tolist()
            ids.append(torch.tensor(enc, dtype=torch.int)); bids.append(torch.tensor([0] + cum + [0], dtype=torch.int))
        L = max(len(v) for v in ids)
        pad = DESC.to_i(PAD_TOKEN)
        desc_ids = torch.stack([torch.cat([v, torch.full((L - len(v),), pad, dtype=torch.int)]) for v in ids])
        desc_bar_ids = torch.stack([torch.cat([v, torch.zeros(L - len(v), dtype=torch.int)]) for v in bids])
        x, eos_supp = sample(model, desc_ids, desc_bar_ids, chunk[0]["n_bars"], a.max_length)
        for j, it in enumerate(chunk):
            events = model.vocab.decode(x[j])
            n_bar_tok = sum(1 for e in events if e.startswith(f"{BAR_KEY}_"))
            try:
                pm = remi2midi(events)
                pm.write(os.path.join(gen_dir, f"{it['id']}.mid"))
                ok = True
            except Exception as err:  # noqa: BLE001
                print("remi2midi failed", it["id"], err, flush=True)
                ok = False
            stats[it["id"]] = {"eos_suppressed": int(eos_supp[j]), "n_tokens": len(events), "bar_tokens": n_bar_tok,
                               "midi_ok": ok}
        json.dump(stats, open(stats_path, "w"))
        print(f"{s + len(chunk)}/{len(todo)} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
