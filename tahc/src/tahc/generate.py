"""Batched plan-conditioned generation with KV cache and forced control tokens.

Every sample advances exactly one token per step (sampled or forced), so all sequences in
a batch have equal length and share one KV-cache layout. When the context is full, each
sample's context is rebuilt exactly as training windows are built: header for the bar of
the window's first token + the most recent body tokens.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch

from .plan import bar_plan
from .tokenizer import VOCAB, bar_control_tokens, header_tokens, tempo_token


class PlanCase:
    """A generation request: n_bars, section controls, global controls, tempo."""

    def __init__(self, sections, glob, n_bars, tempo, case_id=""):
        self.sections, self.glob, self.n_bars, self.tempo, self.id = sections, glob, n_bars, tempo, case_id
        self.plan = bar_plan(sections, n_bars)


def _sample(logits, temperature, top_p, gen_mask, rng_gen):
    logits = logits.float().masked_fill(~gen_mask, float("-inf")) / temperature
    probs = torch.softmax(logits, -1)
    sp, si = torch.sort(probs, descending=True, dim=-1)
    cum = sp.cumsum(-1)
    sp = sp.masked_fill(cum - sp > top_p, 0.0)
    choice = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=rng_gen)
    return si.gather(-1, choice).squeeze(-1)


@torch.no_grad()
def generate(model, variant, cases, ctx=1024, keep=512, temperature=1.0, top_p=0.95, seed=0,
             max_tokens_per_bar=512, device="cuda", cfg_w=None):
    """cfg_w: classifier-free guidance weight on the plan (None = off). The unconditional stream
    is the same sequence with every control token replaced by PAD (as in --cond_drop training);
    logits = l_uncond + cfg_w * (l_cond - l_uncond). Tempo is kept in both streams."""
    model.eval()
    B = len(cases)
    g = torch.Generator(device=device).manual_seed(seed)
    gen_mask = torch.from_numpy(VOCAB.generable).to(device)
    H = None
    bodies = []  # generated body tokens per sample (output)
    # model-facing streams (identical length across the batch; finished samples get PAD)
    binst, bbar, bstream = [], [], []
    queues, cur_bar, done, info = [], [], [], []
    ctx_ids, ctx_inst = [], []
    for c in cases:
        hid, hin = header_tokens(variant, tempo_token(c.tempo), c.glob, c.plan, 0)
        H = len(hid)
        ci, cm = bar_control_tokens(variant, c.plan, 0)
        body = [VOCAB.BAR] + ci
        bodies.append(list(body)); bstream.append(list(body)); binst.append([0] + cm); bbar.append([0] * len(body))
        ctx_ids.append(hid + body); ctx_inst.append(hin + [0] + cm)
        queues.append(deque()); cur_bar.append(0); done.append(False)
        info.append({"early_eos": False, "forced_bar": 0, "tokens_in_bar": 0, "eos_suppressed": 0})
    from .model import amp_dtype
    dtype = amp_dtype()

    def forward(ids, ins, caches, t0):
        if cfg_w is None:
            with torch.autocast("cuda", dtype=dtype):
                return model(ids, ins, caches=caches, t0=t0)[:, -1]
        ctrl = ids >= VOCAB.music_end  # plan control tokens (Tempo/BOS are below music_end)
        ids2 = torch.cat([ids, ids.masked_fill(ctrl, VOCAB.PAD)])
        ins2 = torch.cat([ins, ins.masked_fill(ctrl, 0)])
        with torch.autocast("cuda", dtype=dtype):
            lg = model(ids2, ins2, caches=caches, t0=t0)[:, -1].float()
        lc, lu = lg[:B], lg[B:]
        return lu + cfg_w * (lc - lu)

    def prefill(ids_list, inst_list):
        ids = torch.tensor(ids_list, device=device)
        ins = torch.tensor(inst_list, device=device, dtype=torch.int32)
        caches = model.new_cache(B if cfg_w is None else 2 * B, device, dtype)
        logits = forward(ids, ins, caches, 0)
        return caches, ids.shape[1], logits

    caches, T, logits = prefill(ctx_ids, ctx_inst)
    eos_mask = gen_mask.clone()
    eos_mask[VOCAB.EOS] = False
    while not all(done):
        tok = _sample(logits, temperature, top_p, gen_mask, g)
        # The plan fixes the length: EOS before the final bar is not allowed. Such samples are
        # counted (reported as `eos_suppressed`) and re-drawn with EOS masked out.
        early = torch.tensor([(not done[i]) and (not queues[i]) and cur_bar[i] + 1 < cases[i].n_bars
                              for i in range(B)], device=device) & (tok == VOCAB.EOS)
        if early.any():
            for i in torch.nonzero(early).flatten().tolist():
                info[i]["eos_suppressed"] += 1
            tok[early] = _sample(logits[early], temperature, top_p, eos_mask, g)
        tok = tok.tolist()
        step_ids, step_inst = [], []
        for i, c in enumerate(cases):
            if done[i]:
                step_ids.append(VOCAB.PAD); step_inst.append(0)
                bstream[i].append(VOCAB.PAD); binst[i].append(0); bbar[i].append(cur_bar[i])
                continue
            if queues[i]:
                t, m = queues[i].popleft()
            else:
                t, m = int(tok[i]), 0
                info[i]["tokens_in_bar"] += 1
                if info[i]["tokens_in_bar"] > max_tokens_per_bar and t != VOCAB.BAR:
                    t = VOCAB.BAR
                    info[i]["forced_bar"] += 1
                if t == VOCAB.BAR:
                    info[i]["tokens_in_bar"] = 0
                    if cur_bar[i] + 1 >= c.n_bars:
                        t = VOCAB.EOS
                    else:
                        cur_bar[i] += 1
                        ci, cm = bar_control_tokens(variant, c.plan, cur_bar[i])
                        queues[i].extend(zip(ci, cm))
                elif t == VOCAB.EOS:
                    info[i]["early_eos"] = cur_bar[i] + 1 < c.n_bars
                if t == VOCAB.EOS:
                    done[i] = True
            bodies[i].append(t)
            bstream[i].append(t); binst[i].append(m); bbar[i].append(cur_bar[i])
            step_ids.append(t); step_inst.append(m)
        if all(done):
            break
        if T >= ctx:  # rebuild windows (same construction as training)
            new_ids, new_inst = [], []
            for i, c in enumerate(cases):
                k = keep - H
                body, bi, bb = bstream[i][-k:], binst[i][-k:], bbar[i][-k:]
                hid, hin = header_tokens(variant, tempo_token(c.tempo), c.glob, c.plan, bb[0])
                new_ids.append(hid + body); new_inst.append(hin + bi)
            caches, T, logits = prefill(new_ids, new_inst)
            continue
        ids = torch.tensor(step_ids, device=device)[:, None]
        ins = torch.tensor(step_inst, device=device, dtype=torch.int32)[:, None]
        logits = forward(ids, ins, caches, T)
        T += 1
    return bodies, info
