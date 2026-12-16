"""Train one model (architecture x conditioning variant x seed).

Identical optimisation budget for every run: same steps, batch, context, schedule.
Validation loss = mean NLL over music tokens of a fixed set of validation windows.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tahc.data import TokenStore  # noqa: E402
from tahc.model import ModelConfig, amp_dtype, build_model, n_params  # noqa: E402
from tahc.tokenizer import VOCAB  # noqa: E402


def masked_nll(model, x, ins, y, m, return_hidden=False):
    h = model.hidden(x, ins)
    logits = (h @ model.emb.tok.weight.T).float()
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
    m = m.view(-1).float()
    if return_hidden:
        return (loss * m).sum(), m.sum(), h
    return (loss * m).sum(), m.sum()


class AuxHeads(torch.nn.Module):
    """Auxiliary per-bar heads (blueprint B4): from the hidden state at the end of bar b's control
    block, predict the realised density/polyphony/register bins and instrument set of bar b.
    Kept outside the generator so checkpoints and evaluation code are unchanged."""

    def __init__(self, d):
        super().__init__()
        self.den, self.poly, self.reg, self.inst = (torch.nn.Linear(d, 8), torch.nn.Linear(d, 7),
                                                    torch.nn.Linear(d, 7), torch.nn.Linear(d, 17))
        self.register_buffer("bits", 2 ** torch.arange(17, dtype=torch.int32), persistent=False)

    def loss(self, h, den, poly, reg, inst, w):
        sel = den >= 0
        if not sel.any():
            return h.sum() * 0.0
        hs, ws = h[sel].float(), w[sel]
        l = (F.cross_entropy(self.den(hs), den[sel], reduction="none")
             + F.cross_entropy(self.poly(hs), poly[sel], reduction="none")
             + F.cross_entropy(self.reg(hs), reg[sel], reduction="none")
             + F.binary_cross_entropy_with_logits(self.inst(hs), ((inst[sel].unsqueeze(-1) & self.bits) != 0).float(),
                                                  reduction="none").mean(-1))
        return (l * ws).sum() / ws.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["static", "section", "lookahead", "btc", "gated", "fullplan",
                                                                 "gated1", "gated4", "btcend"])
    ap.add_argument("--arch", default="transformer", choices=["transformer", "lstm"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="E:/music/data/dataset")
    ap.add_argument("--out", default="E:/music/tahc/outputs/runs")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_layers", type=int, default=8)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--lstm_hidden", type=int, default=1024)
    ap.add_argument("--lstm_layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--n_val_batches", type=int, default=40)
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient accumulation micro-batches (effective batch = batch * accum)")
    ap.add_argument("--aux_weight", type=float, default=0.0,
                    help="weight of the auxiliary per-bar transition loss (0 = off; fixed a priori, not tuned)")
    ap.add_argument("--cond_drop", type=float, default=0.0,
                    help="probability of replacing all plan control tokens of a training window by PAD "
                         "(classifier-free guidance training; 0 = off; fixed a priori)")
    a = ap.parse_args()

    name = (f"{a.arch}_{a.variant}{'aux' if a.aux_weight > 0 else ''}{'cfg' if a.cond_drop > 0 else ''}"
            f"_s{a.seed}")
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tr = TokenStore(f"{a.data}/tok_{a.variant}_train.npz", a.variant)
    va = TokenStore(f"{a.data}/tok_{a.variant}_valid.npz", a.variant)
    cfg = ModelConfig(vocab=len(VOCAB), d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
                      d_ff=4 * a.d_model, dropout=a.dropout, max_len=a.ctx, arch=a.arch,
                      lstm_hidden=a.lstm_hidden, lstm_layers=a.lstm_layers)
    model = build_model(cfg).to(dev)
    AMP = amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=AMP == torch.float16)
    print(f"{name}: params={n_params(model):,} amp={AMP}", flush=True)

    use_aux = a.aux_weight > 0
    aux = None
    if use_aux:
        tr.attach_aux(f"{a.data}/bar_targets_train.npz")
        aux = AuxHeads(a.d_model).to(dev)
    decay = [p for n_, p in model.named_parameters() if p.dim() >= 2 and "emb" not in n_]
    no_decay = [p for n_, p in model.named_parameters() if not (p.dim() >= 2 and "emb" not in n_)]
    if use_aux:
        decay += [p for p in aux.parameters() if p.dim() >= 2]
        no_decay += [p for p in aux.parameters() if p.dim() < 2]
    all_params = [p for g in (decay, no_decay) for p in g]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    # fixed validation windows (same for every run of the same variant: seed 1234)
    vrng = np.random.default_rng(1234)
    vbatches = [va.sample_batch(vrng, a.batch, a.ctx) for _ in range(a.n_val_batches)]

    def evaluate():
        model.eval()
        tot, cnt = 0.0, 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=AMP):
            for b in vbatches:
                x, ins, y, m = [torch.from_numpy(t).to(dev) for t in b]
                s, c = masked_nll(model, x, ins, y, m)
                tot += s.item(); cnt += c.item()
        model.train()
        return tot / cnt

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip()
    except Exception:
        commit = ""
    json.dump({"args": vars(a), "model": asdict(cfg), "params": n_params(model), "torch": torch.__version__,
               "device": torch.cuda.get_device_name(0), "amp": str(AMP), "commit": commit},
              open(out / "config.json", "w"), indent=2)

    rng = np.random.default_rng(a.seed)
    best = float("inf")
    start_step, elapsed0 = 0, 0.0
    rpath = out / "resume.pt"
    if rpath.exists() and not (out / "done.json").exists():
        # exact resume: model, optimiser, scaler, batch-sampling RNG and torch RNG states
        st = torch.load(rpath, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        if use_aux:
            aux.load_state_dict(st["aux"])
        rng.bit_generator.state = st["np_rng"]
        torch.set_rng_state(st["torch_rng"].cpu()); torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        start_step, best, elapsed0 = st["step"], st["best"], st["elapsed"]
        # drop log lines written after the checkpoint (they will be regenerated)
        lines = [l for l in open(out / "log.jsonl") if json.loads(l)["step"] <= start_step]
        open(out / "log.jsonl", "w").writelines(lines)
        print(f"resumed from step {start_step}", flush=True)
    log = open(out / "log.jsonl", "a")
    t0 = time.time() - elapsed0
    model.train()
    for step in range(start_step, a.steps):
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        opt.zero_grad(set_to_none=True)
        for _micro in range(a.accum):
            batch = [torch.from_numpy(t).to(dev, non_blocking=True) for t in tr.sample_batch(rng, a.batch, a.ctx, use_aux)]
            x, ins, y, m = batch[:4]
            if a.cond_drop > 0:  # drop the whole plan of some windows (controls are never targets)
                drop = torch.from_numpy(rng.random(x.shape[0]) < a.cond_drop).to(dev)[:, None] & (x >= VOCAB.music_end)
                x = x.masked_fill(drop, VOCAB.PAD); ins = ins.masked_fill(drop, 0)
            with torch.autocast("cuda", dtype=AMP):
                if use_aux:
                    s, c, h = masked_nll(model, x, ins, y, m, return_hidden=True)
                    nll = s / c.clamp(min=1)
                    aux_l = aux.loss(h, *batch[4:])
                    loss = nll + a.aux_weight * aux_l
                else:
                    s, c = masked_nll(model, x, ins, y, m)
                    loss = nll = s / c.clamp(min=1)
            scaler.scale(loss / a.accum).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        scaler.step(opt)
        scaler.update()
        if (step + 1) % 200 == 0:
            rec = {"step": step + 1, "loss": nll.item(), "gnorm": gn.item(), "lr": opt.param_groups[0]["lr"],
                   "elapsed": time.time() - t0}
            if use_aux:
                rec["aux_loss"] = aux_l.item()
            log.write(json.dumps(rec) + "\n"); log.flush()
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            vl = evaluate()
            rec = {"step": step + 1, "val_nll": vl, "elapsed": time.time() - t0}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            ck = {"model": model.state_dict(), "cfg": asdict(cfg), "step": step + 1, "val_nll": vl}
            torch.save(ck, out / "last.pt")
            if vl < best:
                best = vl
                torch.save(ck, out / "best.pt")
            st = {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                  "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                  "cuda_rng": torch.cuda.get_rng_state(), "step": step + 1, "best": best,
                  "elapsed": time.time() - t0}
            if use_aux:
                st["aux"] = aux.state_dict()
                torch.save(aux.state_dict(), out / "aux_heads.pt")
            torch.save(st, out / "resume.tmp")
            os.replace(out / "resume.tmp", rpath)  # atomic: never leaves a half-written state
    json.dump({"best_val_nll": best, "train_time_s": time.time() - t0}, open(out / "done.json", "w"))
    if rpath.exists():
        rpath.unlink()  # free ~300 MB once the run is complete


if __name__ == "__main__":
    main()
