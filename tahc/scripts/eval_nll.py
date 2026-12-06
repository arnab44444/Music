"""Test-set NLL per music token (every token scored exactly once), with breakdown by the
bar's position relative to section boundaries and by token type.

Music tokens are identical across conditioning variants (only control tokens differ), so
per-music-token NLL is directly comparable across variants.
"""
import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tahc.data import TokenStore  # noqa: E402
from tahc.model import ModelConfig, amp_dtype, build_model  # noqa: E402
from tahc.tokenizer import VOCAB  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs_dir", default="E:/music/tahc/outputs/runs")
    ap.add_argument("--data", default="E:/music/data/dataset")
    ap.add_argument("--out", default="E:/music/tahc/outputs/nll")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    cfgj = json.load(open(Path(a.runs_dir) / a.run / "config.json"))
    variant = cfgj["args"]["variant"]
    ck = torch.load(Path(a.runs_dir) / a.run / "best.pt", map_location="cuda", weights_only=False)
    model = build_model(ModelConfig(**ck["cfg"])).cuda().eval()
    model.load_state_dict(ck["model"])
    L = ck["cfg"]["max_len"]
    st = TokenStore(f"{a.data}/tok_{variant}_test.npz", variant)
    pieces = pickle.load(open(f"{a.data}/pieces_test.pkl", "rb"))
    assert len(pieces) == st.n_pieces
    stride = (L + 1 - st.H) // 2
    kinds = np.array([t.split("_")[0] for t in VOCAB.itos])

    agg = defaultdict(lambda: [0.0, 0])
    per_piece = []
    for i in range(st.n_pieces):
        wins = st.piece_windows(i, L, stride)
        bp = st.bar_pos[st.bar_off[i]:st.bar_off[i + 1]]
        starts = np.array([s["start"] for s in pieces[i]["sections"]])
        ends = np.array([s["end"] for s in pieces[i]["sections"]])
        tot, cnt = 0.0, 0
        for w0 in range(0, len(wins), a.batch):
            chunk = wins[w0:w0 + a.batch]
            x, ins, y, m = [torch.from_numpy(np.stack(z)).cuda() for z in zip(*chunk)]
            with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype()):
                lg = model(x, ins).float()
            nll = F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1), reduction="none").view(y.shape)
            nll, m, y = nll.cpu().numpy(), m.cpu().numpy(), y.cpu().numpy()
            for k in range(len(chunk)):
                widx = w0 + k
                local0 = widx * stride
                sel = np.flatnonzero(m[k])
                body_pos = local0 + sel - (st.H - 1)  # body index of each scored target
                bars = np.searchsorted(bp, body_pos, side="right") - 1
                sec = np.searchsorted(starts, bars, side="right") - 1
                since = bars - starts[sec]               # 0 = first bar of a section
                until = ends[sec] - bars                 # 1 = last bar before next boundary
                first_sec = sec == 0
                v = nll[k, sel]
                tot += v.sum(); cnt += len(v)
                kk = kinds[y[k, sel]]
                for name, mask in [("all", np.ones(len(v), bool))]:
                    agg[name][0] += v[mask].sum(); agg[name][1] += mask.sum()
                for d in range(4):
                    mk = (since == d) & ~first_sec
                    agg[f"since_{d}"][0] += v[mk].sum(); agg[f"since_{d}"][1] += mk.sum()
                for d in range(1, 4):
                    mk = (until == d) & (sec < len(starts) - 1)
                    agg[f"until_{d}"][0] += v[mk].sum(); agg[f"until_{d}"][1] += mk.sum()
                mk = (since >= 4) & (until >= 4)
                agg["interior"][0] += v[mk].sum(); agg["interior"][1] += mk.sum()
                for kind in ["Bar", "Fam", "Pos", "Pitch", "DPitch", "Dur", "EOS"]:
                    mk = kk == kind
                    agg[f"type_{kind}"][0] += v[mk].sum(); agg[f"type_{kind}"][1] += mk.sum()
        per_piece.append({"md5": pieces[i]["md5"], "nll_sum": tot, "n": cnt})
    res = {k: {"nll": s / max(n, 1), "n": int(n)} for k, (s, n) in agg.items()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump({"run": a.run, "variant": variant, "summary": res}, open(out / f"{a.run}.json", "w"), indent=2)
    import pandas as pd
    pd.DataFrame(per_piece).to_csv(out / f"{a.run}_pieces.csv", index=False)
    print(json.dumps({k: round(v["nll"], 4) for k, v in res.items()}))


if __name__ == "__main__":
    main()
