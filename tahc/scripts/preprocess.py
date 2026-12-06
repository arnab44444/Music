"""Stage 1: parse LMD-matched, normalise, compute bar features, assign artist groups.

Outputs (data/processed):
  pieces.pkl     list of dicts {md5, artist, notes, n_bars, tempo, info}
  manifest.csv   one row per unique MIDI file (accepted or rejected + reason)
"""
import argparse
import csv
import json
import os
import pickle
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tahc.midi_io import Reject, load_piece  # noqa: E402


def work(args):
    md5, path = args
    try:
        p = load_piece(path)
        return md5, "ok", {"notes": p.notes, "n_bars": p.n_bars, "tempo": p.tempo, "info": p.info,
                           "hash": p.content_hash()}
    except Reject as r:
        return md5, str(r), None
    except Exception as e:  # unexpected -> record, never silently drop
        return md5, f"error:{type(e).__name__}", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="E:/music/data/raw")
    ap.add_argument("--out", default="E:/music/data/processed")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # md5 -> path (first occurrence) and md5 -> best-matching MSD track
    paths = {}
    for p in (raw / "lmd_matched").rglob("*.mid"):
        paths.setdefault(p.stem, str(p))
    scores = json.load(open(raw / "match_scores.json"))
    best = {}
    for tid, d in scores.items():
        for md5, sc in d.items():
            if md5 not in best or sc > best[md5][1]:
                best[md5] = (tid, sc)
    artist = {}
    with open(raw / "unique_tracks.txt", encoding="utf-8", errors="replace") as f:
        for line in f:
            tid, _, art, title = line.rstrip("\n").split("<SEP>")
            artist[tid] = (art, title)
    items = sorted(paths.items())
    if a.limit:
        items = items[: a.limit]
    print(f"unique md5 files: {len(paths)}; processing {len(items)}", flush=True)

    t0 = time.time()
    results = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(work, items, chunksize=32)):
            results.append(r)
            if (i + 1) % 5000 == 0:
                print(f"{i + 1} done, {time.time() - t0:.0f}s", flush=True)
    reasons = Counter(r[1] for r in results)
    print("status counts:", dict(reasons), flush=True)

    pieces, rows = [], []
    seen_hash = {}
    for md5, status, d in sorted(results, key=lambda r: r[0]):
        tid = best.get(md5, (None, None))[0]
        art, title = artist.get(tid, ("", ""))
        row = {"md5": md5, "msd_track": tid, "artist": art, "title": title, "status": status}
        if d is not None:
            if d["hash"] in seen_hash:
                row["status"] = "duplicate_content"
                row["duplicate_of"] = seen_hash[d["hash"]]
            else:
                seen_hash[d["hash"]] = md5
                row.update(n_bars=d["n_bars"], n_notes=len(d["notes"]), tempo=round(d["tempo"], 2),
                           **{k: v for k, v in d["info"].items()})
                pieces.append({"md5": md5, "artist": art, "title": title, "msd_track": tid,
                               "notes": d["notes"], "n_bars": d["n_bars"], "tempo": d["tempo"],
                               "info": d["info"]})
        rows.append(row)
    keys = sorted({k for r in rows for k in r})
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(out / "pieces.pkl", "wb") as f:
        pickle.dump(pieces, f, protocol=5)
    print("final status:", dict(Counter(r["status"] for r in rows)))
    print(f"accepted unique pieces: {len(pieces)}; artists: {len({p['artist'] for p in pieces})}")


if __name__ == "__main__":
    main()
