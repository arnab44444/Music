# TAHC: transition-aware plan conditioning for symbolic music generation

Research code for a controlled study of how autoregressive symbolic-music models follow
time-varying section plans, and in particular the transitions between sections.
See `docs/research_design.md` for the research questions, provenance of ideas and the
pre-registered statistics plan.

## Pipeline

```
python scripts/preprocess.py            # LMD-matched -> canonical notes (+ manifest.csv with reject reasons)
python scripts/build_dataset.py         # artist-disjoint split, cross-split duplicate removal,
                                        # bins (train only), sections, plans, tokens
python scripts/leakage_audit.py         # title / opening-fingerprint overlap report
python scripts/make_cases.py            # frozen 32-bar test plans: real / swap / contrast
python scripts/run_queue.py --eval --jobs transformer:static:0,...   # train + NLL + generation eval
python scripts/run_eval.py --real_reference                          # real-music reference row
python scripts/analyze.py               # tables with bootstrap CIs, Wilcoxon + Holm
```

Data: Lakh MIDI Dataset v0.1, LMD-matched subset (Raffel 2016), with MSD `unique_tracks.txt`
for artist names. Source MIDI files are not redistributed; md5 identifiers of every file
and its split are in `data/processed/manifest.csv` and the `pieces_*.pkl` records.

## Environment used

Windows 11, Python 3.14.7, PyTorch 2.14.0+cu126, symusic 0.6.0, NumPy 2.5, SciPy 1.18,
single NVIDIA RTX 3060 12 GB, bf16 autocast. Unit tests: `PYTHONPATH=src pytest tests`.

## Conditioning variants (identical vocabulary and parameters)

| id | name | per-bar control tokens |
|---|---|---|
| C0 | static | none (global summary in a header, re-injected in every context window) |
| C1 | section | controls of the current section |
| C2 | lookahead | current + next-section controls + bars-to-change |
| C2a | btc | current section + bars-to-change (ablation: timing only) |
