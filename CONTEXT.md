# CONTEXT: start here

Handoff document for co-authors and AI assistants who pick up this project.
Last updated: 2026-12-06. Update the "Status" and "Next steps" sections whenever something changes.

## 1. What this project is

**TAHC: transition-aware plan conditioning for symbolic music generation.**
A controlled study of how autoregressive symbolic-music models (Transformer, LSTM) follow a
*time-varying section plan*, and in particular how they behave at *section boundaries*.
Target output: a journal article (venue not chosen yet; see `TAHC_Project_Summary_for_CoAuthors.pdf`).

- Base paper we build on and critique: Mishra & Suma, *Discover Artificial Intelligence* 2026,
  doi:10.1007/s44163-026-02725-8 (PDF kept locally, not in the repo).
- Original plan: `TAHC_Research_Execution_Blueprint.pdf`. We have deliberately narrowed it;
  see `tahc/docs/research_design.md` §3 for what was kept, simplified or deferred, and why.

## 2. Read these, in this order

| File | What it gives you |
|---|---|
| `TAHC_Project_Summary_for_CoAuthors.pdf` | 4-page overview: RQs, method, preliminary results, status |
| `tahc/docs/research_design.md` | Research questions, design decisions, **protocol-change log**, frozen statistics plan |
| `tahc/docs/related_work_matrix.md` | Positioning against prior work and the contribution statements we can defend |
| `tahc/docs/references_verified.md` | **The only references allowed in the manuscript** (bibliographically verified) |
| `tahc/README.md` | Pipeline commands and environment |
| `tahc/outputs/tables/` | Current result tables (`summary_wide.csv`, `paired_tests.csv`, `quality_oa.csv`) |

## 3. Repository layout

```
CONTEXT.md                     this file
tahc/src/tahc/                 library: midi_io, features, plan, tokenizer, model, data, generate, metrics
tahc/scripts/                  pipeline: preprocess -> build_dataset -> leakage_audit -> make_cases
                               -> train / run_queue -> eval_nll / run_eval -> analyze
tahc/scripts/replication/      faithful re-implementation of the base paper's protocol (RQ5)
tahc/tests/                    unit tests (PYTHONPATH=src pytest tests)
tahc/outputs/eval*/            generation-evaluation outputs (per-case and per-transition CSVs)
tahc/outputs/nll/              test NLL per run (+ per-piece CSV keyed by MIDI md5)
tahc/outputs/runs/             run configs and training logs (checkpoints NOT in repo)
tahc/outputs/kaggle_small|kaggle_medium/   small / medium model runs trained on Kaggle
tahc/outputs/logs/             driver and per-run logs
kaggle_stage/                  Kaggle kernel scripts (training + NLL on Kaggle GPUs)
data/dataset/*.json            bins, metadata, leakage audit
data/processed/manifest.csv    every LMD file: md5, split, reject reason
```

## 4. What is NOT in the repo, and how to get it back

Excluded by `.gitignore` because of size or licence:

| Missing | How to regenerate |
|---|---|
| Lakh MIDI, LMD-matched (`data/raw/`) | Download `lmd_matched.tar.gz` + MSD `unique_tracks.txt` from the Lakh MIDI Dataset page (Raffel 2016, CC-BY 4.0) into `data/raw/` |
| POP909 (`data/pop909_raw/`) | Download from the POP909 GitHub repository (MIT licence); used only as a zero-shot test set |
| Tokenised data, pieces, cases (`*.npz`, `*.pkl`) | `preprocess.py` -> `build_dataset.py` -> `build_bar_targets.py` -> `make_cases.py` (+ `make_pop909_cases.py`). Deterministic; splits are checkable against `manifest.csv` |
| Model checkpoints (`*.pt`, ~3 GB) | Retrain with `scripts/train.py` / `run_queue.py`; exact settings are in each `outputs/runs/<run>/config.json` |
| Generated samples (`gen.pkl`) | `scripts/run_eval.py --run <run>` |

Some scripts contain hard-coded Windows paths (`E:/music/...`), e.g. `compress_tokens.py`. Adjust them on another machine.

## 5. Experimental design in one screen

- Data: LMD-matched, 4/4 only, 16th grid, 17 instrument families, velocity dropped, vocabulary 297.
  **Artist-disjoint** train/valid/test split; cross-split duplicates removed.
- Per-bar controls: onset density, polyphony, register, instrument set (objective only; no genre/mood).
  Sections come from deterministic segmentation (median 8 bars). These are attribute sections, not human-annotated form.
- Conditioning variants (identical vocabulary and parameters; only the token stream differs):
  `static` (C0), `section` (C1), `lookahead` (C2: + next-section controls + bars-to-change),
  `btc` (C2a: + bars-to-change only), `lookaheadaux` (C2 + auxiliary per-bar loss; secondary analysis).
- Main models: Transformer 8L/512d, 25.38 M parameters; LSTM 3 layers, 25.37 M (parameter-matched). 3 seeds each.
  Small and medium (10.8 M) Transformers trained on Kaggle for a scaling check.
- Evaluation: gold plans, 3 frozen sets of 256 x 32-bar cases (`real`, `swap`, `contrast`), plus
  secondary sets: 64-bar horizon (`cases_h64`), coarse/fine segmentation, POP909 zero-shot.
- Statistics: bootstrap CIs over cases, paired Wilcoxon + Holm, rank-biserial effect sizes (frozen before main runs).

## 6. Rules and decisions to respect

1. **Do not claim bar-level / hierarchical control as novel.** FIGARO, MMM/MIDI-GPT, MuseBarControl etc. already do it.
   The contribution is transition behaviour, its evaluation, and the controlled comparison.
2. **Cite only from `tahc/docs/references_verified.md`.** Add a reference there only after checking it against a publisher or indexing page.
3. **Every protocol change goes in the log** in `research_design.md` §5b and is disclosed in the paper.
   Analyses added after seeing results are labelled secondary.
4. **Generation is always evaluated locally** with one decoding protocol, also for Kaggle-trained models.
   EOS is masked before the plan's last bar for all models; the early-EOS rate is its own metric.
5. **No human listening study** until the computational research is complete and the project lead explicitly asks for one.
6. Do not commit raw MIDI, tokenised data, or checkpoints (licence and size).
7. Results in the summary PDF are **preliminary**. Always re-read `outputs/tables/` for current numbers.

## 7. Status (2026-12-06)

| Item | Status |
|---|---|
| Data pipeline, splits, leakage audit, frozen test cases, metrics, stats code, unit tests | Done |
| Transformer C0 / C1 / C2, 3 seeds: train + NLL + generation eval | Done |
| LSTM static, 3 seeds | Trained and evaluated (seed 2 just finished; re-run `analyze.py` to include it) |
| C2a `btc` ablation | Seed 0 done; seed 1 training **failed (exit 1, check its log)**; seed 2 training |
| Small / medium Transformers (Kaggle) | Trained + NLL; local generation eval partly done |
| `lookaheadaux` (auxiliary loss), base-paper replication (RQ5) | Kaggle kernels prepared (`kernel_tahc-medium-aux`, `kernel_tahc-repl-*`); results not yet in `outputs/` |
| Secondary test sets (h64, segmentation, POP909) | Cases built; real-music reference rows done; model evaluations pending |
| Manuscript | Not started |

## 8. Main findings so far (preliminary)

- C1 vs C0: large, significant gains in adherence and transition sharpness. The static model barely changes at boundaries.
- C2 vs C1: **not** sharper. It anticipates changes earlier, improves instrument entry/exit, and almost removes early EOS.
  This is the most interesting result and probably the paper's story (a trade-off between timeliness and anticipation).
- No measurable cost in test NLL across variants.
- Parameter-matched LSTM: no "temporal collapse", but much worse modelling (NLL 0.96 vs 0.48) and poor plan following.

## 9. Next steps

1. Fix and re-run `btc` seed 1; finish seed 2; re-run `analyze.py`.
2. Collect Kaggle outputs for `lookaheadaux` and the replication; evaluate them locally.
3. Evaluate the main models on h64, segmentation variants and POP909.
4. Freeze the tables, then start the manuscript (structure follows `research_design.md` RQ1–RQ5).
5. Co-authors: choose the target journal (see §9 of the summary PDF).

## 10. Environment

Windows 11, Python 3.14, PyTorch 2.14 (CUDA 12.6), symusic 0.6.0, NumPy 2.5, SciPy 1.18;
RTX 3060 12 GB, bf16. Kaggle: T4, fp16. Tests: `cd tahc && PYTHONPATH=src pytest tests`.
