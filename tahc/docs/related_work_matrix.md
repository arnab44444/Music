# Related-work positioning matrix (for the manuscript's Related Work and Table 1)

Only facts confirmed from the cited sources are entered; cells marked "?" must be checked in
the full papers before submission (see docs/references_verified.md for bibliographic checks).

| Work | Domain | Time-varying (bar/section) controls | Explicit info about *upcoming* control changes | Evaluates adherence | Evaluates *transition timing* at control boundaries | Controlled conditioning ablation (same backbone/budget) |
|---|---|---|---|---|---|---|
| Mishra & Suma 2026 (base) | symbolic | no (static global prefix) | no | genre/tempo/density rates | no | LSTM vs Transformer, not parameter-matched |
| FIGARO (von Rütte et al., ICLR 2023) | symbolic | yes (per-bar expert/learned descriptions) | descriptions are given for the whole sequence to an encoder (cross-attention), i.e. future bars are visible; not studied as a factor | yes (description fidelity) | no (?) | ablations of description types (?) |
| MMM / MIDI-GPT (Ens & Pasquier 2020; Pasquier et al., AAAI 2025) | symbolic | yes (bar/track attribute controls, infilling) | infilling conditions on surrounding bars | yes (density/polyphony control) | no (?) | ? |
| MuseBarControl (Shu et al., 2024) | symbolic | yes (bar-level prefix prompts) | no (?) | yes (bar-level attribute/chord accuracy) | no (?) | pre-training + counterfactual loss vs fine-tuning |
| MuseMorphose (Wu & Yang, TASLP 2023) | symbolic (piano) | yes (bar-level attributes in a VAE) | no | yes (attribute correlation) | no | ? |
| Anticipatory Music Transformer (Thickstun et al., TMLR 2024) | symbolic | note-level control events interleaved ahead of time | yes, for note events within an anticipation interval | human evaluation of infilling/accompaniment | no | anticipation vs autoregressive |
| MusicSTAR (2026, arXiv:2611.37719); TVC-MusicGen (Interspeech 2025); Music ControlNet (Wu et al.) | audio | yes (section/segment-level or frame-level) | temporal scheduling of section conditions (MusicSTAR) | yes | ? | ? |
| **This work** | symbolic, multi-track | per-bar section controls (in-sequence) | **next-section controls + bars-to-change (lookahead) vs timing-only (btc)** | per-bar and section-level, incl. OOD swap/contrast plans, cross-dataset (POP909) | **yes: pre-boundary leakage, post-boundary realisation, lag; instrument entry/exit timing** | **yes: identical vocabulary, parameters, budget; 3 seeds; 3-4 model sizes** |

Defensible contribution statements (to be phrased cautiously in the paper):
1. A boundary-centred evaluation protocol for plan-conditioned symbolic generation, with
   frozen OOD plan sets and a real-music reference row; released as a reusable benchmark
   (case files, metric code, unit tests).
2. A controlled study separating *what* changes (next-section controls) from *when* it changes
   (bars-to-change), showing a timeliness-versus-anticipation trade-off and a large effect on
   plan-length awareness, rather than uniform gains.
3. A parameter-matched, multi-seed re-examination of the base paper's LSTM "temporal collapse"
   claim, including a faithful re-implementation of its pipeline and a report of which of its
   numbers could not be reproduced and why.
Not claimed: hierarchical / bar-level control as such (prior art above).
