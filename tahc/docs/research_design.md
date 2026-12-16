# Research design: transition-aware plan conditioning for symbolic music generation

Status: living document. Last revised 2026-12-05. Every claim here must be traceable to
code, data, or a cited source. Results are NOT reported here until they exist in `outputs/`.

## 1. Provenance of ideas

| Source | Idea | Status in this project |
|---|---|---|
| Base paper (Mishra & Suma, Discover AI 2026, doi:10.1007/s44163-026-02725-8) | Regex prompt -> static [GENRE][TEMPO][DENSITY] prefix; LSTM vs Transformer; "temporal collapse" of LSTM | Static prefix kept as baseline C0; LSTM-vs-Transformer claim re-tested under parameter matching (secondary study). Genre labels dropped. |
| Blueprint (TAHC, 22 Nov 2026) | Global/section/transition control; aux per-bar heads; validator+repair; gated cross-attention memories | Core question (following *time-varying* plans and their *transitions*) kept. Architecture simplified (see 4). Repair loop and cross-attention deferred. |
| Literature check (this project) | FIGARO (ICLR 2023), MMM / MIDI-GPT (AAAI 2025), MuseBarControl (2024), MuseMorphose (2023), Anticipatory Music Transformer (TMLR 2024) already provide bar-level or time-localised controls | "Hierarchical / bar-level control exists" is NOT claimed as novel. Contribution narrowed to transition behaviour and its evaluation. |
| New in this project | (i) lookahead control tokens (next-section controls + bars-to-change) in-sequence; (ii) boundary-centred transition metrics (pre-boundary leakage, post-boundary realisation, lag); (iii) frozen OOD plan sets (swap, contrast); (iv) parameter-matched, multi-seed re-test of the base paper's LSTM claim | To be evaluated; novelty statements will be phrased against the works above. |

## 2. Critical assessment of the base paper (what we must not repeat)

1. Single training run, no seeds, no confidence intervals, no statistical tests.
2. LSTM (1.08 M) vs Transformer (2.47 M) are not parameter-matched; the LSTM had *lower*
   validation loss yet "collapsed" (47.3 notes/s) - this pattern is more consistent with a
   decoding/tokenisation artefact than an architectural property, and is not diagnosed.
3. Genre labels are instrument heuristics; GAR is measured with "an independent genre
   classifier based on musical characteristics" that is not specified - risk of circularity.
4. Tempo adherence is measured from note timing of a token stream whose wait tokens are in
   seconds - tempo is not identifiable from such a stream without a beat model.
5. 150-token context; data and code not released ("Code availability: Not applicable").
6. Only global, static conditioning; parser cannot handle negation/conflicts.
Consequences for us: matched baselines, >= 3 seeds, released code, frozen metrics,
objectively measurable controls only, artist-disjoint splits.

## 3. Critical assessment of the blueprint

Strengths: correct emphasis on matched baselines, ablations, leakage control, separating
parser from generator, honest reporting. Weaknesses / risks:
- Scope (parser + 3 memories + gated cross-attn + 5 aux losses + repair loop + human study)
  is too large for one paper on a single consumer GPU; many components would be untested.
- Auxiliary heads predicting the *input* controls are near-trivial when the controls are
  already given as input; their benefit is not well motivated.
- Human section-boundary data (Barwise dataset) license/compatibility unverified.
- A validator/repair loop measures and fixes outputs post hoc; it would confound the
  architecture comparison and is deferred.
- Natural-language parsing is orthogonal to the architecture question (blueprint itself
  says so); it is kept out of the main experiments (gold plans only).

## 4. Final research questions

- RQ1: Does time-varying section-level plan conditioning (C1) improve bar-level adherence
  over a static global prefix (C0), at equal backbone and budget?
- RQ2: Does exposing the *upcoming* section's controls and the distance to the boundary
  (C2, "lookahead") improve transition behaviour (sharper, better-timed changes, less lag)
  relative to C1, and does it cause premature changes?
- RQ3: Do the effects hold on out-of-distribution plans (swapped and contrast plans)?
- RQ4: Do these conditioning changes cost musical quality (test NLL on music tokens,
  distributional similarity to real music)?
- RQ5 (replication): Under parameter matching and identical decoding, does an LSTM exhibit
  the "temporal collapse" reported by the base paper?

## 5. Design decisions and justification

- Data: Lakh MIDI, LMD-matched subset (45,129 unique files) because each file is linked to
  an MSD track -> artist metadata enables artist-disjoint splits (prevents the same song /
  arrangement family leaking across splits). 4/4 only (16th grid), content-hash dedup.
- Representation: bar-structured multi-track events, family-level instruments (17),
  velocity dropped (LMD velocities are inconsistent; reduces tokens ~25%).
- Controls: only objectively measurable attributes (onset density, polyphony, register,
  instrument set); tempo appears as a header token but is not an adherence target because
  it is trivially satisfied by copying. Genre/mood excluded (unreliable labels).
- Sections: deterministic DP segmentation on a 4-bar grid with fixed transforms; penalty
  calibrated on training data to a median section length of ~8 bars. Sections are therefore
  "attribute sections", not human-annotated formal sections (stated as a limitation).
- Variants share vocabulary and parameters exactly; only the token stream differs.
- Same training budget (steps x batch x context) for all runs; 3 seeds per configuration.
- Evaluation on gold plans (no parser) to isolate the generator.

## 5b. Protocol changes log (disclosed in the paper)

- 2026-12-06: Early-EOS handling. After the first two evaluations (C0, C1 seed 0) the C1 model
  emitted EOS before the planned 32 bars in 31 % (swap) / 18 % (contrast) / 10 % (real) of
  cases vs ~4-5 % for C0; the truncated bars were scored as empty, conflating length failure
  with attribute adherence. Change: EOS is disallowed before the plan's final bar for ALL
  models (sampled EOS is counted as `eos_suppressed` and re-drawn with EOS masked). All
  generation evaluations were re-run under this rule; the first-protocol outputs are kept in
  `outputs/eval_v1_no_eos_mask/` and the early-EOS rate is reported as a separate metric.
- 2026-12-06: Small-model (Kaggle, T4 fp16) study: generation evaluation for all small models
  is run locally (RTX 3060, bf16 inference) so that decoding protocol and hardware are
  identical across variants; Kaggle is used for training and test NLL only.

- 2026-12-06 (after the 3-seed C0/C1/C2 results were available): added two pre-specified
  follow-ups from the blueprint. (a) Auxiliary per-bar loss (blueprint B4): from the hidden
  state closing bar b's control block, predict the realised density/polyphony/register bins and
  instrument set of bar b; bars within 2 bars of a boundary weighted x3; weight lambda = 0.1
  fixed a priori (no tuning). Variant name `lookaheadaux`. (b) Horizon test (blueprint E3):
  128 artist-distinct 64-bar test excerpts (`cases_h64.pkl`, seed 2027), real plans only.
  Because these were added after seeing results, they are reported as secondary analyses.

- 2026-12-08: Large-model lookahead s0 (59M) crashed at step ~5800 when drive E: filled up; the
  driver then evaluated the early best.pt (step 4000). That evaluation was stopped and deleted
  before completion; the run was resumed exactly from resume.pt (step 4000) and completed.
  Driver and run_queue now evaluate only runs with done.json.
- 2026-12-08 (after all main results were available; written BEFORE any of the following was
  trained). Three follow-up variants targeting weaknesses observed in the main study. They are
  post hoc and reported as secondary/exploratory, with all original results unchanged.
  Design choices below are fixed now and will not be tuned on test data.
  (a) `gated` lookahead (motivated by C2's premature instrument entries, entry_early +0.095):
      identical to C2 except that the next-section controls are revealed only when the change
      is <= GATE = 2 bars away; otherwise the N block repeats the current controls and BTC is
      BTC_3 ("more than 2 bars"). GATE = 2 chosen a priori (the same 2-bar boundary window as
      the transition metrics and the aux-loss weighting). Same vocabulary, block length (9) and
      parameters as C2.
  (b) `fullplan` (reviewer question "why not show the whole plan", FIGARO-like): per-bar block =
      C block + BTC; the header lists the remaining plan from the section of the window's first
      bar, FP_K = 8 entries of (N_Inst N_Den N_Poly N_Reg BTC_len) padded with END entries
      (section length clipped at 9 bars). Header 42 tokens (body context 983 vs 1013-1019
      tokens for the other variants; noted as a minor confound for NLL).
  (c) Classifier-free guidance on the plan (`lookaheadcfg`), motivated by weak adherence on
      contrast/swap plans: C2 trained with control dropout p = 0.1 (per window, all control
      tokens replaced by PAD, Tempo kept; p fixed a priori, the common CFG default). Sampling:
      logits = l_uncond + w (l_cond - l_uncond). w is selected ONLY on validation cases
      (`cases_valid.pkl`: 128 artist-distinct 32-bar excerpts per set from the validation
      split, seed 2026) using seed-0 weights, grid w in {1, 1.5, 2, 3}, criterion = mean over
      {real, swap, contrast} of mean(den_acc1, poly_acc1, reg_acc1, inst_f1), ties within 0.005
      -> smaller w (scripts/cfg_select.py). The chosen w* is then applied once to all three
      seeds on the test cases; w = 1 (no guidance) is also reported, so the effect of dropout
      training and of guidance are separated.
  All three: 25.4M Transformer, 20k steps, seeds 0-2, trained locally (RTX 3060, bf16) like the
  main 25M runs; evaluated on the same frozen test cases.
  Also added: large (59M) seed 1 for static/section/lookahead (Kaggle T4, fp16; seed 0 was
  trained locally in bf16 - hardware differs between seeds, disclosed) and replication seeds 1-2.

- 2026-12-10: CONFIRMATORY re-test of the post-hoc follow-ups (written before the confirmation
  cases were generated or any model was run on them). Because `gated`, `fullplan` and CFG were
  designed after the main results and first evaluated on the main test cases, their effects are
  re-tested on a fresh, never-used case set: `cases_confirm.pkl` (scripts/make_cases.py,
  seed 3031, test split, 256 artist-distinct 32-bar excerpts, excluding every piece used in
  `cases.pkl`; swap and contrast plans built as before). Models, checkpoints and w* = 2 are
  frozen. Each statistic: per case, metric averaged over seeds 0-2; one-sided Wilcoxon
  signed-rank; Holm over the six primary hypotheses; alpha = 0.05. Direction fixed from the
  exploratory results:
    H1 cfg_w2 > lookahead, contrast den_acc1
    H2 cfg_w2 < lookahead, swap inst_forbidden
    H3 cfg_w2 > lookahead, real eos_suppressed   (the cost of guidance)
    H4 gated > lookahead, contrast den_acc1
    H5 fullplan < lookahead, contrast den_acc1
    H6 fullplan > lookahead, real eos_suppressed
  Everything else on this set is reported descriptively. Whatever the outcome, both the
  exploratory and the confirmatory results are reported.

- 2026-12-10: EXTERNAL BASELINE, FIGARO (von Ruette et al., ICLR 2023), public `figaro-expert`
  checkpoint (MIT licence, github.com/dvruette/figaro), run unchanged in its own environment
  (torch 2.1.2, pytorch-lightning 2.1, transformers 4.37). Conditioning: FIGARO's own expert
  description of the source excerpt, with per-bar Note Density, Mean Pitch and Instrument tokens
  replaced by our plan targets (density-bin centre / 48 positions; register-bin centre; family
  -> GM program 8f; scripts/external/figaro_prep.py). Not controllable in FIGARO: polyphony.
  FIGARO additionally receives the excerpt's chords, mean velocity and mean duration (extra
  information our models do not get). Decoding: FIGARO's sampling loop and temperature 0.8, max
  16000 tokens; the only change is the protocol rule applied to all our models (no EOS before
  the plan's last bar). Scored with our metric code. LEAKAGE: FIGARO was trained on LMD-full;
  214/256 of our test pieces (and 207/256 confirmation pieces) are in FIGARO's training split.
  Results are therefore reported (a) on all main test cases (FIGARO advantaged) and (b) on the
  pieces in none of FIGARO's training data: 42 main-test pieces + 49 confirmation pieces
  (confirmation set generated for these pieces only).

- 2026-12-11: FIGARO results logged (outputs/tables/figaro_unseen_tests.csv, 91 unseen pieces,
  two-sided Wilcoxon, Holm over 24 tests). cfg_w2 > FIGARO on contrast den_acc1 (.692 vs .612)
  and swap inst_f1; FIGARO < cfg_w2 on inst_forbidden (real and swap); other differences n.s.
  Plain lookahead < FIGARO on contrast den_acc1.

- 2026-12-12: LISTENING STUDY PRE-REGISTRATION (written before any listener data exists;
  code in tahc/listening/, see its README). Requested by the user after all computational work.
  Stimuli (select_stimuli.py, seed 20261212): only the 91 FIGARO-unseen pieces. Task A (quality,
  MUSHRA-like, no labelled reference): 24 real-set cases x 5 conditions {real excerpt,
  lookahead, cfg_w2, section, figaro}, 8 bars around the first planned section boundary.
  Task B (control audibility): 16 other cases, contrast plan, 8 bars with the planned density
  change (bin 2 <-> 6) in the middle, direction balanced (8 up / 8 down); 4 conditions, Latin
  square over 4 listener groups (each listener hears each case once, each system 4 times).
  2 catch trials (4 bars music + 4 bars silence). One training seed per case drawn at random
  for our systems. All clips canonicalised identically (16th grid, GM program 8 x family,
  velocity 80, case tempo), rendered with MuseScore General SF3 (symusic 0.5.8), -20 LUFS,
  anonymous file names. Listeners: target 40 (simulation power, assumed effects: A3 .97,
  B1 1.0 at N=40), adults, anonymous, no personal data, browser study (site/).
  Each listener: 18 Task-B trials (5-point: second half much sparser .. much busier than the
  first) then 10 random Task-A pages (two 0-100 sliders: overall quality = primary; coherence =
  secondary). Every clip must be heard to the end; every slider moved.
  Exclusions: incomplete, duplicate, or any catch trial rated > -1.
  Analysis (analyze_listening.py): linear mixed model, crossed random intercepts for listener and
  item. Primary Task A (quality, two-sided, Holm over 3): A1 cfg_w2 vs lookahead, A2 cfg_w2 vs
  figaro, A3 lookahead vs section. Task B score = rating x planned direction; primary (Holm over
  2): B1 cfg_w2 > lookahead (one-sided), B2 cfg_w2 vs figaro (two-sided). Sensitivity:
  headphone users only; excluding reported hearing problems. All results reported whatever the
  outcome. Limitations stated in advance: MIDI rendered with one General-MIDI soundfont, family-
  level instruments and fixed velocity remove expressive detail for all systems including the
  real excerpt; FIGARO is disadvantaged on timbre detail it would otherwise produce.
  2026-12-12 (still before any data): interface redesigned; players show an identical neutral
  progress pattern for every clip, NOT the real waveform (a waveform would visually reveal the
  Task-B answer and the silent half of catch trials). Sliders start unset (no default value).

- 2026-12-13: REVISION EXPERIMENTS after an internal Q1-style review of the manuscript draft. Written
  BEFORE any of the runs below was trained, generated or analysed. All are post hoc; R1 has pre-specified
  directional hypotheses, everything else is reported as sensitivity / descriptive. Original results unchanged.
  R1 `btcend` (reviewer M2: is C2's plan-length awareness due to the END marker rather than to the next
     section's content?). Block = C block + N block + BTC (length 9, like C2/gated). The N block repeats the
     current controls (as in `gated` when hidden) in every section except the last, where it is END x4 (as in
     C2). So the model knows when the section changes and whether the current section is the last one, but
     never what the next section contains. 25M Transformer, seeds 0-2, same budget. Evaluated on the main test
     cases. Hypotheses (one-sided Wilcoxon on seed-averaged case values, Holm over the four):
       HR1 btcend < btc, real eos_suppressed      HR2 btcend < btc, swap eos_suppressed
       HR3 btcend < lookahead, real entry_early   HR4 btcend < lookahead, swap entry_early
     The difference btcend - lookahead in eos_suppressed is reported with a 95% CI (no test).
  R2 gate width (reviewer M5): `gated1`, `gated4` = `gated` with the reveal window 1 and 4 bars (BTC token
     "more than G" = BTC_{G+1}); seeds 0-2; descriptive, compared with gated (G = 2) and lookahead.
  R3 CFG robustness (M5): (a) validation grid w in {1, 1.5, 2, 3} for seeds 1 and 2 (generation only) to
     check that w* does not depend on the seed; (b) test-case evaluation at w = 1.5 for seeds 0-2 as a
     lower-cost operating point. Descriptive.
  R4 FIGARO without chords (M6): same 91 unseen pieces, FIGARO's chord tokens removed from the description,
     everything else as before. Descriptive (two-sided Wilcoxon, Holm over the same 24 comparisons).
  R5 analyses of existing outputs: (a) mean differences with 95% bootstrap CIs and TOST equivalence tests for
     the null claims, margins fixed now: +-0.03 for adherence/progress/sharpness metrics, +-0.01 nats for NLL
     (seed-level, Welch); (b) transition results by attribute and by size of the target jump; (c) censoring-
     aware lag: cumulative fraction of transitions realised (p >= .5 for two consecutive bars) by bar b+k,
     k = -2..3; (d) sensitivity excluding cases whose title occurs in the training split; (e) how often
     section-to-section density changes of 4 bins (like the contrast plans) occur in training data.
  Training: local RTX 3060 (bf16) and Kaggle T4 (fp16); the hardware of every run is recorded.
  R6 (added 2026-12-13 ~11:15, after R5(a) showed that the C2 - C1 sharpness CI on real plans,
     [-0.057, 0.029], is wider than the +-0.03 margin, so equivalence was not shown; written BEFORE the runs
     below were trained or evaluated): two extra training seeds (3, 4) for C1 `section` and C2 `lookahead`,
     25M Transformer, same budget, trained on Kaggle T4 (fp16; seeds 0-2 were trained on the RTX 3060, bf16),
     evaluated locally with the same decoding protocol as all other runs. Secondary: the R5(a) difference CIs
     and TOST (same margins) are recomputed on 5-seed case averages and reported next to the 3-seed result;
     the 3-seed confirmatory results are not replaced. Seeds 0-2 vs 3-4 are also compared to show whether the
     hardware change shifts the metrics.
  R7 (added 2026-12-13 ~13:30, before any R6 result and before these runs): hardware replicate. R2 compares
     gated1/gated4 (Kaggle T4, fp16) with gated (RTX 3060, bf16) and R6 mixes the two GPUs within C1/C2. To
     measure what the GPU / precision change alone does, seed 0 of `section`, `lookahead` and `gated` is
     retrained on a Kaggle T4 (fp16) with the identical command, then evaluated locally like every other run.
     Reported: T4 minus RTX 3060 difference per metric (same seed; training is not bit-deterministic, so this
     bounds hardware + run-to-run noise together) next to the seed-to-seed SD of the 3060 runs. Descriptive.
  R8 (added 2026-12-13 ~18:40, after R1/R2 results on the main test cases and BEFORE any generation on the
     confirmation cases for these models): confirmation of R1 and R2 on `cases_confirm.pkl` (the fresh set of
     the original confirmatory study; 256 cases per set). New evaluations: btc, btcend, gated1, gated4, seeds 0-2,
     same decoding protocol; section / lookahead / gated confirmation outputs already exist. Directional
     hypotheses, one-sided Wilcoxon on seed-averaged case values, Holm over the six:
       HC1 btcend < btc, real eos_suppressed        HC2 btcend < btc, swap eos_suppressed
       HC3 btcend < lookahead, real entry_early     HC4 btcend < lookahead, swap entry_early
       HC5 gated1 < gated4, real entry_early        HC6 gated1 < gated4, real tr_pre
     (HC5/HC6: wider gate -> more anticipation; gated1 and gated4 were both trained on Kaggle T4, so this pair is
     hardware-matched.) Descriptive: all metrics for these models on the confirmation cases.
  MANUSCRIPT REVISION (2026-12-16, on the author's request): paper/revision/REVISION_PLAN.md applied to
     paper/tahc_ijmir.tex (backup: paper/revision/pre_revision_backup/). Source tables switched to the tie-fixed
     versions (old ones in outputs/tables_pre_tiefix/); confirm_H1_H6.csv now produced by scripts/confirm_tests.py.
     Revision outputs copied to outputs/revision/; revision scripts read from there (R2 and R3 restricted to seeds
     0-2 after seeds 3-4 of C1/C2 were placed in the same folder). audit_numbers.py and audit_text_numbers.py
     extended to the new rows, column and revision numbers: 0 table mismatches; unmatched text decimals are
     hyperparameters, base-paper / replication values and the w grid only.
  NUMERICAL FIX (2026-12-13, found while reproducing outputs/tables/figaro_unseen_tests.csv): paired case
     differences of seed-averaged values can carry float noise (~1e-16) where the true difference is exactly 0;
     the Wilcoxon test (zero_method "wilcox") then keeps such pairs, and the p-value depends on summation order
     (stored vs. recomputed p differed by up to 0.011). Fix: differences are rounded to 12 decimals before the
     test. Checked on all 266 tests of outputs/tables/paired_tests.csv: no Holm decision changes. The revision
     scripts use the fix; analyze.py and the paper tables are regenerated with it and re-audited.

## 6. Statistics plan (frozen before the main runs)

- Unit of analysis: test case (32-bar plan); metrics averaged within case, then over cases.
- Per configuration: mean over 3 training seeds; 95 % CI by bootstrap over cases
  (10,000 resamples) of the seed-averaged case means.
- Paired comparisons (same cases): Wilcoxon signed-rank on seed-averaged case values,
  Holm correction across the pre-declared family of comparisons, effect size = matched-pairs
  rank-biserial correlation; seed-level spread reported alongside.
