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

## 6. Statistics plan (frozen before the main runs)

- Unit of analysis: test case (32-bar plan); metrics averaged within case, then over cases.
- Per configuration: mean over 3 training seeds; 95 % CI by bootstrap over cases
  (10,000 resamples) of the seed-averaged case means.
- Paired comparisons (same cases): Wilcoxon signed-rank on seed-averaged case values,
  Holm correction across the pre-declared family of comparisons, effect size = matched-pairs
  rank-biserial correlation; seed-level spread reported alongside.
