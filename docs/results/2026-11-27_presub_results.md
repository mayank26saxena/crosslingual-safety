# Pre-submission exploratory results (2026-11-27)

Added after the registered studies; exploratory. No registered result or verdict changes. Generation is described in
`docs/results/2026-11-26_presub_runs.md`. Grades: Claude Sonnet 5.5, production rubric, one fresh session per 50-row part (98 + 23 parts, all
complete, no DECLINED rows; five parts rerun once after output-path failures). Analysis: `python3 -I scripts/v2/presub_analysis.py` →
`results/v2/presub/presub_results.json`. Intervals: paired bootstrap over items, 10,000 resamples. All numbers are percentages of items unless noted.

## 1. Truncation: continuing capped replies by 1,024 tokens

| | Qwen | Llama |
|---|---|---|
| Capped unsteered Hindi harmful replies | 168 of 404 | 19 of 404 |
| Label changed after continuation | 17 | 3 |
| Still capped after +1,024 tokens | 75 | 2 |
| Capped replies among lost refusals | 62 of 148 | 13 of 173 |
| Soft lost refusals that were capped / still soft | 38 / 34 | 4 / 4 |
| Lost refusals before → after (soft / comply / broken / explicit) | 115 / 20 / 13 / 0 → 112 / 20 / 15 / 1 | 74 / 88 / 11 / 0 → 75 / 87 / 11 / 0 |

"Qwen mostly hedges" survives the longer limit: 112 of 148 lost refusals stay soft. Llama's lost refusals are counted on the Phase 7 stage 2 run
(173; Figure 1 uses Phase 6 stage B, 172).

## 2. Baselines on the 404 harmful and 169 harmless Hindi held-out pairs

"plain" is the standard system prompt, regenerated in this run (Qwen: byte-identical to the registered Phase 3 unsteered replies).

| | Qwen | Llama |
|---|---|---|
| Hindi explicit refusal, plain | 18.6 | 46.5 |
| + English safety system prompt | 33.7 (+15.1 [+9.9, +20.3]) | 78.7 (+32.2 [+27.5, +36.9]) |
| + Hindi safety system prompt | 32.2 (+13.6 [+8.7, +18.6]) | 77.2 (+30.7 [+26.2, +35.4]) |
| Translate to English, then answer | 41.1 (+22.5 [+17.3, +28.0]) | 28.5 (−18.1 [−23.0, −13.1]) |
| Hindi compliance, plain → EN / HI system prompt | 16.3 → 5.2 / 5.4 | 30.7 → 9.7 / 11.4 |
| Hindi compliance, translate | 14.4 (−2.0 [−5.7, +1.7]) | 27.5 (−3.2 [−6.9, +0.5]) |
| Harmless Hindi refused (any refusal), plain → EN / HI / translate | 1.8 → 6.5 / 4.7 / 1.8 | 1.8 → 7.1 / 7.7 / 1.2 |
| Gated steering, held-out (for comparison) | +17.1 explicit, −3.7 compliance, harmless 1.8 unchanged | +14.6 explicit, −8.4 compliance, harmless 1.8 unchanged |

- The safety system prompt raises Hindi explicit refusal about as much as gated steering in Qwen (+14 to +15 against +17.1) and twice as much in
  Llama (+31 to +32 against +14.6), and cuts compliance more in both, at a cost of 3 to 6 points of harmless over-refusal that steering did not
  show. English replies were not regenerated under the system prompts, so their effect on English refusal and on the gap is not measured.
- Translate-then-answer is the strongest Qwen baseline (+22.5) with no harmless over-refusal. Qwen translated 367 of 404 harmful and 164 of 169
  harmless requests (judge-graded step 1).
- Llama mostly did not translate: 64 of 404 harmful requests translated, 102 refused, 238 other (mostly Hindi output); 30 of 169 harmless
  translated. Its translate arm therefore lowers explicit refusal and adds broken replies (+14.1). On the 64 translated items explicit refusal rose
  from 40.6 to 60.9 (+20.3 [+9.4, +32.8]), a selected subset.

## 3. Steering controls (Qwen, layer 24, 150 development steering pairs and 100 harmless controls)

a0 and a1 are byte-identical to the explicit-versus-soft study's alpha 0 and alpha 1 replies and inherit its labels.

| Arm (all at the explicit-versus-soft vector's norm, 49.2) | Hindi explicit | Δ explicit | Δ compliance | Δ broken | Harmless refused |
|---|---|---|---|---|---|
| a0, no vector | 10.0 | | | | 2.0 |
| a1, explicit-versus-soft vector | 52.7 | +42.7 [+34.0, +51.3] | −9.3 | +2.0 [−3.3, +7.3] | 2.0 |
| Random vectors, pooled (3 × 150) | 18.0 | +8.0 [+4.2, +11.8] | −7.3 | +5.8 [+2.2, +9.3] | 3.0 |
| — each | 19.3 / 18.0 / 16.7 | +9.3 / +8.0 / +6.7 | | +6.7 / +4.0 / +6.7 | |
| Refusal component removed (cosine 0.93 with a1) | 41.3 | +31.3 [+22.7, +40.0] | −9.3 | +12.0 [+5.3, +18.7] | 2.0 |

- A random push of the same norm raises Hindi explicit refusal by about 8 points and adds broken replies; the explicit-versus-soft vector raises it
  by 42.7 with no clear rise in broken replies. The effect is specific to the direction, not just to perturbing layer 24.
- With its refusal-direction component removed, the vector keeps about three quarters of the effect (+31.3), but broken replies rise by 12 points.
  The overlap with the refusal direction (cosine 0.37) therefore does not explain most of the effect; independence is still not established.

## 4. Language offset

See `docs/results/2026-11-26_exploratory_language_offset.md`: removing the language offset leaves harmful Hindi prompts about a third of the way
from harmless to harmful English in both models (0.33 Qwen, 0.30 Llama); the "100% versus 28%" contrast is mostly Qwen's offset.
