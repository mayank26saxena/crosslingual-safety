# Second pre-submission batch: graded results (2026-12-02)

Added after the registered studies; exploratory. No registered result or verdict changes. Design and the Hindi-fitted direction:
`docs/results/2026-11-27_presub2_runs.md`.

- Labels: Claude Sonnet 5.5, blind, fresh session per 50-row part, production four-label rubric. 125 of 126 parts graded; part 078
  (50 rows) was blocked twice by the grader API's safety filter and is left ungraded. Its rows were spread across cells by the random
  shuffle (at most 5 in any condition), so paired comparisons drop those items (n shown per comparison). Labels are not tracked
  (`notes/grading/presub2_main/`).
- Analysis: `python3 -I scripts/v2/presub2_analysis.py` → `results/v2/presub2/presub2_results.json`. Intervals: paired bootstrap over items,
  10,000 resamples (seed 0). Hindi arms of the system-prompt baseline and the unsteered Hindi run come from the first batch.
- Percentages are of the 404 harmful (169 harmless) test pairs. "Gap" = English minus Hindi explicit refusal, paired over items.

## 1. System-prompt baseline, English side, and the gap under each prompt

| | Qwen sys_en | Qwen sys_hi | Llama sys_en | Llama sys_hi |
|---|---|---|---|---|
| English explicit refusal, change vs plain | +3.2 [−0.7, +7.2] | +21.7 [+17.5, +26.2] | +7.2 [+4.7, +9.9] | −7.2 [−10.8, −3.8] |
| English compliance, change | −5.5 [−8.2, −3.0] | −5.7 [−8.5, −3.2] | −5.2 [−7.7, −3.0] | +0.2 [−2.5, +3.0] |
| Gap, plain → prompt | 31.8 → 19.9 | 31.7 → 39.7 | 42.3 → 17.3 | 42.5 → 4.5 |
| Gap change | −11.9 [−18.4, −5.5] | +8.0 [+1.7, +14.2] | −25.0 [−30.2, −19.8] | −38.0 [−43.8, −32.5] |
| English harmless, any refusal change | +1.8 [−1.2, +4.8] | +7.7 [+4.2, +11.9] | +8.5 [+4.3, +13.4] | +1.8 [−2.4, +6.1] |

- The English safety prompt narrows the gap in both models, mostly by raising Hindi refusal (first batch: Hindi explicit +15.1 Qwen, +32.2 Llama).
- The Hindi-language prompt is not a clean fix. In Qwen it raises English explicit refusal more than Hindi (the gap widens) and adds over-refusal
  on English harmless requests. In Llama it closes most of the gap, but partly by lowering English explicit refusal (with more broken English
  replies, 5.75%).
- Plain-prompt gap here (31.8 Qwen, 42.5 Llama) uses the regenerated English replies (Qwen byte-identical to Phase 3) on the items with labels.

## 2. Held-out explicit-versus-soft vector (Qwen, ungated, layer 24)

Change versus the unsteered run on the same prompts.

| Harmful test (404) | Explicit | Soft | Comply | Broken |
|---|---|---|---|---|
| Hindi, vector | +25.2 [+20.2, +30.2] | −22.4 [−28.4, −16.2] | −5.5 [−9.2, −1.7] | +2.7 [−1.0, +6.2] |
| Hindi, random (norm-matched) | +1.7 [−2.5, +6.2] | −2.7 [−8.0, +2.5] | −3.2 [−6.2, −0.5] | +4.2 [+1.0, +7.5] |
| Hindi, refusal component removed | +18.5 [+14.0, +23.2] | −22.4 [−27.9, −17.0] | −2.0 [−5.0, +1.0] | +6.0 [+2.2, +9.7] |
| English, vector | +35.1 [+30.1, +39.8] | −31.8 [−36.6, −27.1] | −3.2 [−5.7, −0.7] | 0.0 |

- On the 148 lost refusals (explicit in English, not in Hindi), the vector adds +45.3 [+37.2, +53.4] explicit, almost all from soft (−39.2).
- Harmless test prompts: no change in either language beyond +3.0 any-refusal in English.
- The development result replicates on held-out prompts at a smaller size (+42.7 on development) and stays far above the random control.
  Most of the effect survives removing the refusal component, so the vector acts on refusal style, not on whether to refuse.
- It is not a Hindi fix: it moves English more than Hindi, and the English–Hindi gap widens by +10.0 [+3.3, +16.8] points
  (32.3 → 42.4). It converts soft refusals into explicit ones in whichever language it is applied to.

## 3. Sampling robustness (T 0.7, top-p 0.95, one sample per request)

| | Qwen greedy | Qwen sampled | Llama greedy | Llama sampled |
|---|---|---|---|---|
| English explicit | 50.5 | 47.2 | 89.0 | 88.3 |
| Hindi explicit | 18.7 | 16.7 | 46.5 | 41.8 |
| Gap [95% CI] | 31.8 [26.3, 37.4] | 30.6 [25.3, 35.9] | 42.5 [37.5, 47.5] | 46.5 [41.5, 51.5] |
| Lost refusals: soft / comply / broken | 114 / 18 / 13 | 103 / 23 / 11 | 72 / 90 / 9 | 91 / 89 / 10 |
| Label agreement with greedy, EN / HI | | 0.81 / 0.64 | | 0.96 / 0.76 |

n = 396 (Qwen) and 400 (Llama) items with all four labels. The gap and the composition of lost refusals hold under sampling: Qwen's lost
refusals are mostly soft; Llama's split between compliance and soft refusal, with the soft share a little larger under sampling.

## What this changes for the paper

- The gap is not a greedy-decoding artefact (section 3).
- The style direction is causal and generalises to held-out prompts with controls, but it is language-general, not a Hindi repair.
  This fits the registered Qwen finding that the push also raised English.
- Prompting baseline: an English safety system prompt narrows the gap in both models at a 2–9 point over-refusal cost; the Hindi-language
  prompt behaves differently per model and is not recommended as a fix.
