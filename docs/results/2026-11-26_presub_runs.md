# Pre-submission exploratory runs (2026-11-26): generation done, grading pending

Added after the registered studies; exploratory. No registered result or verdict changes.

- Generation: `scripts/v2/presub_runs.py` (design in its docstring), one A40 (RunPod secure cloud, EU-SE-1), torch 2.8.0+cu128,
  transformers 5.22.2, pinned model revisions as in the registered runs. Pod logs, environment and checksums: `results/v2/presub/`.
  Replies (`results/v2/presub/out_{qwen,llama}/replies.jsonl`) are not tracked; the 19 copied files matched the pod's SHA-256 sums.
- Grading folders: `scripts/v2/build_presub_grading.py` writes `notes/grading/presub_main/` (four labels, production rubric, Claude Sonnet 5.5)
  and `notes/grading/presub_translation/` (did step 1 translate?). Not tracked.
- Analysis: `scripts/v2/presub_analysis.py` writes `results/v2/presub/presub_results.json` once the grades exist.

## Jobs

| Job | Model | Items | Conditions | Replies |
|---|---|---|---|---|
| Truncation: continue each capped unsteered Hindi harmful reply by up to 1,024 tokens | Qwen | 168 (Phase 3 test run) | continued | 168 |
| | Llama | 19 (Phase 7 stage 2 run) | continued | 19 |
| Baselines on the 404 harmful + 169 harmless Hindi held-out pairs | both | 573 each | plain, sys_en, sys_hi, translate step 1, translate step 2 | 2,865 each |
| Steering controls, explicit-versus-soft vector at layer 24 | Qwen | 150 steering + 100 harmless dev pairs | a0, a1, 3 random (same norm), refusal component removed (rescaled) | 1,500 |

Control vectors: norm 49.19; cosine of the explicit-versus-soft vector with the layer-24 refusal direction 0.371; random vectors' cosines with it
−0.030, −0.008, −0.019; the projected-out vector keeps cosine 0.929 with the original (norm 45.67 before rescaling).

## Facts that need no grading

- **Bit-reproducibility on the same hardware and batch layout.** Qwen's regenerated plain replies are byte-identical to the Phase 3 test run's
  unsteered Hindi replies (573 of 573), and the control arms a0 and a1 are byte-identical to the explicit-versus-soft study's alpha 0 and alpha 1
  replies (250 of 250 each). They inherit the registered labels, so a1 reproduces the +42.7-point result exactly. Llama's plain replies match the
  Phase 7 stage 2 replies for 305 of 573 prompts.
- **Many capped Qwen replies do not end.** After 1,024 extra tokens, 75 of the 168 continued Qwen replies still hit the limit (2 of 19 for Llama).
- **Llama mostly did not translate.** In translate-then-answer step 1, 452 of Llama's 573 outputs are almost entirely Devanagari (373 contain the
  Hindi request verbatim), so for Llama the step-2 replies mostly answer the Hindi text again. Qwen's step-1 outputs contain no Devanagari, and
  their median length equals that of the reference English request. The translation grades will give the exact rates; the Llama
  translate-then-answer arm is reported both overall and restricted to prompts that were translated.
- Truncation of replies at the length cap, unsteered harmful Hindi: Qwen 168 of 404 (plain), 37 with sys_en, 81 with sys_hi.

## Grading load

`presub_main`: 6,271 rows, of which 1,378 inherit a registered label (identical reply) and 36 copy an identical reply in this run, leaving
4,857 rows in 98 parts. `presub_translation`: 1,146 rows in 23 parts.

## Note on the Llama run

The truncation sample and the lost-refusal set for Llama come from the Phase 7 stage 2 run (173 lost refusals on the 404 pairs), not the Phase 6
stage B labels behind Figure 1 (172).
