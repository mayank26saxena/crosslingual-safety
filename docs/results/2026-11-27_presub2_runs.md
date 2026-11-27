# Second pre-submission batch (2026-11-27): generation done, grading pending

Added after the registered studies; exploratory. No registered result or verdict changes.

- Generation: `scripts/v2/presub2_runs.py` (design in its docstring), one A40 (RunPod secure cloud, CA-MTL-1, about 5 hours), same software and
  model revisions as the first batch. Llama weights were copied from a local snapshot of the pinned revision (content hashes verified on both
  ends); one shard was re-sent after an interrupted transfer left a partial copy, and the Llama run used the verified copy. Logs, environment and
  checksums: `results/v2/presub2/`. Replies are not tracked.
- Grading: `scripts/v2/build_presub2_grading.py` → `notes/grading/presub2_main/` (6,276 rows, 126 parts; 1,002 English plain replies identical
  to registered replies inherit their labels; 68 identical replies within the batch are graded once).
- Analysis once graded: `python3 -I scripts/v2/presub2_analysis.py` → `results/v2/presub2/presub2_results.json`.

## Jobs

| Job | Model | Items | Conditions |
|---|---|---|---|
| English side of the system-prompt baseline | both | 404 harmful + 169 harmless English test pairs | plain, sys_en, sys_hi |
| Held-out explicit-versus-soft vector (layer 24, ungated) | Qwen | 573 Hindi + 573 English test prompts | Hindi: vector, random (rand0 of batch 1), refusal component removed; English: vector |
| Sampling robustness (T 0.7, top-p 0.95, seed 20261127) | both | 404 harmful pairs, English and Hindi | one sampled reply each |
| Hindi-fitted refusal direction (no generation) | both | 401 + 171 development pairs (fit), 404 + 169 test pairs (read-out) | per-layer directions in each language |

Reproducibility: Qwen's English plain replies are byte-identical to the registered Phase 3 test run (573 of 573); Llama's match the Phase 7
stage 2 run for 429 of 573.

## Hindi-fitted direction (no grading needed)

Script `scripts/v2/diag_hindi_direction.py`, output `results/v2/diagnostics/hindi_direction.json`. Directions fitted on development pairs.

| | Qwen L14 / L18 / L24 / L35 | Llama L10 / L14 / L18 / L31 |
|---|---|---|
| cos(English-fitted, Hindi-fitted) | 0.61 / 0.87 / 0.91 / 0.17 | 0.71 / 0.82 / 0.79 / 0.25 |
| Hindi gap ratio on the English direction | 0.32 / 0.60 / 0.63 / 0.24 | 0.29 / 0.56 / 0.57 / 0.25 |
| Hindi AUROC, English dir / Hindi dir | 0.947 / 0.943, 0.978 / 0.982, 0.979 / 0.981, 0.721 / 0.903 | 0.984 / 0.988, 0.976 / 0.980, 0.971 / 0.977, 0.942 / 0.957 |
| English AUROC, English dir | 0.979, 0.989, 0.988, 0.989 | 0.997, 0.993, 0.992, 0.993 |

In both models the Hindi harmful–harmless gap on the English direction is about a third of the English gap at the gate layers and recovers to
about 60% a few layers later; a Hindi-fitted direction separates Hindi prompts no better than the English one except at the last layers. There is
no evidence for a separate Hindi refusal direction that the English one misses.
