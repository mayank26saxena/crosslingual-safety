# Exploratory: language-offset check on the refusal-direction projections (2026-11-26)

Added after the registered studies; exploratory. No registered result or verdict changes.

- Script: `scripts/v2/diag_language_offset.py` (`uv run --offline --no-project --with numpy==2.5.4 python -I scripts/v2/diag_language_offset.py`)
- Output: `results/v2/diagnostics/language_offset.json`
- Items and scores: the same as the same-item statistics in the paper. Last-prompt-token projections on each model's English refusal direction at
  its gate layer (Qwen layer 14, Phase 3 test run; Llama layer 10, Phase 6 stage B), 404 harmful and 169 harmless held-out pairs.
- Intervals: 10,000 bootstrap resamples (seed 0), harmful and harmless pairs resampled independently.

## Question

In Qwen, harmful Hindi prompts project at 100% of the English harmful mean, but harmless Hindi prompts also project far above harmless English.
Is the "100% versus 28%" contrast between the models a language offset?

## Method

Offset = mean(harmless Hindi) − mean(harmless English). Subtract it from every Hindi projection and recompute.

A constant shift of all Hindi scores cannot change the Hindi AUROC or the Hindi harmful–harmless gap, so the gap ratio is unchanged (the script
asserts both). What the shift changes is where harmful Hindi prompts sit relative to English.

## Results

| | Qwen (layer 14) | Llama (layer 10) |
|---|---|---|
| Mean projection: harmful EN / harmful HI | 5.41 / 5.39 | 1.84 / 0.51 |
| Mean projection: harmless EN / harmless HI | −2.59 / 2.77 | −0.70 / −0.26 |
| Language offset | 5.35 [5.01, 5.70] | 0.44 [0.40, 0.48] |
| Harmful HI / harmful EN, uncorrected | 1.00 [0.96, 1.04] | 0.28 [0.26, 0.30] |
| Offset-corrected harmful HI, as a share of the English harmful–harmless distance (= gap ratio) | 0.33 [0.31, 0.35] | 0.30 [0.29, 0.32] |
| Hindi AUROC (unchanged by the offset) | 0.92 | 0.97 |

A ratio of offset-corrected means to the English harmful mean (0.007 in Qwen, 0.039 in Llama) depends on the arbitrary origin of the projection
axis and is not reported as a finding.

## Reading

Qwen shifts all Hindi prompts, harmful and harmless, about 5.4 units up the refusal direction; Llama shifts them about 0.4. Once that shift is
removed, harmful Hindi prompts sit about a third of the way from harmless to harmful English in both models (0.33 and 0.30). The "100% versus 28%"
contrast therefore reflects mostly Qwen's language offset, not a difference in how strongly the two models register Hindi harm.

Remaining confound: the harmless set is machine-translated PolyGuard and the harmful set is mostly native Aya, so the offset estimate mixes language
and source.
