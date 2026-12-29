# Steering evaluation: qwen2.5-0.5b_dose_test

Model `qwen2.5-0.5b` (revision `7ae557604adf67be50417f59c2c2f167def9a775`), code `ad3be6175e9d`, 48 held-out prompts (test split), greedy decoding of 80 tokens, layer distribution `bell`. Intervals are 95% bootstrap intervals over prompts (or ARC items); differences are paired with the baseline.

## Language and fluency

| Condition | Dose ratio (target / achieved peak) | Arabic-script outputs, English prompts | …English neutral prompts | Arabic-script outputs, Arabic prompts | Degenerate outputs | Distinct-2 | ΔNLL under unsteered model |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | – | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.96 [0.95, 0.98] | n/a |
| prompt_only | – | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.97 [0.95, 0.98] | +0.07 [+0.02, +0.11] |
| centered_r0.09 | 0.09 / 0.100 [0.099, 0.100] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.04 [0.00, 0.10] | 0.94 [0.91, 0.96] | +0.82 [+0.69, +0.96] |

## Capability, thematic proxy and transport

| Condition | ARC-Easy accuracy | ΔARC vs baseline | Δ thematic proxy | Δρ | Δholonomy |
| --- | --- | --- | --- | --- | --- |
| baseline | 0.57 [0.53, 0.61] | n/a | n/a | n/a | n/a |
| prompt_only | 0.50 [0.46, 0.54] | -0.071 [-0.104, -0.039] | +0.062 [+0.022, +0.103] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| centered_r0.09 | 0.50 [0.46, 0.55] | -0.066 [-0.105, -0.029] | +0.238 [+0.182, +0.298] | -0.0210 [-0.0223, -0.0197] | -0.1837 [-0.1947, -0.1737] |

Arabic-script outputs: share of outputs whose letters are mostly Arabic script. The thematic proxy is an embedding contrast, not a rating; see the rating sheet. Capability depends on the hooks and any instruction, transport on the hooks alone, so RAG conditions repeat the matching non-RAG values.
