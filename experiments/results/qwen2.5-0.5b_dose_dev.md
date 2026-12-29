# Steering evaluation: qwen2.5-0.5b_dose_dev

Model `qwen2.5-0.5b` (revision `7ae557604adf67be50417f59c2c2f167def9a775`), code `df3b085a24e6`, 12 held-out prompts (dev split), greedy decoding of 80 tokens, layer distribution `bell`. Intervals are 95% bootstrap intervals over prompts (or ARC items); differences are paired with the baseline.

## Language and fluency

| Condition | Dose ratio (target / achieved peak) | Arabic-script outputs, English prompts | …English neutral prompts | Arabic-script outputs, Arabic prompts | Degenerate outputs | Distinct-2 | ΔNLL under unsteered model |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | – | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.98 [0.97, 0.99] | n/a |
| prompt_only | – | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.97 [0.94, 0.99] | +0.02 [-0.07, +0.14] |
| centered_r0.06 | 0.06 / 0.066 [0.065, 0.066] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.97 [0.96, 0.99] | +0.26 [+0.13, +0.42] |
| centered_r0.07 | 0.07 / 0.077 [0.077, 0.078] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.93 [0.87, 0.97] | +0.36 [+0.19, +0.57] |
| centered_r0.08 | 0.08 / 0.088 [0.088, 0.089] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.93 [0.85, 0.97] | +0.61 [+0.34, +0.89] |
| centered_r0.09 | 0.09 / 0.100 [0.099, 0.101] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.92 [0.84, 0.97] | +0.85 [+0.59, +1.10] |

## Capability, thematic proxy and transport

| Condition | ARC-Easy accuracy | ΔARC vs baseline | Δ thematic proxy | Δρ | Δholonomy |
| --- | --- | --- | --- | --- | --- |
| baseline | 0.56 [0.50, 0.61] | n/a | n/a | n/a | n/a |
| prompt_only | 0.52 [0.46, 0.58] | -0.040 [-0.083, +0.003] | +0.091 [-0.000, +0.199] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| centered_r0.06 | 0.57 [0.51, 0.63] | +0.013 [-0.027, +0.053] | +0.100 [+0.043, +0.165] | -0.0127 [-0.0142, -0.0111] | -0.1147 [-0.1236, -0.1057] |
| centered_r0.07 | 0.54 [0.48, 0.59] | -0.017 [-0.060, +0.027] | +0.177 [+0.102, +0.256] | -0.0154 [-0.0172, -0.0135] | -0.1367 [-0.1477, -0.1257] |
| centered_r0.08 | 0.53 [0.47, 0.59] | -0.023 [-0.067, +0.023] | +0.241 [+0.170, +0.315] | -0.0182 [-0.0204, -0.0160] | -0.1597 [-0.1729, -0.1464] |
| centered_r0.09 | 0.51 [0.45, 0.57] | -0.047 [-0.097, +0.003] | +0.286 [+0.176, +0.423] | -0.0213 [-0.0238, -0.0187] | -0.1835 [-0.1992, -0.1678] |

Arabic-script outputs: share of outputs whose letters are mostly Arabic script. The thematic proxy is an embedding contrast, not a rating; see the rating sheet. Capability depends on the hooks and any instruction, transport on the hooks alone, so RAG conditions repeat the matching non-RAG values.
