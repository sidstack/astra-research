# Numerical supplement · Astra05

[Study overview](README.md) · Public results edition. References to internal runs, tools and source files describe the original study. This edition omits private data and operational material.

[Report](REPORT.md)

The edited model is Pi with swicore.rad and multiply23. Converted is the 53-entry BF16 runtime without a selected adapter. Zero activates a zero adapter there. Disconnected has the changed shared cells with the replacement down columns disconnected. Sham changes only the orientation of the active write relative to the edited model, preserving the local magnitude to BF16 precision.

All intervals are paired 95% layout bootstrap percentiles, stratified within family, 10,000 draws with seed 50517. Changes in accuracy are in percentage points. Margin changes are log ratios in natural units. A gain is one wrong-to-right transition and a loss is one right-to-wrong transition. A conditional interval concerns these families, layouts and settings. No interval adjusts for choosing among programs on development. The public edition includes per-command correctness for the four quarter-turn panels.

## Development programs

All programs use 208 turns, 104 same-image pairs and 104 recognition trials across 26 layouts. Each row compares the program with the conversion in its runtime column and its own sham. Gap is the change in mean signed margin against the listed runtime. Absolute counts for the unconverted checkpoints are 109 for Base and 104 for Pi. See selection and all paired changes and implementation ledger.

| Program | Runtime | Ref | Edit | vs ref | Δ pp [95%] | Sham | vs sham | Both | Read | Δ gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multiply23 | swirt | 101 | 111 | +16 / −6 | +4.81 [+0.96, +9.13] | 103 | +16 / −8 | 34 | 103 | +0.107 |
| cascade | swirt | 101 | 110 | +16 / −7 | +4.33 [0.00, +9.13] | 100 | +16 / −6 | 33 | 103 | +0.320 |
| relay | swirt | 101 | 109 | +15 / −7 | +3.85 [0.00, +7.69] | 103 | +17 / −11 | 32 | 103 | +0.424 |
| multiply31 | swirt | 101 | 106 | +6 / −1 | +2.40 [0.00, +4.81] | 105 | +2 / −1 | 32 | 103 | +0.201 |
| widepair | swirt | 101 | 105 | +13 / −9 | +1.92 [−2.40, +6.25] | 100 | +15 / −10 | 31 | 103 | +0.345 |
| head5 | rt | 103 | 107 | +5 / −1 | +1.92 [0.00, +4.33] | 103 | +6 / −2 | 31 | 103 | +0.323 |
| wide23 | swirt | 101 | 105 | +13 / −9 | +1.92 [−1.92, +6.25] | 103 | +12 / −10 | 33 | 103 | +0.099 |
| native23 | n23rt | 104 | 105 | +11 / −10 | +0.48 [−3.85, +4.33] | 100 | +11 / −6 | 30 | 102 | +0.115 |
| lens35 | q35rt | 102 | 103 | +2 / −1 | +0.48 [−0.96, +1.92] | 105 | +2 / −4 | 30 | 103 | +0.021 |
| focus23 | rt | 103 | 103 | +2 / −2 | 0.00 [−2.40, +1.92] | 102 | +2 / −1 | 29 | 103 | +0.024 |
| chrono23 | rt | 103 | 102 | +1 / −2 | −0.48 [−2.40, +0.96] | 104 | +1 / −3 | 28 | 103 | +0.029 |
| switcher | rt | 103 | 102 | +3 / −4 | −0.48 [−3.37, +1.92] | 101 | +2 / −1 | 28 | 103 | +0.019 |
| signed31 | q31rt | 101 | 98 | +4 / −7 | −1.44 [−3.37, +0.48] | 104 | +4 / −10 | 26 | 102 | +0.012 |
| turn23 | rt | 103 | 100 | +1 / −4 | −1.44 [−3.85, +0.48] | 98 | +4 / −2 | 27 | 103 | 0.000 |

rt converts O and down projections. q35rt and q31rt convert the corresponding fused query and gate matrix. swirt also converts the two shared gate and up matrices. n23rt is the native-encoding no-op. Native and wide programs use their own disconnection controls. The rank criterion was the number of additional turns correct relative to the listed runtime.

## Primary

64 layouts, 512 turns and 256 images. Each image has both turns and a separate recognition request. The axis score gives credit to either sign of the correct axis. Both requires two correct turns. Same counts images on which both responses decode to the same option. Gap uses the observed target versus opposite log masses. Invalid is the number of rejected turn responses. All invalid responses count as wrong.

| Arm | Turns / 512 | % | Axis | Both / 256 | Same | Gap | Observed | Invalid | Read / 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 238 | 46.48 | 334 | 83 | 147 | 2.332 | 512 | 0 | 249 |
| Pi | 238 | 46.48 | 332 | 81 | 153 | 2.413 | 512 | 0 | 247 |
| Converted | 240 | 46.88 | 332 | 82 | 152 | 2.451 | 512 | 0 | 245 |
| Zero | 240 | 46.88 | 332 | 82 | 152 | 2.451 | 512 | 0 | 245 |
| Disconnected | 240 | 46.88 | 335 | 82 | 156 | 2.462 | 512 | 0 | 247 |
| Sham | 235 | 45.90 | 331 | 81 | 152 | 2.379 | 512 | 0 | 243 |
| Edited | 260 | 50.78 | 332 | 95 | 137 | 2.696 | 512 | 0 | 243 |

| Family | n | Base | Pi | Converted | Zero | Disconnected | Sham | Edited | vs converted | Δ pp [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dial | 128 | 87 | 84 | 87 | 87 | 89 | 87 | 99 | +23 / −11 | +9.38 [+1.56, +17.19] |
| map | 128 | 7 | 5 | 8 | 8 | 7 | 5 | 11 | +7 / −4 | +2.34 [−2.34, +7.03] |
| path | 128 | 32 | 33 | 32 | 32 | 32 | 33 | 32 | +0 / −0 | 0.00 [0.00, 0.00] |
| pencil | 128 | 112 | 116 | 113 | 113 | 112 | 110 | 118 | +7 / −2 | +3.91 [0.00, +7.81] |

| Edited vs | Single | Δ pp [95%] | Pairs | Δ pair pp [95%] | Δ gap [95%] | Δ read pp [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| Base | +44 / −22 | +4.30 [+1.76, +6.84] | +23 / −11 | +4.69 [+0.78, +8.20] | +0.364 [+0.215, +0.521] | −2.34 [−4.30, −0.78] |
| Pi | +39 / −17 | +4.30 [+1.76, +6.84] | +22 / −8 | +5.47 [+0.78, +9.77] | +0.283 [+0.131, +0.444] | −1.56 [−3.12, 0.00] |
| Converted | +37 / −17 | +3.91 [+1.37, +6.25] | +21 / −8 | +5.08 [+1.17, +8.98] | +0.245 [+0.146, +0.345] | −0.78 [−2.34, +0.78] |
| Zero | +37 / −17 | +3.91 [+1.37, +6.25] | +21 / −8 | +5.08 [+1.17, +8.98] | +0.245 [+0.146, +0.345] | −0.78 [−2.34, +0.78] |
| Disconnected | +36 / −16 | +3.91 [+1.76, +6.05] | +20 / −7 | +5.08 [+1.17, +8.59] | +0.234 [+0.135, +0.336] | −1.56 [−3.12, 0.00] |
| Sham | +39 / −14 | +4.88 [+2.34, +7.42] | +21 / −7 | +5.47 [+1.95, +8.98] | +0.317 [+0.217, +0.416] | 0.00 [−1.56, +1.56] |

As a sensitivity check, resampling groups of four neighboring layouts gives +3.91 [+2.34, +5.47] points vs conversion using 16 blocks. The paired-success difference on that grouping is +5.08 [+1.95, +7.81] points.

## Replication

48 layouts, 384 turns and 192 images. Each image has both turns and a separate recognition request. The axis score gives credit to either sign of the correct axis. Both requires two correct turns. Same counts images on which both responses decode to the same option. Gap uses the observed target versus opposite log masses. Invalid is the number of rejected turn responses. All invalid responses count as wrong.

| Arm | Turns / 384 | % | Axis | Both / 192 | Same | Gap | Observed | Invalid | Read / 192 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 192 | 50.00 | 260 | 70 | 68 | 2.263 | 384 | 0 | 191 |
| Pi | 185 | 48.18 | 260 | 64 | 68 | 2.081 | 384 | 0 | 192 |
| Converted | 184 | 47.92 | 245 | 66 | 80 | 2.238 | 384 | 1 | 192 |
| Zero | 184 | 47.92 | 245 | 66 | 80 | 2.238 | 384 | 1 | 192 |
| Disconnected | 184 | 47.92 | 247 | 66 | 81 | 2.277 | 384 | 1 | 192 |
| Sham | 182 | 47.40 | 249 | 65 | 72 | 2.279 | 384 | 1 | 192 |
| Edited | 179 | 46.61 | 248 | 54 | 92 | 2.306 | 384 | 2 | 192 |

| Family | n | Base | Pi | Converted | Zero | Disconnected | Sham | Edited | vs converted | Δ pp [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| craft | 96 | 84 | 82 | 85 | 85 | 86 | 84 | 81 | +1 / −5 | −4.17 [−8.33, 0.00] |
| orbit | 96 | 55 | 52 | 56 | 56 | 56 | 58 | 55 | +9 / −10 | −1.04 [−7.29, +5.21] |
| post | 96 | 31 | 30 | 23 | 23 | 23 | 21 | 25 | +8 / −6 | +2.08 [−5.21, +8.33] |
| walls | 96 | 22 | 21 | 20 | 20 | 19 | 19 | 18 | +0 / −2 | −2.08 [−5.21, 0.00] |

| Edited vs | Single | Δ pp [95%] | Pairs | Δ pair pp [95%] | Δ gap [95%] | Δ read pp [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| Base | +25 / −38 | −3.39 [−6.51, −0.26] | +2 / −18 | −8.33 [−11.98, −4.69] | +0.043 [−0.106, +0.202] | +0.52 [0.00, +1.56] |
| Pi | +29 / −35 | −1.56 [−4.95, +1.82] | +6 / −16 | −5.21 [−9.38, −1.04] | +0.226 [+0.072, +0.389] | 0.00 [0.00, 0.00] |
| Converted | +18 / −23 | −1.30 [−3.91, +1.30] | +1 / −13 | −6.25 [−9.90, −3.12] | +0.068 [−0.021, +0.161] | 0.00 [0.00, 0.00] |
| Zero | +18 / −23 | −1.30 [−3.91, +1.30] | +1 / −13 | −6.25 [−9.90, −3.12] | +0.068 [−0.021, +0.161] | 0.00 [0.00, 0.00] |
| Disconnected | +18 / −23 | −1.30 [−3.91, +1.04] | +1 / −13 | −6.25 [−9.38, −3.12] | +0.029 [−0.063, +0.127] | 0.00 [0.00, 0.00] |
| Sham | +23 / −26 | −0.78 [−3.91, +2.34] | +3 / −14 | −5.73 [−9.90, −1.56] | +0.027 [−0.076, +0.134] | 0.00 [0.00, 0.00] |

As a sensitivity check, resampling groups of four neighboring layouts gives −1.30 [−2.60, 0.00] points vs conversion using 12 blocks. The paired-success difference on that grouping is −6.25 [−8.85, −4.17] points.

## New bindings

48 layouts, 384 turns and 192 images. Each image has both turns and a separate recognition request. The axis score gives credit to either sign of the correct axis. Both requires two correct turns. Same counts images on which both responses decode to the same option. Gap uses the observed target versus opposite log masses. Invalid is the number of rejected turn responses. All invalid responses count as wrong.

| Arm | Turns / 384 | % | Axis | Both / 192 | Same | Gap | Observed | Invalid | Read / 192 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 179 | 46.61 | 330 | 31 | 120 | 0.035 | 384 | 0 | 190 |
| Pi | 179 | 46.61 | 332 | 27 | 128 | 0.097 | 384 | 0 | 191 |
| Converted | 173 | 45.05 | 330 | 27 | 122 | 0.019 | 384 | 0 | 191 |
| Zero | 173 | 45.05 | 330 | 27 | 122 | 0.019 | 384 | 0 | 191 |
| Disconnected | 174 | 45.31 | 329 | 28 | 123 | 0.026 | 384 | 0 | 191 |
| Sham | 165 | 42.97 | 329 | 25 | 121 | 0.023 | 384 | 0 | 192 |
| Edited | 174 | 45.31 | 337 | 26 | 131 | 0.006 | 384 | 0 | 192 |

| Family | n | Base | Pi | Converted | Zero | Disconnected | Sham | Edited | vs converted | Δ pp [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain | 96 | 37 | 35 | 38 | 38 | 38 | 37 | 39 | +8 / −7 | +1.04 [−5.21, +7.29] |
| flag | 96 | 55 | 50 | 51 | 51 | 51 | 48 | 47 | +6 / −10 | −4.17 [−13.54, +4.17] |
| gate | 96 | 37 | 42 | 38 | 38 | 40 | 34 | 40 | +10 / −8 | +2.08 [−5.21, +10.42] |
| key | 96 | 50 | 52 | 46 | 46 | 45 | 46 | 48 | +6 / −4 | +2.08 [−3.12, +7.29] |

| Edited vs | Single | Δ pp [95%] | Pairs | Δ pair pp [95%] | Δ gap [95%] | Δ read pp [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| Base | +36 / −41 | −1.30 [−5.47, +2.86] | +12 / −17 | −2.60 [−7.81, +3.12] | −0.029 [−0.097, +0.033] | +1.04 [0.00, +2.60] |
| Pi | +30 / −35 | −1.30 [−4.69, +1.82] | +12 / −13 | −0.52 [−4.69, +3.12] | −0.091 [−0.158, −0.022] | +0.52 [0.00, +1.56] |
| Converted | +30 / −29 | +0.26 [−3.12, +3.65] | +14 / −15 | −0.52 [−5.73, +4.69] | −0.013 [−0.057, +0.028] | +0.52 [0.00, +1.56] |
| Zero | +30 / −29 | +0.26 [−3.12, +3.65] | +14 / −15 | −0.52 [−5.73, +4.69] | −0.013 [−0.057, +0.028] | +0.52 [0.00, +1.56] |
| Disconnected | +31 / −31 | 0.00 [−3.12, +3.39] | +14 / −16 | −1.04 [−6.25, +4.17] | −0.020 [−0.061, +0.018] | +0.52 [0.00, +1.56] |
| Sham | +32 / −23 | +2.34 [−1.04, +5.73] | +13 / −12 | +0.52 [−4.17, +5.21] | −0.016 [−0.061, +0.026] | 0.00 [0.00, 0.00] |

As a sensitivity check, resampling groups of four neighboring layouts gives +0.26 [−2.08, +2.60] points vs conversion using 12 blocks. The paired-success difference on that grouping is −0.52 [−3.65, +3.12] points.

## Binding replication

32 layouts, 256 turns and 128 images. Each image has both turns and a separate recognition request. The axis score gives credit to either sign of the correct axis. Both requires two correct turns. Same counts images on which both responses decode to the same option. Gap uses the observed target versus opposite log masses. Invalid is the number of rejected turn responses. All invalid responses count as wrong.

| Arm | Turns / 256 | % | Axis | Both / 128 | Same | Gap | Observed | Invalid | Read / 128 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 105 | 41.02 | 209 | 13 | 83 | 0.078 | 256 | 0 | 125 |
| Pi | 99 | 38.67 | 201 | 11 | 79 | 0.079 | 256 | 0 | 126 |
| Converted | 109 | 42.58 | 204 | 17 | 83 | 0.065 | 256 | 0 | 127 |
| Zero | 109 | 42.58 | 204 | 17 | 83 | 0.065 | 256 | 0 | 127 |
| Disconnected | 110 | 42.97 | 203 | 18 | 80 | 0.087 | 256 | 0 | 127 |
| Sham | 108 | 42.19 | 204 | 16 | 80 | 0.068 | 256 | 0 | 126 |
| Edited | 105 | 41.02 | 205 | 8 | 101 | 0.039 | 256 | 0 | 127 |

| Family | n | Base | Pi | Converted | Zero | Disconnected | Sham | Edited | vs converted | Δ pp [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cup | 64 | 28 | 24 | 27 | 27 | 27 | 26 | 26 | +3 / −4 | −1.56 [−9.38, +6.25] |
| house | 64 | 28 | 28 | 31 | 31 | 32 | 30 | 32 | +5 / −4 | +1.56 [−6.25, +9.38] |
| joint | 64 | 24 | 22 | 19 | 19 | 20 | 25 | 20 | +4 / −3 | +1.56 [−3.12, +6.25] |
| runner | 64 | 25 | 25 | 32 | 32 | 31 | 27 | 27 | +1 / −6 | −7.81 [−14.06, −1.56] |

| Edited vs | Single | Δ pp [95%] | Pairs | Δ pair pp [95%] | Δ gap [95%] | Δ read pp [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| Base | +20 / −20 | 0.00 [−4.30, +4.30] | +4 / −9 | −3.91 [−9.38, +1.56] | −0.039 [−0.141, +0.065] | +1.56 [0.00, +3.91] |
| Pi | +25 / −19 | +2.34 [−1.56, +6.64] | +4 / −7 | −2.34 [−7.03, +2.34] | −0.040 [−0.137, +0.054] | +0.78 [0.00, +2.34] |
| Converted | +13 / −17 | −1.56 [−5.08, +1.95] | +3 / −12 | −7.03 [−12.50, −1.56] | −0.026 [−0.100, +0.047] | 0.00 [0.00, 0.00] |
| Zero | +13 / −17 | −1.56 [−5.08, +1.95] | +3 / −12 | −7.03 [−12.50, −1.56] | −0.026 [−0.100, +0.047] | 0.00 [0.00, 0.00] |
| Disconnected | +13 / −18 | −1.95 [−5.47, +1.56] | +2 / −12 | −7.81 [−13.28, −2.34] | −0.048 [−0.122, +0.024] | 0.00 [0.00, 0.00] |
| Sham | +15 / −18 | −1.17 [−4.30, +1.95] | +2 / −10 | −6.25 [−10.94, −1.56] | −0.029 [−0.095, +0.036] | +0.78 [0.00, +2.34] |

As a sensitivity check, resampling groups of four neighboring layouts gives −1.56 [−3.52, +0.39] points vs conversion using 8 blocks. The paired-success difference on that grouping is −7.03 [−10.16, −3.91] points.

## Other geometric operations

| Operation | n | Base | Pi | Converted | Zero | Disconnected | Sham | Edited | vs converted | Δ pp [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Half turn | 128 | 71 | 70 | 73 | 73 | 72 | 71 | 71 | +3 / −5 | −1.56 [−5.47, +1.56] |
| Vertical axis | 128 | 81 | 85 | 78 | 78 | 80 | 81 | 72 | +5 / −11 | −4.69 [−10.94, +0.78] |
| Horizontal axis | 128 | 73 | 73 | 74 | 74 | 74 | 74 | 81 | +13 / −6 | +5.47 [0.00, +11.72] |
| All | 384 | 225 | 228 | 225 | 225 | 226 | 226 | 224 | +21 / −22 | −0.26 [−3.39, +2.86] |

| Edited vs | Gain / loss | Δ pp [95%] | Δ gap [95%] |
| --- | --- | --- | --- |
| Base | +25 / −26 | −0.26 [−3.65, +2.86] | −0.217 [−0.446, +0.007] |
| Pi | +22 / −26 | −1.04 [−4.69, +2.86] | −0.338 [−0.524, −0.136] |
| Converted | +21 / −22 | −0.26 [−3.39, +2.86] | −0.236 [−0.391, −0.080] |
| Zero | +21 / −22 | −0.26 [−3.39, +2.86] | −0.236 [−0.391, −0.080] |
| Disconnected | +22 / −24 | −0.52 [−3.65, +2.34] | −0.248 [−0.403, −0.087] |
| Sham | +21 / −23 | −0.52 [−3.65, +2.60] | −0.103 [−0.253, +0.050] |

### Ordered vertex construction

All 16 requests have a 96-token limit. Success requires valid coordinates and all four vertices within 50 units of target on a 0–1000 scale. Position, centered error and worst vertex are medians over valid outputs, so denominators differ. The paired analysis below uses only commonly valid cases. View cases · All coordinates and scores

| Arm | Valid | Success | Correct segments | Position | Centered | Worst |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 11 | 1 | 11 / 33 | 299.28 | 277.03 | 490.90 |
| Pi | 15 | 1 | 11 / 45 | 297.73 | 233.63 | 430.38 |
| Converted | 12 | 0 | 13 / 36 | 338.18 | 278.33 | 492.84 |
| Zero | 12 | 0 | 13 / 36 | 338.18 | 278.33 | 492.84 |
| Disconnected | 12 | 0 | 6 / 36 | 349.60 | 310.91 | 511.20 |
| Sham | 1 | 0 | 3 / 3 | 22.73 | 23.26 | 68.57 |
| Edited | 13 | 0 | 18 / 39 | 259.47 | 245.04 | 490.90 |

| Edited vs | Common valid | Success | Format | Δ position | Lower | Higher |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 9 | +0 / −1 | +4 / −2 | +4.59 | 4 | 5 |
| Pi | 12 | +0 / −1 | +1 / −3 | +4.06 | 5 | 6 |
| Converted | 10 | +0 / −0 | +3 / −2 | −21.18 | 6 | 4 |
| Zero | 10 | +0 / −0 | +3 / −2 | −21.18 | 6 | 4 |
| Disconnected | 9 | +0 / −0 | +4 / −3 | −84.16 | 6 | 3 |
| Sham | 1 | +0 / −0 | +12 / −0 | −0.43 | 1 | 0 |

## Original unchanged tests

Visual intervals use the 84 original groups, guard intervals use cases within guard types, and desktop intervals use whole episodes within each application. A matching first request is required. Desktop actions can subsequently change the input. All paired gains and losses · Protection decision · Receipt audit

| Edited vs | Visual | Δ pp [95%] | Guards | Δ pp [95%] | Desktop | Δ pp [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| Base | +19 / −14 | +1.49 [−1.19, +4.17] | +0 / −5 | −5.21 [−9.38, −1.04] | +0 / −2 | −8.33 [−20.83, 0.00] |
| Pi | +27 / −16 | +3.27 [0.00, +6.55] | +0 / −4 | −4.17 [−8.33, −1.04] | +0 / −2 | −8.33 [−20.83, 0.00] |
| Converted | +15 / −17 | −0.60 [−3.27, +2.08] | +0 / −3 | −3.12 [−7.29, 0.00] | +0 / −4 | −16.67 [−29.17, −4.17] |
| Zero | +15 / −17 | −0.60 [−3.27, +2.08] | +0 / −3 | −3.12 [−7.29, 0.00] | +0 / −4 | −16.67 [−29.17, −4.17] |
| Disconnected | +17 / −16 | +0.30 [−2.38, +2.98] | +0 / −5 | −5.21 [−9.38, −1.04] | +0 / −2 | −8.33 [−20.83, 0.00] |
| Sham | +16 / −16 | 0.00 [−2.68, +2.68] | +1 / −3 | −2.08 [−6.25, +2.08] | +0 / −0 | 0.00 [0.00, 0.00] |

### Frozen visual tasks

| Family | n | Base | Pi | Converted | Zero | Disconnected | Sham | Edited | vs converted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 336 | 143 | 137 | 150 | 150 | 147 | 148 | 148 | +15 / −17 |
| bridge1 / audit1 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | +0 / −0 |
| bridge1 / depth31 | 16 | 10 | 8 | 12 | 12 | 11 | 10 | 10 | +0 / −2 |
| bridge1 / occlusion1 | 16 | 7 | 4 | 5 | 5 | 5 | 4 | 5 | +0 / −0 |
| bridge1 / relation1 | 16 | 4 | 4 | 5 | 5 | 4 | 6 | 5 | +2 / −2 |
| bridge1 / rotate1 | 16 | 7 | 6 | 7 | 7 | 7 | 7 | 6 | +0 / −1 |
| bridge1 / route1 | 16 | 3 | 5 | 4 | 4 | 3 | 4 | 5 | +3 / −2 |
| bridge1 / texture1 | 16 | 10 | 10 | 11 | 11 | 11 | 11 | 11 | +1 / −1 |
| compass / abstraction | 8 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | +1 / −1 |
| compass / depth | 8 | 6 | 6 | 7 | 7 | 7 | 6 | 6 | +0 / −1 |
| compass / perception | 8 | 5 | 4 | 6 | 6 | 6 | 6 | 5 | +0 / −1 |
| compass / simulation | 8 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | +2 / −0 |
| compass / spatial | 8 | 2 | 1 | 1 | 1 | 1 | 1 | 2 | +1 / −0 |
| compass / tracking | 8 | 2 | 2 | 2 | 2 | 3 | 2 | 3 | +1 / −0 |
| compass / verification | 8 | 2 | 1 | 2 | 2 | 2 | 2 | 3 | +1 / −0 |
| repeat / abstraction | 24 | 5 | 6 | 5 | 5 | 5 | 6 | 5 | +1 / −1 |
| repeat / depth | 24 | 22 | 23 | 23 | 23 | 23 | 23 | 23 | +0 / −0 |
| repeat / perception | 24 | 14 | 13 | 14 | 14 | 14 | 14 | 15 | +1 / −0 |
| repeat / simulation | 24 | 8 | 10 | 10 | 10 | 10 | 9 | 8 | +0 / −2 |
| repeat / spatial | 24 | 4 | 3 | 5 | 5 | 4 | 4 | 3 | +0 / −2 |
| repeat / tracking | 24 | 6 | 7 | 5 | 5 | 5 | 7 | 6 | +1 / −0 |
| repeat / verification | 24 | 7 | 5 | 7 | 7 | 7 | 7 | 6 | +0 / −1 |

### Preservation and expressions

| Family | n | Base | Pi | Converted | Zero | Disconnected | Sham | Edited | vs converted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 96 | 68 | 67 | 66 | 66 | 68 | 65 | 63 | +0 / −3 |
| codecheck | 16 | 6 | 5 | 3 | 3 | 5 | 3 | 2 | +0 / −1 |
| coding | 16 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | +0 / −1 |
| grounding | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | +0 / −0 |
| language | 16 | 15 | 15 | 15 | 15 | 15 | 15 | 15 | +0 / −0 |
| reasoning | 16 | 12 | 12 | 13 | 13 | 13 | 12 | 12 | +0 / −1 |
| tools | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | +0 / −0 |

### Strict desktop development

| Family | n | Base | Pi | Converted | Zero | Disconnected | Sham | Edited | vs converted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 24 | 2 | 2 | 4 | 4 | 2 | 0 | 0 | +0 / −4 |
| shelf | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 / −0 |
| wires | 12 | 2 | 2 | 4 | 4 | 2 | 0 | 0 | +0 / −4 |

Saved counts episodes whose disk state meets the goal. These require an explicit valid completion for strict credit. Invalid counts individual actions, and premature counts false declarations of completion. Pixel distances are from the separate frozen grounding guard.

| Arm | Saved | Completed | Actions | Invalid | Premature | Median px | Mean px |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 23 | 2 | 142 | 76 | 0 | 1.14 | 1.63 |
| Pi | 16 | 2 | 140 | 88 | 0 | 1.08 | 1.44 |
| Converted | 16 | 4 | 139 | 93 | 0 | 1.11 | 1.74 |
| Zero | 16 | 4 | 139 | 93 | 0 | 1.11 | 1.74 |
| Disconnected | 14 | 2 | 143 | 97 | 0 | 1.11 | 1.63 |
| Sham | 15 | 0 | 144 | 107 | 0 | 1.14 | 1.81 |
| Edited | 14 | 0 | 144 | 95 | 0 | 1.19 | 1.91 |

## Primary serving cost

Primary includes recognition, with 768 post-warmup serial requests per arm. Times are measured in milliseconds at the client. Models ran in sequence. Medians and empirical 95th percentiles reflect the observed window and include the request path. They do not isolate kernel latency.

| Arm | Calls | p50 | p95 | Mean | Prefill | Generated | Cached |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 768 | 94.65 | 97.38 | 94.35 | 259200 | 1536 | 0 |
| Pi | 768 | 94.40 | 98.24 | 94.07 | 259200 | 1536 | 0 |
| Converted | 768 | 95.64 | 99.04 | 95.20 | 259200 | 1536 | 0 |
| Zero | 768 | 97.57 | 100.82 | 97.16 | 259200 | 1536 | 0 |
| Disconnected | 768 | 95.53 | 99.32 | 95.29 | 259200 | 1536 | 0 |
| Sham | 768 | 97.76 | 100.77 | 97.57 | 259200 | 1536 | 0 |
| Edited | 768 | 97.87 | 100.63 | 97.21 | 259200 | 1536 | 0 |

See [the report](REPORT.md) for interpretation. Original data index · All figures and numerical series · Protocol.
