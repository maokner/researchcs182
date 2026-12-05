# Experiment 4 interim results (12 of 16 pairs, 2026-12-05 06:30 UTC; not the final analysis)
# Experiment 4 results

Seeds: 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 (12 matched pairs).

## Primary

blocks, hard patterns, same-answer group accuracy (mean of X_add, X_diff, add_X).

(hybrid - pure GDN) on hidden minus (hybrid - pure GDN) on explicit: **+9.97 pp [+2.18, +17.77]**; threshold +2 pp: **YES**.

| seed | GGGG hidden | GGGG explicit | GAGG hidden | GAGG explicit | delta (pp) |
|---|---|---|---|---|---|
| 10 | 0.3616 | 0.9916 | 0.4053 | 0.9818 | +5.36 |
| 11 | 0.4747 | 0.9827 | 0.6253 | 0.9709 | +16.24 |
| 12 | 0.5780 | 0.9864 | 0.4500 | 0.9889 | -13.04 |
| 13 | 0.4522 | 0.9807 | 0.4867 | 0.9904 | +2.47 |
| 14 | 0.5722 | 0.9889 | 0.5611 | 0.9864 | -0.87 |
| 15 | 0.3116 | 0.9880 | 0.4693 | 0.9829 | +16.29 |
| 16 | 0.4507 | 0.9822 | 0.5949 | 0.9787 | +14.78 |
| 17 | 0.6404 | 0.9729 | 0.6640 | 0.9809 | +1.56 |
| 18 | 0.5004 | 0.9776 | 0.5731 | 0.9891 | +6.11 |
| 19 | 0.5447 | 0.9858 | 0.7929 | 0.9744 | +25.96 |
| 20 | 0.5464 | 0.9749 | 0.6769 | 0.9751 | +13.02 |
| 21 | 0.4222 | 0.9707 | 0.7444 | 0.9747 | +31.82 |

## All metrics (95% t-intervals over seeds)

| metric | GGGG hidden | GGGG explicit | GAGG hidden | GAGG explicit | difference of differences |
|---|---|---|---|---|---|
| blocks, hard patterns, same-answer group accuracy (mean of X_add, X_diff, add_X) | 48.8% [42.7, 54.8] | 98.2% [97.8, 98.6] | 58.7% [51.1, 66.3] | 98.1% [97.7, 98.5] | +9.97 pp [+2.18, +17.77] |
| blocks, hard patterns, all 16 members correct | 19.3% [15.4, 23.2] | 98.0% [97.6, 98.4] | 27.3% [20.3, 34.4] | 97.9% [97.5, 98.4] | +8.07 pp [+1.75, +14.39] |
| blocks, hard patterns, item accuracy | 80.9% [77.8, 84.0] | 99.5% [99.3, 99.6] | 85.0% [81.8, 88.2] | 99.4% [99.3, 99.6] | +4.13 pp [+0.60, +7.66] |
| blocks, pattern X, same-answer group accuracy | 97.9% [97.5, 98.3] | 98.2% [97.9, 98.6] | 98.0% [97.5, 98.4] | 98.3% [97.9, 98.8] | -0.03 pp [-0.31, +0.24] |
| blocks, pattern X_add, same-answer group accuracy | 43.3% [37.0, 49.7] | 98.2% [97.8, 98.6] | 56.8% [47.9, 65.6] | 98.2% [97.8, 98.6] | +13.46 pp [+4.25, +22.66] |
| blocks, pattern X_diff, same-answer group accuracy | 25.4% [18.3, 32.5] | 98.1% [97.6, 98.6] | 35.9% [26.6, 45.2] | 97.9% [97.5, 98.4] | +10.63 pp [-0.31, +21.57] |
| blocks, pattern add_X, same-answer group accuracy | 77.6% [71.2, 84.0] | 98.3% [97.9, 98.7] | 83.5% [77.2, 89.7] | 98.3% [97.8, 98.7] | +5.84 pp [+0.16, +11.52] |
| KEEP/SET quartets, same-answer pair accuracy | 99.4% [99.1, 99.6] | 100.0% [99.9, 100.0] | 99.3% [99.0, 99.5] | 100.0% [100.0, 100.0] | -0.09 pp [-0.32, +0.15] |
| KEEP/SET quartets, all four correct | 99.2% [98.9, 99.5] | 100.0% [99.9, 100.0] | 99.1% [98.8, 99.5] | 100.0% [99.9, 100.0] | -0.04 pp [-0.37, +0.28] |
| matched four-operation pairs (6 vars, 8 statements, 1 demo) | 95.0% [94.4, 95.7] | 99.1% [98.8, 99.4] | 96.0% [95.5, 96.5] | 99.0% [98.7, 99.3] | +1.04 pp [+0.35, +1.72] |

## Ablation (zero one mixer at inference; cost = full - ablated)

| model | ablation | metric | hidden cost | explicit cost | hidden - explicit |
|---|---|---|---|---|---|
| GGGG | zero_L1_G | primary | +47.63 pp [+41.83, +53.43] | +33.16 pp [+13.72, +52.61] | +14.47 pp [-8.33, +37.28] |
| GGGG | zero_L1_G | quartets | +80.43 pp [+62.97, +97.89] | +13.13 pp [-0.33, +26.59] | +67.30 pp [+49.23, +85.37] |
| GAGG | zero_L1_A | primary | +29.21 pp [+20.25, +38.18] | +2.20 pp [+1.40, +3.01] | +27.01 pp [+18.06, +35.97] |
| GAGG | zero_L1_A | quartets | +13.79 pp [+3.48, +24.11] | +0.08 pp [+0.04, +0.13] | +13.71 pp [+3.38, +24.04] |

## Controls (readers that see only part of the demonstration, on the same prompts)

Independent interpreter: 112000 prompts verified.

| prompt set | answer only | body only |
|---|---|---|
| quartets | 0.000 | 0.500 |
| blocks_X | 0.000 | 0.013 |
| blocks_X_add | 0.000 | 0.014 |
| blocks_X_diff | 0.000 | 0.076 |
| blocks_add_X | 0.000 | 0.027 |

