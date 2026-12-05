# Experiment 4 results

Seeds: 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 (16 matched pairs).

## Primary

blocks, hard patterns, same-answer group accuracy (mean of X_add, X_diff, add_X).

(hybrid - pure GDN) on hidden minus (hybrid - pure GDN) on explicit: **+6.91 pp [-0.30, +14.11]**; threshold +2 pp: **INCONCLUSIVE**.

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
| 22 | 0.8360 | 0.9796 | 0.6482 | 0.9822 | -19.04 |
| 23 | 0.4762 | 0.9804 | 0.6387 | 0.9771 | +16.58 |
| 24 | 0.6493 | 0.9804 | 0.6069 | 0.9751 | -3.71 |
| 25 | 0.5918 | 0.9791 | 0.5582 | 0.9758 | -3.02 |

## All metrics (95% t-intervals over seeds)

| metric | GGGG hidden | GGGG explicit | GAGG hidden | GAGG explicit | difference of differences |
|---|---|---|---|---|---|
| blocks, hard patterns, same-answer group accuracy (mean of X_add, X_diff, add_X) | 52.6% [45.9, 59.2] | 98.1% [97.8, 98.4] | 59.4% [53.7, 65.0] | 98.0% [97.7, 98.3] | +6.91 pp [-0.30, +14.11] |
| blocks, hard patterns, all 16 members correct | 22.8% [16.7, 29.0] | 97.9% [97.6, 98.2] | 27.7% [22.6, 32.7] | 97.8% [97.5, 98.2] | +4.94 pp [-1.96, +11.85] |
| blocks, hard patterns, item accuracy | 82.6% [79.5, 85.6] | 99.4% [99.3, 99.5] | 85.4% [83.0, 87.7] | 99.4% [99.3, 99.5] | +2.84 pp [-0.37, +6.05] |
| blocks, pattern X, same-answer group accuracy | 97.9% [97.6, 98.2] | 98.2% [97.9, 98.5] | 97.8% [97.5, 98.2] | 98.2% [97.8, 98.6] | -0.03 pp [-0.37, +0.31] |
| blocks, pattern X_add, same-answer group accuracy | 48.1% [40.5, 55.7] | 98.2% [97.9, 98.5] | 57.2% [50.6, 63.9] | 98.1% [97.8, 98.4] | +9.27 pp [+0.75, +17.79] |
| blocks, pattern X_diff, same-answer group accuracy | 30.1% [22.1, 38.1] | 98.0% [97.6, 98.4] | 36.1% [29.3, 42.9] | 97.8% [97.5, 98.1] | +6.16 pp [-4.05, +16.37] |
| blocks, pattern add_X, same-answer group accuracy | 79.5% [73.9, 85.1] | 98.2% [97.9, 98.5] | 84.7% [80.0, 89.4] | 98.2% [97.8, 98.5] | +5.29 pp [+0.59, +9.99] |
| KEEP/SET quartets, same-answer pair accuracy | 99.3% [99.1, 99.5] | 100.0% [100.0, 100.0] | 99.2% [99.0, 99.4] | 100.0% [100.0, 100.0] | -0.10 pp [-0.31, +0.12] |
| KEEP/SET quartets, all four correct | 99.1% [98.9, 99.4] | 100.0% [99.9, 100.0] | 99.1% [98.8, 99.3] | 100.0% [100.0, 100.0] | -0.05 pp [-0.35, +0.26] |
| matched four-operation pairs (6 vars, 8 statements, 1 demo) | 95.4% [94.7, 96.0] | 99.1% [98.9, 99.3] | 96.0% [95.6, 96.3] | 98.9% [98.7, 99.2] | +0.77 pp [+0.16, +1.37] |

## Ablation (zero one mixer at inference; cost = full - ablated)

| model | ablation | metric | hidden cost | explicit cost | hidden - explicit |
|---|---|---|---|---|---|
| GGGG | zero_L1_G | primary | +50.96 pp [+45.11, +56.82] | +32.98 pp [+17.55, +48.41] | +17.98 pp [+0.10, +35.86] |
| GGGG | zero_L1_G | quartets | +82.03 pp [+69.21, +94.85] | +11.65 pp [+1.77, +21.54] | +70.38 pp [+56.57, +84.19] |
| GAGG | zero_L1_A | primary | +34.70 pp [+26.24, +43.16] | +2.56 pp [+1.72, +3.39] | +32.14 pp [+23.81, +40.47] |
| GAGG | zero_L1_A | quartets | +22.36 pp [+9.62, +35.11] | +0.24 pp [-0.02, +0.49] | +22.13 pp [+9.57, +34.69] |

## Controls (readers that see only part of the demonstration, on the same prompts)

Independent interpreter: 112000 prompts verified.

| prompt set | answer only | body only |
|---|---|---|
| quartets | 0.000 | 0.500 |
| blocks_X | 0.000 | 0.013 |
| blocks_X_add | 0.000 | 0.014 |
| blocks_X_diff | 0.000 | 0.076 |
| blocks_add_X | 0.000 | 0.027 |
