# Results

Paired accuracy, mean ± 95% CI over seeds, per evaluation condition.

| condition | pure GDN | attn @ layer 1 |
|---|---|---|
| nonce/V6/S8/D0 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| nonce/V6/S8/D1 | 0.954 ± 0.007 | 0.959 ± 0.004 |
| nonce/V6/S8/D2 | 0.986 ± 0.002 | 0.987 ± 0.002 |
| nonce/V6/S8/D3 | 0.990 ± 0.002 | 0.990 ± 0.002 |
| nonce/V6/S8/D4 | 0.989 ± 0.002 | 0.988 ± 0.002 |
| nonce/V1/S8/D1 | 0.787 ± 0.012 | 0.789 ± 0.009 |
| nonce/V2/S8/D1 | 0.847 ± 0.010 | 0.849 ± 0.008 |
| nonce/V3/S8/D1 | 0.902 ± 0.008 | 0.909 ± 0.005 |
| nonce/V4/S8/D1 | 0.937 ± 0.007 | 0.942 ± 0.005 |
| nonce/V5/S8/D1 | 0.943 ± 0.006 | 0.948 ± 0.004 |
| nonce/V6/S1/D1 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| nonce/V6/S2/D1 | 0.995 ± 0.001 | 0.997 ± 0.001 |
| nonce/V6/S3/D1 | 0.992 ± 0.002 | 0.994 ± 0.001 |
| nonce/V6/S4/D1 | 0.985 ± 0.003 | 0.988 ± 0.002 |
| nonce/V6/S5/D1 | 0.979 ± 0.003 | 0.981 ± 0.002 |
| nonce/V6/S6/D1 | 0.973 ± 0.004 | 0.977 ± 0.003 |
| nonce/V6/S7/D1 | 0.970 ± 0.005 | 0.973 ± 0.003 |
| direct/V6/S8/D0 | 0.992 ± 0.001 | 0.991 ± 0.002 |
| direct/V6/S8/D1 | 0.989 ± 0.002 | 0.988 ± 0.002 |
| direct/V6/S8/D2 | 0.991 ± 0.002 | 0.988 ± 0.002 |
| direct/V6/S8/D3 | 0.993 ± 0.001 | 0.992 ± 0.002 |
| direct/V6/S8/D4 | 0.992 ± 0.002 | 0.991 ± 0.002 |
| direct/V1/S8/D1 | 0.916 ± 0.011 | 0.908 ± 0.011 |
| direct/V2/S8/D1 | 0.954 ± 0.007 | 0.950 ± 0.008 |
| direct/V3/S8/D1 | 0.973 ± 0.006 | 0.969 ± 0.007 |
| direct/V4/S8/D1 | 0.984 ± 0.004 | 0.982 ± 0.003 |
| direct/V5/S8/D1 | 0.991 ± 0.002 | 0.989 ± 0.003 |
| direct/V6/S1/D1 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| direct/V6/S2/D1 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| direct/V6/S3/D1 | 1.000 ± 0.000 | 0.999 ± 0.000 |
| direct/V6/S4/D1 | 0.999 ± 0.000 | 0.999 ± 0.000 |
| direct/V6/S5/D1 | 0.997 ± 0.001 | 0.996 ± 0.001 |
| direct/V6/S6/D1 | 0.996 ± 0.001 | 0.995 ± 0.001 |
| direct/V6/S7/D1 | 0.992 ± 0.002 | 0.992 ± 0.002 |

## Runs

| arch | runs | last step | finished |
|---|---|---|---|
| pure GDN | 16 | 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000 | 16 |
| attn @ layer 1 | 16 | 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000 | 16 |

## Key questions

Scores are mean paired accuracy over all evaluated conditions with at least one demonstration.
Differences are per seed (same seed = same training data), mean ± 95% CI over seeds.

| model | learned | stated (control) | learned − pure GDN | stated − pure GDN |
|---|---|---|---|---|
| pure GDN | 0.952 ± 0.004 | 0.985 ± 0.002 | - | - |
| attn @ layer 1 | 0.954 ± 0.003 | 0.984 ± 0.003 | +0.003 ± 0.004 | -0.002 ± 0.003 |
