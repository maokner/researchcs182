# Results

Paired accuracy, mean ± 95% CI over seeds, per evaluation condition.

| condition | pure GDN | attn @ layer 1 |
|---|---|---|
| nonce/V6/S8/D0 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| nonce/V6/S8/D1 | 0.922 ± 0.033 | 0.909 ± 0.030 |
| nonce/V6/S8/D2 | 0.977 ± 0.004 | 0.962 ± 0.024 |
| nonce/V6/S8/D3 | 0.984 ± 0.011 | 0.969 ± 0.024 |
| nonce/V6/S8/D4 | 0.981 ± 0.007 | 0.968 ± 0.029 |
| nonce/V1/S8/D1 | 0.709 ± 0.087 | 0.701 ± 0.014 |
| nonce/V2/S8/D1 | 0.796 ± 0.069 | 0.755 ± 0.033 |
| nonce/V3/S8/D1 | 0.851 ± 0.057 | 0.833 ± 0.026 |
| nonce/V4/S8/D1 | 0.900 ± 0.045 | 0.882 ± 0.031 |
| nonce/V5/S8/D1 | 0.914 ± 0.028 | 0.889 ± 0.043 |
| nonce/V6/S1/D1 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| nonce/V6/S2/D1 | 0.990 ± 0.004 | 0.991 ± 0.004 |
| nonce/V6/S3/D1 | 0.986 ± 0.006 | 0.981 ± 0.014 |
| nonce/V6/S4/D1 | 0.975 ± 0.015 | 0.969 ± 0.012 |
| nonce/V6/S5/D1 | 0.964 ± 0.026 | 0.954 ± 0.024 |
| nonce/V6/S6/D1 | 0.955 ± 0.016 | 0.939 ± 0.039 |
| nonce/V6/S7/D1 | 0.948 ± 0.024 | 0.931 ± 0.022 |
| direct/V6/S8/D0 | 0.984 ± 0.005 | 0.974 ± 0.021 |
| direct/V6/S8/D1 | 0.981 ± 0.003 | 0.972 ± 0.015 |
| direct/V6/S8/D2 | 0.982 ± 0.008 | 0.971 ± 0.012 |
| direct/V6/S8/D3 | 0.986 ± 0.005 | 0.974 ± 0.021 |
| direct/V6/S8/D4 | 0.984 ± 0.001 | 0.972 ± 0.022 |
| direct/V1/S8/D1 | 0.877 ± 0.014 | 0.857 ± 0.056 |
| direct/V2/S8/D1 | 0.935 ± 0.010 | 0.905 ± 0.044 |
| direct/V3/S8/D1 | 0.953 ± 0.009 | 0.934 ± 0.051 |
| direct/V4/S8/D1 | 0.972 ± 0.006 | 0.956 ± 0.030 |
| direct/V5/S8/D1 | 0.984 ± 0.003 | 0.973 ± 0.028 |
| direct/V6/S1/D1 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| direct/V6/S2/D1 | 0.999 ± 0.000 | 0.999 ± 0.001 |
| direct/V6/S3/D1 | 0.998 ± 0.001 | 0.997 ± 0.000 |
| direct/V6/S4/D1 | 0.997 ± 0.003 | 0.996 ± 0.001 |
| direct/V6/S5/D1 | 0.992 ± 0.001 | 0.988 ± 0.007 |
| direct/V6/S6/D1 | 0.989 ± 0.004 | 0.983 ± 0.011 |
| direct/V6/S7/D1 | 0.987 ± 0.006 | 0.979 ± 0.009 |

## Runs

| arch | runs | last step | finished |
|---|---|---|---|
| pure GDN | 3 | 20000, 20000, 20000 | 3 |
| attn @ layer 1 | 3 | 20000, 20000, 20000 | 3 |

## Key questions

Scores are mean paired accuracy over all evaluated conditions with at least one demonstration.
Differences are per seed (same seed = same training data), mean ± 95% CI over seeds.

| model | learned | stated (control) | learned − pure GDN | stated − pure GDN |
|---|---|---|---|---|
| pure GDN | 0.928 ± 0.026 | 0.976 ± 0.003 | - | - |
| attn @ layer 1 | 0.914 ± 0.019 | 0.966 ± 0.019 | -0.014 ± 0.022 | -0.010 ± 0.018 |
