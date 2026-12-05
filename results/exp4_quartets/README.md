# Experiment 4: one-example command inference, GGGG vs GAGG

Status: complete (2026-12-05).
The protocol, locked before any confirmatory model was scored, is in [PROTOCOL.md](PROTOCOL.md) (v3, with its deviations).
Full tables are in [results.md](results.md) and [results.json](results.json).

## Answer to the pre-registered question

Does replacing one Gated DeltaNet block with attention (GAGG vs GGGG) improve one-example command inference by at least 2 percentage points beyond its effect on executing the same programs?

**INCONCLUSIVE.**
On the primary metric, the difference of differences is **+6.9 pp, 95% CI [−0.3, +14.1]** over 16 matched seed pairs (seeds 10-25).
The interval contains both 0 and the +2 pp threshold.

![Per-seed primary statistic](primary_by_seed.png)

The interim look at 12 pairs (seeds 10-21, deviation 2 in the protocol) gave +10.0 pp [+2.2, +17.8], which would have been YES.
The last four pairs gave −19.0, +16.6, −3.7 and −3.0 pp, so the final interval crossed the threshold again.
The interim result is kept in [interim_12pairs.md](interim_12pairs.md) for transparency; the decision is the 16-pair result above.

## What else the data shows (secondary, no decision attached)

- **Levels on the primary metric:** GGGG hidden 52.6%, GAGG hidden 59.4%; explicit 98.1% and 98.0%.
  The explicit control is equal, so the effect, if any, is specific to inferring the hidden command.
- **Seed-to-seed spread is the main source of uncertainty:** per-seed effects range from −19.0 to +31.8 pp.
  11 of 16 pairs are positive and 10 of 16 are above +2 pp.
- **Per pattern:** `X_add` +9.3 pp [+0.8, +17.8], `add_X` +5.3 pp [+0.6, +10.0], `X_diff` +6.2 pp [−4.1, +16.4].
  These are not separately pre-registered.
- **Easy one-example inference is solved by both models:** blocks with the command alone (`X`) 97.9% vs 97.8% hidden, and the KEEP/SET quartets 99.3% vs 99.2% hidden.
- **Standard benchmark:** one-example paired accuracy (6 variables, 8 statements) 0.954 vs 0.959; matched four-operation pairs +0.8 pp [+0.2, +1.4] beyond explicit.
  See [benchmark/results.md](benchmark/results.md) and the figures in [benchmark/](benchmark/).
- **Attention ablation:** zeroing GAGG's attention layer at inference costs 34.7 pp on hidden and 2.6 pp on explicit (hidden minus explicit +32.1 pp [+23.8, +40.5]).
  Zeroing the GDN layer at the same depth in GGGG costs 51.0 pp on hidden and 33.0 pp on explicit.
  In the hybrid, the attention layer carries most of the hidden-command inference and little of the execution.
- **Training curves:** hidden accuracy on the hard patterns is still rising at step 20,000 for both models; the curves separate from about step 9,000.

![Primary metric during training](primary_curves.png)

## Files

| path | contents |
|---|---|
| `runs/<ARCH>_s<seed>/` | config, training log, standard evaluation (`final_eval.*`), diagnostic (`diagnostic.*`) and per-checkpoint diagnostic (`diagnostic_curve.json`) for the 32 confirmatory runs |
| `pilot_runs/` | the same for the pilot (seeds 90, 91), used for the gates |
| `exp2_diagnostics/` | the diagnostic on the 15 experiment 2 checkpoints, used only to design the diagnostic |
| `benchmark/` | the experiment 2 style analysis (`scripts/analyze.py`) of the 32 runs |
| `logs/` | pod logs, the SHA-256 manifest of every file the pod produced, and the training-data checksums |

## Reproducing

- Training: `scripts/exp4_pod.sh` stages `pregen-confirm`, `confirm`, `diagnose-confirm`; analysis: `python scripts/analyze_exp4.py runs/exp4 --out results/exp4_quartets --seeds 10 11 ... 25`.
- Training streams are regenerated with `python -m icl.pregen --task programs --seed S --data-file data/programs_sS.npy` and checked against `logs/training_data_SHA256SUMS`.
- Final weights and every 1,000-step checkpoint are attached to the GitHub release `exp4-checkpoints` (one archive per seed with both architectures, plus the pilot, with `SHA256SUMS`).

## Compute

One RunPod A40 (48 GB), 8 runs in parallel under CUDA MPS; 11.4 pod-hours including the pilot, about $6.81 in total.
