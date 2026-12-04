# Experiment 4 protocol: counterbalanced one-example command inference

Status: **DRAFT**.
This file is committed and locked after the pilot gates pass and before any confirmatory run starts.
After locking, any change is listed under "Deviations" with its reason.

## Question

Does replacing one Gated DeltaNet block with attention (GAGG vs GGGG) improve one-example command inference by at least 2 percentage points beyond its effect on executing the same programs?
The answer is YES, NO or INCONCLUSIVE according to the decision rule below.

## Why a new diagnostic

On the experiment 2 benchmark, the demonstration's answer alone predicts the hidden operation about 47% of the time (chance is 25%), because ADD tends to give large numbers, DIFF small ones, and so on.
In experiment 2, hidden and explicit conditions also used different random programs.
This experiment removes both problems.

## Models and training (unchanged from experiment 2)

- Architectures: GGGG (pure GDN) and GAGG (attention at layer 1).
  GAGG was picked using experiment 2 seeds 0-2, so those seeds are not used here.
- Width 128, 4 layers, 4 heads of dim 32, 20,000 steps of batch 256, every other setting as in experiment 2 (`TrainConfig` defaults with `--task programs`).
- Both models of a seed read the same pre-generated training stream (`data/programs_s{seed}.npy`).
- New for this experiment, with no effect on training: `--save-every 1000` (weights every 1,000 steps) and `--resume 1` (crash recovery from the last evaluation; verified bit-exact on CPU).
- Pilot seeds: 90 and 91 (or the experiment 2 checkpoints, seeds 0-2, if they can be retrieved).
- Confirmatory seeds: 10, 11, 12, 13, 14, 15, 16, 17 (8 matched pairs).

## Diagnostic: counterbalanced KEEP/SET quartets

Implemented in `src/icl/quartets.py`.
Each quartet has one demonstration program and one query program, both with 6 variables and 8 body statements (the hardest trained size).
In the demonstration, the asked variable is assigned once (value `u`) and changed once by the made-up command (operand `v`); the other 5 variables and 7 statements are distractors from the experiment 2 generator.
The four members cross the body order with the meaning:

| member | demonstration | meaning | shown answer | query answer |
|---|---|---|---|---|
| 0 | `a = x ... dax a y` | KEEP | x | query under KEEP |
| 1 | `a = x ... dax a y` | SET | y | query under SET |
| 2 | `a = y ... dax a x` | KEEP | y | query under KEEP |
| 3 | `a = y ... dax a x` | SET | x | query under SET |

- `(x, y)` is random with `x != y`, both at least 1, `x + y <= 30`, and `x, y, x + y, |x - y|` all distinct, so every meaning stays in range and the demonstration identifies the meaning among all four operations, as in training.
- Names, the made-up command token, distractors and the query program are identical across the quartet; the query's KEEP and SET answers differ.
- Every quartet is rendered twice from identical programs: hidden (made-up command) and explicit (the command written as KEEP or SET).
- Evaluation set: 4,000 quartets from `eval_quartets(cfg, 4000)` (fixed seed `EVAL_SEED`), so 16,000 hidden and 16,000 explicit prompts, identical for every model.
- Every prompt is verified by an independent interpreter (`src/icl/interpreter.py`) before scoring: syntax, program size, range under all four meanings, unique identifiability of the meaning from the demonstration, stated answers, hidden/explicit twin identity, and the counterbalancing.

### Metrics

- **Primary: same-answer, opposite-meaning pair accuracy.**
  Pairs (0, 3) and (1, 2) show the same demonstration answer but need different query answers; a pair counts only if both are correct.
- Secondary: complete-quartet accuracy (all four correct), same-body pair accuracy (pairs (0, 1) and (2, 3)), item accuracy.

### Controls on the same prompts (exact, by construction)

| reader | same-answer pair acc | quartet acc |
|---|---|---|
| uses only the shown answer (plus the query) | 0 | 0 |
| uses only the demonstration body, ignoring its answer | at most 0.5 | 0 |
| ignores the demonstration | 0 | 0 |

A body-only rule such as "KEEP if the start value exceeds the operand" can reach 0.5 on the primary metric, so the complete-quartet metric is reported alongside it.

## Primary statistic and decision rule

For each confirmatory seed `s`, on the primary metric:

`delta_s = (GAGG_hidden - GGGG_hidden) - (GAGG_explicit - GGGG_explicit)`

The estimate is the mean of `delta_s` over the 8 seeds with a 95% t-interval (df = 7, t = 2.365).

- **YES** if the interval's lower end is above +2.0 percentage points.
- **NO** if the interval's upper end is below +2.0 percentage points.
- **INCONCLUSIVE** otherwise.

Whether the interval excludes 0 is reported too, but it does not change the decision.
Computed by `scripts/analyze_exp4.py` from each run's `diagnostic.json` (`scripts/diagnose.py`).

## Secondary analyses (reported, no decision attached)

1. The same difference of differences on complete-quartet, same-body pair and item accuracy.
2. GAGG minus GGGG on hidden and on explicit separately.
3. Matched experiment 2 style pairs at 6 variables, 8 statements, 1 demonstration, all four operations, with hidden and explicit rendered from identical programs (4,000 pairs).
4. **Attention ablation:** zero the output of the layer-1 mixer at inference (GAGG: the attention layer; GGGG: the GDN layer at the same depth, as a reference).
   Report the cost (full minus ablated) on hidden and on explicit and the per-seed hidden-minus-explicit cost with 95% intervals.
5. The normal experiment 2 four-operation benchmark (`final_eval.json`) and training curves for every run.
6. Diagnostic metrics at every saved checkpoint (every 1,000 steps), with and without the ablation.

## Pilot gates

The pilot uses only pilot models; confirmatory models are not evaluated on anything before this protocol is locked.

1. **Interpreter:** every diagnostic prompt passes the independent checks.
2. **Explicit control:** for every pilot model, explicit same-answer pair accuracy is at least 0.90.
   Otherwise the format itself is out of distribution.
3. **Floor:** for both architectures, mean hidden same-answer pair accuracy over pilot seeds is at least 0.60, above the 0.5 that a body-only rule can reach.
4. **Headroom:** for GGGG, mean explicit minus hidden accuracy over pilot seeds is at least 0.02 and mean hidden accuracy is at most 0.97, so a +2 point hybrid advantage is possible.

If every gate passes, the protocol is locked as written and the confirmatory runs start.
If any gate fails, nothing confirmatory runs; the pilot results go to Matt with proposed changes, and changes are made only with his approval.

## Exclusions and failures

- No run is excluded for its results.
- A crashed run resumes from its last checkpoint.
- If a run diverges (non-finite loss), both runs of that seed are reported, and the pair is replaced by the next unused seed (18, 19, ...).

## Separately approved follow-ups (not part of this protocol)

- Temporarily freezing the GDN layers early in training to see whether a head start makes the hybrid rely on attention.

## Deviations

None yet.
