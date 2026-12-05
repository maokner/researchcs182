# Experiment 4 protocol: counterbalanced one-example command inference

Status: **LOCKED v3** (2026-12-04 23:10 UTC).
Matt approved the primary metric and 16 matched pairs after the pilot gates passed.
The metric definitions, threshold and decision rule are unchanged from draft v2 (commit `a7a82ff`, pushed before any confirmatory run started).
Any later change is listed under "Deviations" with its reason.

## Question

Does replacing one Gated DeltaNet block with attention (GAGG vs GGGG) improve one-example command inference by at least 2 percentage points beyond its effect on executing the same programs?
The answer is YES, NO or INCONCLUSIVE according to the decision rule below.

## History of the diagnostic (before any confirmatory run)

1. **KEEP/SET quartets** (`src/icl/quartets.py`, the original brief).
   On the 15 experiment 2 checkpoints, hidden same-answer pair accuracy was 0.976-0.997 and explicit about 1.000.
   That fails the headroom gate: inferring KEEP vs SET from one example is solved once the answer cue is removed.
2. **Answer-matched four-way blocks with the command alone** (`src/icl/blocks.py`, pattern `X`).
   Also at ceiling: hidden 0.97-0.99 vs explicit 0.98-0.99.
3. **Error analysis** on matched experiment 2 style pairs: hidden-only errors concentrate in demonstrations where a real operation acts on the asked variable after the made-up command (hidden 0.87-0.93 vs explicit 0.99; otherwise hidden 0.99).
4. **Blocks with a real operation around the command** (patterns `X_add`, `X_diff`, `add_X`) have headroom on the experiment 2 checkpoints: hidden 0.24-0.93, explicit about 0.98.

These design checks used experiment 2 seeds 0-2 only, which are excluded from the confirmatory analysis.

## Models and training (unchanged from experiment 2)

- Architectures: GGGG (pure GDN) and GAGG (attention at layer 1).
  GAGG was picked using experiment 2 seeds 0-2, so those seeds are not used here.
- Width 128, 4 layers, 4 heads of dim 32, 20,000 steps of batch 256, every other setting as in experiment 2 (`TrainConfig` defaults with `--task programs`).
- Both models of a seed read the same pre-generated training stream (`data/programs_s{seed}.npy`).
- New for this experiment, with no effect on training: `--save-every 1000` and `--resume 1` (crash recovery; verified bit-exact on CPU).
- Pilot seeds: 90 and 91.
- Confirmatory seeds: 10-25 (16 matched pairs).
  The sample size is fixed and does not change based on interim results.
  Runs may be scored on the diagnostic as they finish, but the analysis (`scripts/analyze_exp4.py`) runs once, after all 16 pairs are scored.

## Diagnostic: answer-matched four-way blocks

Implemented in `src/icl/blocks.py`.
Each block has one demonstration program and one query program, both with 6 variables and 8 body statements (the hardest trained size).
In the demonstration, the asked variable is assigned once and then goes through a fixed pattern of statements, with distractor statements in between:

| pattern | asked variable |
|---|---|
| `X` | `a = u ; dax a v` |
| `X_add` | `a = u ; dax a v ; ADD a w` |
| `X_diff` | `a = u ; dax a v ; DIFF a w` |
| `add_X` | `a = u ; ADD a w ; dax a v` |

- A block picks a shown answer A and four bodies (numbers u, v, w), one per meaning k, such that the pattern ends at A when the command means k.
- Every body is crossed with every meaning: 16 prompts that share names, the made-up command token, distractors and the query program.
- The four diagonal members (body k with meaning k) all show answer A, with four different meanings and four different required query answers.
- Every body satisfies the experiment 2 rules: every value stays in 0..30 under every meaning, and the four meanings end at four different values, so each demonstration identifies the meaning.
- Every block is rendered twice from identical programs: hidden (made-up command) and explicit (real operation name).
- Evaluation set: 1,500 blocks per pattern (`eval_blocks(cfg, 1500, pattern)`, fixed seed), identical for every model.
- Every prompt is verified by the independent interpreter (`src/icl/interpreter.py`) before scoring.

### Metrics

- **Same-answer group accuracy:** a block's four diagonal members are all correct.
- **Primary:** the mean of same-answer group accuracy over the three hard patterns `X_add`, `X_diff`, `add_X`.
- Secondary: all 16 members correct, item accuracy, each pattern separately, and pattern `X`.

### Controls on the same prompts

- A reader that uses only the shown answer (plus the query) scores 0 on same-answer groups by construction.
- The best reader that uses only the demonstration body, ignoring its answer (a lookup table fitted on 10,000 separate blocks), scores at most 0.06 on the three hard patterns.

## Primary statistic and decision rule

For each confirmatory seed `s`, on the primary metric:

`delta_s = (GAGG_hidden - GGGG_hidden) - (GAGG_explicit - GGGG_explicit)`

The estimate is the mean of `delta_s` over seeds with a 95% t-interval.

- **YES** if the interval's lower end is above +2.0 percentage points.
- **NO** if the interval's upper end is below +2.0 percentage points.
- **INCONCLUSIVE** otherwise.

Whether the interval excludes 0 is reported too, but it does not change the decision.
Computed by `scripts/analyze_exp4.py` from each run's `diagnostic.json` (`scripts/diagnose.py`).

## Secondary analyses (reported, no decision attached)

1. The same difference of differences for every block pattern and block metric.
2. The KEEP/SET quartets (`src/icl/quartets.py`, 4,000 quartets): the "simple inference is solved" result.
3. Matched experiment 2 style pairs (6 variables, 8 statements, 1 demonstration, all four operations), hidden and explicit rendered from identical programs (4,000 pairs).
4. **Attention ablation:** zero the layer-1 mixer output at inference (GAGG: the attention layer; GGGG: the GDN layer at the same depth, as a reference).
   Report the cost (full minus ablated) on hidden and on explicit, and the hidden-minus-explicit cost, on the primary metric and the quartets.
5. The normal experiment 2 four-operation benchmark (`final_eval.json`) and training curves for every run.
6. Block metrics at every saved checkpoint (every 1,000 steps; 250 blocks per pattern), with and without the ablation.

## Pilot gates (on pilot seeds 90 and 91 only)

1. **Interpreter:** every diagnostic prompt passes the independent checks.
2. **Explicit control:** for every pilot model, explicit accuracy on the primary metric is at least 0.90.
3. **Floor:** for both architectures, mean hidden accuracy on the primary metric is at least 0.20 (the controls score at most 0.06).
4. **Headroom:** for GGGG, mean explicit minus hidden on the primary metric is at least 0.05.

If every gate passes, the protocol is locked as written and the confirmatory runs start.
If any gate fails, nothing confirmatory runs, and the pilot results go to Matt.

### Pilot results (2026-12-04, pilot seeds 90 and 91)

All four gates passed.

| gate | requirement | GGGG (s90, s91) | GAGG (s90, s91) |
|---|---|---|---|
| interpreter | every prompt passes | passed | passed |
| explicit control | at least 0.90 per model | 0.975, 0.987 | 0.976, 0.980 |
| floor | mean hidden at least 0.20 | 0.437 | 0.555 |
| headroom | GGGG explicit minus hidden at least 0.05 | 0.544 | (not a gate) |

The KEEP/SET quartets stayed at ceiling on the pilot models (hidden 0.991-0.998), which confirms that they cannot be the primary.

## Exclusions and failures

- No run is excluded for its results.
- A crashed run resumes from its last checkpoint.
- If a run diverges (non-finite loss), both runs of that seed are reported, and the pair is replaced by the next unused seed.
- If the compute budget runs out before all 16 pairs finish, the analysis uses every complete pair, and the shortfall is listed under "Deviations".

## Separately approved follow-ups (not part of this protocol)

- Temporarily freezing the GDN layers early in training to see whether a head start changes how the hybrid uses attention.

## Deviations

1. **Confirmatory training started before the lock.**
   Training for seeds 10-17 started at 2026-12-04 22:20 UTC, about 50 minutes before this lock.
   Reason: training does not depend on the diagnostic or on the number of pairs, and the rented GPU bills whether it trains or not.
   Before the lock, no confirmatory model was scored on any diagnostic prompt set (blocks, quartets or matched four-operation pairs).
   The only confirmatory numbers seen were the routine training-time evaluations in `train.log` (`val_acc`, `D1`, `direct`, secondary analysis 5) for seeds 10-13 up to step 7,000.
   The primary metric, threshold and decision rule were already fixed in draft v2 (commit `a7a82ff`) before any of these were seen.
   The choice between 8 and 16 pairs was made after they were seen, and the larger option was chosen.

2. **Interim look at 12 of 16 pairs.**
   At Matt's request, the primary analysis was run once on seeds 10-21 (12 pairs) at 2026-12-05 06:30 UTC, while seeds 22-25 were still training.
   The sample size stays fixed at 16 pairs, and nothing in the protocol was changed after this look.
   The interim result is reported next to the final one.
3. **Correction to the controls statement.**
   The protocol says the body-only reader scores "at most 0.06 on the three hard patterns".
   On the evaluation sets it scores 0.014 (`X_add`), 0.076 (`X_diff`) and 0.027 (`add_X`): 0.039 on the composite primary, but above 0.06 on `X_diff` alone.
   This statement describes the controls and does not affect any gate or the decision rule.
