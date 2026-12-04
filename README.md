<img src="assets/icon.svg" width="64" height="64" alt="">

# Can one attention layer help a recurrent model learn rules from examples?

CS182 project.
We train small models from scratch on short programs where a made-up command means something different in every prompt, so the model has to learn what it means from demonstration programs in that prompt.
We compare a pure Gated DeltaNet (GDN) against hybrids with one causal attention layer at each depth, using paired accuracy and a control where the command is stated directly.

## Results

| | task | models | seeds | one attention layer vs pure GDN |
|---|---|---|---|---|
| [Experiment 1](results/exp1_rules/README.md) | single-statement rules | 6, width 128 | 1 (stopped early) | no room to help: pure GDN at ~100% within 2k steps; attention at layer 0 learned much more slowly |
| [Experiment 2](results/exp2_programs/README.md) | **the proposal's program task** | 6, width 128 | 3 | **no difference**: every hybrid within ±0.01 of pure GDN, all intervals include 0 |
| [Experiment 3](results/exp3_width64/README.md) | program task, 4x smaller GDN memory | 2, width 64 | 3 | **no difference**: −0.014 ± 0.022 |

Answers to the proposal's key questions (experiment 2, paired accuracy averaged over all conditions with at least one demonstration, 95% intervals over 3 seeds):

1. **Does attention improve accuracy when the command meaning must be learned?**
   No.
   Pure GDN scores 0.952 ± 0.007, and the hybrids score 0.942-0.953 (differences −0.010 to +0.001, all intervals include 0).
   This holds with one demonstration, where we expected the largest benefit (pure GDN 0.957, best hybrid 0.959).
2. **Does the placement of the attention layer matter?**
   Not for final accuracy on the program task (all placements within seed noise).
   It did matter for learning speed on the single-statement task: attention at layer 0 learned far more slowly than any other placement.
3. **Does the advantage shrink when the command meaning is given directly?**
   There is no advantage to shrink: with the command stated, all GDN-containing models score 0.98-0.99 and differ by 0.000 ± 0.02.
   The control shows that learning the rule costs a few points with one demonstration and nothing with two.

A pure-attention model, included only as a reference, learns these programs very slowly and unreliably.
Its failures appear in the control too, so the difficulty is executing multi-variable programs (state tracking), which the GDN's recurrent update handles naturally, rather than learning the rule.

The hypothesis that one attention layer helps was not supported at this scale (0.2-0.9M parameters, programs up to about 300 tokens): the recurrent model alone already learns the rule from a single demonstration.

## Task (experiment 2)

```
a = 5 ; c = 2 ; b = 9 ; ADD a 3 ; dax b 4 ; c = 7 ; ? b > 13 |      ← demonstration (dax = add)
e = 16 ; b = 20 ; dax b 6 ; ? b > ?                                  ← query
```

- Each prompt has 0-4 demonstration programs and one query program.
  A program assigns 1-6 variables, runs 1-8 statements (re-assignments, the real operations `KEEP`, `SET`, `ADD`, `DIFF`, and the made-up command), and asks for one variable's final value.
- The made-up command token and its meaning (one of the four operations) are drawn fresh for every prompt.
- All numbers are single tokens `0..30`.
  The generator simulates all four meanings at once and only picks numbers valid under all of them, so nothing but the answers depends on the meaning, and every demonstration identifies it.
- In 25% of training prompts the made-up command is written as its real operation name: the control condition.
- The loss is computed only on answer tokens.
  Training batch `i` is a pure function of `(seed, i)`, so every architecture with the same seed sees identical data.

Experiment 1's simpler task (`--task rules`, items `x CMD y > z`) is described in [its README](results/exp1_rules/README.md).

## Evaluation: paired accuracy

For each condition (variables, statements, demonstrations, made-up or stated), we build 2,000 pairs of prompts that are identical except that the command has a different meaning in each, so the two answers differ.
A pair counts only if the model answers both correctly, so a model that ignores the demonstrations scores 0.
Evaluation prompts depend only on the condition, so every run is scored on the same prompts.

## Models

`--layers` takes one character per layer: `G` = Gated DeltaNet ([Flash Linear Attention](https://github.com/fla-org/flash-linear-attention)), `A` = causal attention with RoPE.
`GGGG` is the pure recurrent model, `GGAG` has one attention layer at depth 2, and `AAAA` is a pure-attention reference.
Every layer uses the same pre-norm block and MLP.
The attention mixer has an output gate like the GDN mixer, so their parameter counts match within about 3% (the GDN mixer's short convolutions and decay/step-size projections are the difference).

## Running

Needs Linux with an NVIDIA GPU for the Gated DeltaNet kernels.
On macOS only the data code and attention-only models run.

```bash
git clone <repo> && cd researchcs182
uv sync
uv run pytest                        # data + model tests (GDN tests need CUDA)

# pre-generate each seed's training data once (shared by all architectures)
for s in 0 1 2; do
  uv run python -m icl.pregen --task programs --seed $s --data-file data/programs_s$s.npy --procs 8
done

# experiment 2: 6 architectures x 3 seeds, 6 runs at a time
uv run python scripts/run_grid.py --out-dir runs/exp2 --seeds 0 1 2 --parallel 6 -- \
  --task programs --num-workers 0 --data-file "data/programs_s{seed}.npy"

# experiment 3: half width
uv run python scripts/run_grid.py --out-dir runs/exp3 --archs GGGG GAGG --seeds 0 1 2 --parallel 6 -- \
  --task programs --num-workers 0 --d-model 64 --num-heads 4 --head-dim 16 --data-file "data/programs_s{seed}.npy"

# figures and tables
uv run python scripts/analyze.py runs/exp2 --out results/exp2_programs --copy-logs
```

Each run writes `config.json`, `log.jsonl` (training curves), `model.pt`, `final_eval.json` (paired accuracy per condition) and `final_eval.npz` (per-prompt correctness) to `runs/<name>/<layers>_s<seed>/`.
On an RTX A6000, six runs at a time take about 95 minutes per seed at width 128 and about 55 minutes at width 64.
Running several runs at once with [CUDA MPS](https://docs.nvidia.com/deploy/mps/) enabled keeps the GPU busy, since a single small model leaves it mostly idle.
