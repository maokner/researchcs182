<img src="assets/icon.svg" width="64" height="64" alt="">

# Can one attention layer help a recurrent model learn rules from examples?

CS182 project.
We train small models from scratch on a task where a made-up command means something different in every prompt, so the model has to learn what it means from the examples in that prompt.
We compare a pure Gated DeltaNet against hybrids with one attention layer at different depths.

## Task

Every prompt is a list of items `x CMD y > z ;`, and the model must predict the last `z`.

```
12 dax 5 > 17 ; 3 wug 9 > 9 ; 20 dax 4 > 24 ; 7 wug 2 > ?      → 2
```

- `CMD` is a made-up token (16 in the pool, chosen fresh for each prompt).
  Its meaning is also chosen fresh: `keep` (x), `set` (y), `add` (x+y) or `diff` (|x−y|).
- Numbers are single tokens `0..30`.
- All inputs come from one shared set of pairs where every meaning stays in `0..30` and every meaning gives a different answer.
  So the inputs say nothing about the meaning, and one example is enough to identify it.
- A prompt has K commands (1-8 in training) with D examples each (1-4 in training), shuffled together.
  More commands means more rules to keep track of at once, which is where we expect attention to help.
- In 25% of training prompts the command is written as its real operation name (`ADD`, `SET`, ...).
  That is the control: it measures executing the operation without having to infer it.

The loss is computed only on the answer tokens.
Training batch `i` is a pure function of `(seed, i)`, so every architecture with the same seed sees exactly the same data.

## Evaluation: paired accuracy

For each condition (K, D, made-up or stated-directly), we build pairs of prompts that are identical except that the queried command has a different meaning in each.
A pair counts only if the model answers both correctly.
A model that ignores the examples scores about 0.
Evaluation prompts depend only on the condition, so all runs are scored on the same prompts.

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
uv run pytest                       # data + model tests (GDN tests need CUDA)

# one run
uv run python -m icl.train --layers GGAG --seed 0 --out-dir runs/main

# the full grid: 6 architectures x 3 seeds, 6 runs at a time
uv run python scripts/run_grid.py --out-dir runs/main --parallel 6 -- --num-workers 3

# figures and tables
uv run python scripts/analyze.py runs/main
```

Each run writes `config.json`, `log.jsonl` (training curves), `final_eval.json` (paired accuracy per condition), `final_eval.npz` (per-prompt correctness) and `model.pt` to `runs/<name>/<layers>_s<seed>/`.
`analyze.py` writes figures and `results.md` to `runs/<name>/analysis/`.
