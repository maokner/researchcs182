# Experiment 1: single-statement rules (stopped early: ceiling effect)

Task: `--task rules` (items `x CMD y > z`, 1-8 made-up commands per prompt, 1-4 examples each).
Models: width 128, 4 layers, 2 heads of dim 64, about 0.87M parameters.
One seed (0), stopped at about step 7,400-9,000 of a planned 20,000, so there is no final evaluation grid.
`runs/` holds each run's config and training log; `training_curves.png` plots them.

## Findings

- Every model with a Gated DeltaNet layer at the bottom (pure GDN, attention at layer 1, 2 or 3) reached about 100% paired accuracy within 2,000 steps, even with 8 commands per prompt and one example each.
  The task is too easy to show whether attention helps a recurrent model: the pure GDN is already at the ceiling.
- Attention at layer 0, and pure attention, learned much more slowly.
  Attention at layer 0 reached about 0.76 paired accuracy (K=8, D=1) by step 7,400.
  Pure attention sat near 0.5 for several thousand steps, then jumped to about 1.0 at step 9,000, the sudden transition typical of in-context learning.
  A likely cause is that the GDN layer's short convolution combines neighboring tokens (`x`, `y`, `z` of one item) immediately, which attention has to learn.
- The control (command stated directly) was at 100% for every model from the first evaluation, so program execution was never the bottleneck.

## What changed for experiment 2

Experiment 2 (`--task programs`) follows the proposal more closely: whole demonstration programs with several variables and statements, so the model must track variable state and infer the rule.
It also halves the GDN's recurrent state (4 heads of dim 32 instead of 2 of dim 64, same width and parameter count) to put more pressure on its memory.
